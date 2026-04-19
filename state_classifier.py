"""
StateClassifier — background CNN battle state classifier.

Runs MobileNetV3-Small inference on game frames to identify which of 9
battle states is currently shown. Inference runs every N submitted frames
(default: 5) so it does not block the main loop.

Usage:
    clf = StateClassifier()
    clf.start()

    # In main loop:
    clf.submit_frame(frame)
    state = clf.get_state()        # e.g. "ACTION_SELECT"
    conf  = clf.get_confidence()   # 0.0–1.0

    clf.stop()
"""

import os
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import MobileNet_V3_Small_Weights
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STATES = [
    "MATCHMAKING",
    "TEAM_SELECT",
    "BATTLE_IDLE",
    "ACTION_SELECT",
    "MOVE_SELECT",
    "FORCED_SWITCH",
    "ANIMATION",
    "POST_BATTLE",
    "MATCHMAKING_IN_PROGRESS",
]

_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "state_classifier.pt"
)

# Inference transform — same as validation transform used during training
_INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Run inference every N submitted frames (skips frames in between)
_INFER_EVERY_N_FRAMES = 5


# ---------------------------------------------------------------------------
# StateClassifier
# ---------------------------------------------------------------------------

class StateClassifier:
    """
    Background MobileNetV3-Small classifier for battle screen states.

    Thread-safe: submit_frame() and get_state() can be called from any thread.
    Model is loaded lazily on first inference call.
    """

    def __init__(self, model_path: str = _MODEL_PATH, every_n: int = _INFER_EVERY_N_FRAMES):
        self._model_path = model_path
        self._every_n = every_n

        # Threading
        self._lock = threading.Lock()
        self._thread = None
        self._running = False

        # Frame queue (single-slot — always use the latest frame)
        self._frame = None
        self._frame_ready = False
        self._frame_count = 0  # total submitted; infer only when count % every_n == 0

        # Results
        self._state = "UNKNOWN"
        self._confidence = 0.0
        self._latency_ms = 0

        # Model (lazy)
        self._model = None
        self._state_names = None
        self._device = None

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    def start(self):
        """Start the background inference thread."""
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the background thread and wait for it to finish."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def submit_frame(self, frame):
        """
        Submit a frame for classification.
        Only every _every_n-th submission triggers an actual inference run.
        """
        with self._lock:
            self._frame_count += 1
            if self._frame_count % self._every_n == 0:
                self._frame = frame.copy()
                self._frame_ready = True

    def get_state(self) -> str:
        """Return the most recently classified state string (e.g. 'ACTION_SELECT')."""
        with self._lock:
            return self._state

    def get_confidence(self) -> float:
        """Return the softmax confidence of the last prediction (0.0–1.0)."""
        with self._lock:
            return self._confidence

    @property
    def latency_ms(self) -> int:
        """Inference latency of the last run in milliseconds."""
        return self._latency_ms

    # -----------------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------------

    def _init_model(self):
        """Load model weights on first call (lazy init)."""
        if self._model is not None:
            return

        if not os.path.exists(self._model_path):
            raise FileNotFoundError(
                f"State classifier model not found: {self._model_path}\n"
                "Run tools/train_classifier.py to train it."
            )

        self._device = (
            torch.device("mps") if torch.backends.mps.is_available()
            else torch.device("cpu")
        )

        checkpoint = torch.load(self._model_path, map_location=self._device)
        self._state_names = checkpoint.get("states", STATES)
        num_classes = len(self._state_names)

        net = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
        net.load_state_dict(checkpoint["model_state"])
        net.eval()
        net.to(self._device)

        self._model = net

    @torch.no_grad()
    def _classify(self, frame) -> tuple[str, float]:
        """Run inference on a BGR frame. Returns (state_name, confidence)."""
        self._init_model()

        h, w = frame.shape[:2]
        if w != 1920 or h != 1080:
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = _INFER_TRANSFORM(pil_img).unsqueeze(0).to(self._device)

        logits = self._model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(probs.argmax())
        state = self._state_names[idx] if idx < len(self._state_names) else "UNKNOWN"
        confidence = float(probs[idx])

        return state, confidence

    def _worker(self):
        """Background loop: pick up pending frames and classify them."""
        while self._running:
            frame = None
            with self._lock:
                if self._frame_ready:
                    frame = self._frame
                    self._frame_ready = False

            if frame is not None:
                try:
                    t0 = time.time()
                    state, conf = self._classify(frame)
                    self._latency_ms = round((time.time() - t0) * 1000)
                    with self._lock:
                        self._state = state
                        self._confidence = conf
                except Exception as e:
                    print(f"[StateClassifier] inference error: {e}")

            time.sleep(0.01)
