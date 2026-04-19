"""
Battle OCR — screen state detection + Qwen2.5-VL-3B-Instruct-4bit OCR.

Detects game state via color landmark recognition, then runs targeted VLM
inference on calibrated regions for accurate info extraction.

States (at 1920×1080):
  MATCHMAKING  — lobby / mode selection
  TEAM_SELECT  — "Select 3 Pokémon" with two-column team lists
  BATTLE_IDLE  — battle field, FIGHT/POKEMON buttons visible bottom-right
  MOVE_SELECT  — move list panel visible (replaces FIGHT button)
  PARTY_INFO   — full party overlay (triggered by POKEMON button)
  POST_BATTLE  — result screen with "Continue Battling"
  UNKNOWN      — transitional / loading frames
"""

import cv2
import numpy as np
import os
import re
import threading
import time
from PIL import Image

# ---------------------------------------------------------------------------
# Game state constants
# ---------------------------------------------------------------------------
STATE_UNKNOWN     = "UNKNOWN"
STATE_MATCHMAKING = "MATCHMAKING"
STATE_TEAM_SELECT = "TEAM_SELECT"
STATE_BATTLE_IDLE = "BATTLE_IDLE"
STATE_MOVE_SELECT = "MOVE_SELECT"
STATE_PARTY_INFO  = "PARTY_INFO"
STATE_POST_BATTLE = "POST_BATTLE"

# ---------------------------------------------------------------------------
# Region definitions at 1920×1080 — (x, y, w, h)
# Calibrated via debug_crops_save.py on session_20260409 frames
# ---------------------------------------------------------------------------

R_ENEMY_NAME  = (1540, 55,  360, 55)
R_ENEMY_HP    = (1656, 120, 184, 44)
R_PLAYER_NAME = (136,  932, 236, 44)
R_PLAYER_HP   = (160,  1000, 270, 56)

# Move regions — each crop covers name + PP + effectiveness in one pass
R_MOVE_1 = (1470, 545, 410, 130)
R_MOVE_2 = (1470, 656, 410, 130)
R_MOVE_3 = (1470, 782, 410, 130)
R_MOVE_4 = (1470, 910, 410, 130)

R_TEAM_TIMER = (70, 36, 184, 60)

# ---------------------------------------------------------------------------
# Landmark regions for state detection
# ---------------------------------------------------------------------------

_FIGHT_BTN     = (1580, 750, 300, 200)
_CONTINUE_BTN  = (1150, 924, 700, 110)
_TEAM_LEFT_COL = (0, 60, 460, 860)

# ---------------------------------------------------------------------------
# Color mask helpers
# ---------------------------------------------------------------------------

def _hsv_mask(frame, lo, hi):
    """Return binary mask of pixels in HSV range."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(lo), np.array(hi))


def _yellow_ratio(frame, region):
    """Fraction of pixels in region that are yellow/orange (FIGHT button color)."""
    x, y, w, h = region
    crop = frame[y:y+h, x:x+w]
    if crop.size == 0:
        return 0.0
    mask = _hsv_mask(crop, (18, 120, 160), (38, 255, 255))
    return mask.sum() / 255 / (w * h)


def _colorful_ratio(frame, region, sat_thresh=90):
    """Fraction of pixels in region that are highly saturated (move panel bars)."""
    x, y, w, h = region
    crop = frame[y:y+h, x:x+w]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return np.mean(hsv[:, :, 1] > sat_thresh)


def _move_panel_header_brightness(frame):
    """
    Brightness of the narrow strip at the top of the move panel area.
    MOVE_SELECT: dark panel (~60-90). BATTLE_IDLE: game background (~120-155).
    """
    strip = frame[496:524, 1080:1860]
    if strip.size == 0:
        return 255.0
    return float(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).mean())


# ---------------------------------------------------------------------------
# State detection
# ---------------------------------------------------------------------------

def detect_screen_state(frame):
    """
    Classify game state from a 1920×1080 frame using color landmark detection.
    Returns one of the STATE_* constants.
    """
    h, w = frame.shape[:2]
    if w != 1920 or h != 1080:
        frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)

    # 1. POST_BATTLE: "Continue Battling" yellow bar
    if _yellow_ratio(frame, _CONTINUE_BTN) > 0.25:
        return STATE_POST_BATTLE

    # 2 & 3. Battle frames: FIGHT button present
    fight_yellow = _yellow_ratio(frame, _FIGHT_BTN)
    if fight_yellow > 0.05:
        if _move_panel_header_brightness(frame) < 115:
            return STATE_MOVE_SELECT
        return STATE_BATTLE_IDLE

    # 4. TEAM_SELECT / PARTY_INFO: colored team rows
    team_color = _colorful_ratio(frame, _TEAM_LEFT_COL, sat_thresh=80)
    if team_color > 0.60:
        return STATE_TEAM_SELECT
    if team_color > 0.45:
        return STATE_PARTY_INFO

    return STATE_MATCHMAKING


# ---------------------------------------------------------------------------
# Qwen VLM OCR helpers
# ---------------------------------------------------------------------------

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen2vl-3b")

_PROMPTS = {
    "enemy_name":  "What is the Pokemon name shown? Reply with only the name.",
    "enemy_hp":    "What percentage is shown? Reply with only the number and % sign (e.g. 100%).",
    "player_name": "What is the Pokemon name shown? Reply with only the name.",
    "player_hp":   "Two numbers separated by a slash are shown. Reply with only those two numbers (e.g. 210/250).",
    "move":        ("What move name, PP fraction, and effectiveness text are shown? "
                    "Reply as 'MoveName PP effectiveness' (e.g. 'Moonblast 16/16 Not very effective'). "
                    "If no effectiveness text, reply as 'MoveName PP none'."),
}

_EFFECTIVENESS = ["super effective", "not very effective", "has no effect", "effective"]


def _crop_pil(frame_bgr, region):
    x, y, w, h = region
    crop = frame_bgr[y:y+h, x:x+w]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def _parse(field, raw):
    """Extract useful value from potentially verbose Qwen output."""
    raw = raw.strip()

    if field == "move":
        pp_m = re.search(r'(\d+)\s*/\s*(\d+)', raw)
        pp = f"{pp_m.group(1)}/{pp_m.group(2)}" if pp_m else None

        name_part = raw[:pp_m.start()].strip(" ,\n") if pp_m else raw
        name_part = re.sub(r'^(?:move\s*name|name)\s*[:\-]\s*', '', name_part, flags=re.IGNORECASE)
        name_part = re.sub(r'\s+\d.*$', '', name_part)
        name = name_part.strip(" ,\n") or None

        eff = None
        rest = raw[pp_m.end():].strip() if pp_m else ""
        for e in _EFFECTIVENESS:
            if e in rest.lower():
                eff = e.capitalize()
                break

        return (name, pp, eff)

    if field == "player_hp":
        m = re.search(r'(\d+)\s*/\s*(\d+)', raw)
        return f"{m.group(1)}/{m.group(2)}" if m else raw

    if field == "enemy_hp":
        m = re.search(r'(\d+)\s*%', raw)
        return f"{m.group(1)}%" if m else raw

    return raw


# ---------------------------------------------------------------------------
# Main OCR class
# ---------------------------------------------------------------------------

class BattleOCR:
    """Background Qwen2.5-VL-3B OCR processor for battle frames."""

    def __init__(self):
        self._model = None
        self._processor = None
        self._config = None
        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self._frame = None
        self._frame_ready = False
        self._results = {}
        self._last_process_time = 0
        self._ocr_latency_ms = 0

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)

    def submit_frame(self, frame):
        with self._lock:
            self._frame = frame.copy()
            self._frame_ready = True

    def force_run(self, frame):
        """Trigger an immediate OCR run on the given frame, bypassing the cooldown."""
        with self._lock:
            self._frame = frame.copy()
            self._frame_ready = True
            self._last_process_time = 0  # reset cooldown

    def get_results(self):
        with self._lock:
            return dict(self._results)

    @property
    def latency_ms(self):
        return self._ocr_latency_ms

    def _init_model(self):
        if self._model is None:
            from mlx_vlm import load
            from mlx_vlm.utils import load_config
            self._model, self._processor = load(MODEL_PATH)
            self._config = load_config(MODEL_PATH)

    def _infer(self, pil_img, prompt_text, max_tokens=20):
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        fmt = apply_chat_template(self._processor, self._config, prompt_text, num_images=1)
        result = generate(self._model, self._processor, fmt, [pil_img],
                          max_tokens=max_tokens, verbose=False)
        return result.text.strip() if hasattr(result, "text") else str(result).strip()

    def sync_infer(self, frame_bgr, region: tuple, prompt: str,
                   max_tokens: int = 10) -> str:
        """
        Synchronous single-crop inference — blocks the caller until complete.
        Used for on-demand verification (e.g. TEAM_SELECT selection counter).

        Args:
            frame_bgr — BGR image (any resolution, will be resized to 1920×1080)
            region    — (x, y, w, h) crop at 1920×1080
            prompt    — question to ask Qwen about the crop
            max_tokens — maximum tokens to generate

        Returns:
            Raw text response from Qwen.
        """
        self._init_model()
        h, w = frame_bgr.shape[:2]
        if w != 1920 or h != 1080:
            frame_bgr = cv2.resize(frame_bgr, (1920, 1080),
                                   interpolation=cv2.INTER_AREA)
        pil_img = _crop_pil(frame_bgr, region)
        return self._infer(pil_img, prompt, max_tokens=max_tokens)

    def _process_frame(self, frame):
        """Extract all battle info from a 1920×1080 frame using Qwen VLM."""
        self._init_model()

        h, w = frame.shape[:2]
        if w != 1920 or h != 1080:
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)

        results = {}

        for field, region in [
            ("enemy_name",  R_ENEMY_NAME),
            ("enemy_hp",    R_ENEMY_HP),
            ("player_name", R_PLAYER_NAME),
            ("player_hp",   R_PLAYER_HP),
        ]:
            suffix = "" if field == "player_hp" else " If nothing is clearly visible, reply 'none'."
            raw = self._infer(_crop_pil(frame, region), _PROMPTS[field] + suffix, max_tokens=20)
            results[field] = _parse(field, raw)

        for i, region in enumerate([R_MOVE_1, R_MOVE_2, R_MOVE_3, R_MOVE_4], 1):
            pil_img = _crop_pil(frame, region)
            raw = self._infer(pil_img, _PROMPTS["move"], max_tokens=60)
            parsed = _parse("move", raw)

            # PP retry if missing from first response
            if isinstance(parsed, tuple) and parsed[1] is None:
                pp_prompt = ("On the right side of this image there is a large number and a "
                             "smaller number below it starting with '/'. What are they? "
                             "Reply only as XX/XX (e.g. 20/20).")
                pp_raw = self._infer(pil_img, pp_prompt, max_tokens=15)
                pp_m = re.search(r'(\d+)\s*/\s*(\d+)', pp_raw)
                if pp_m:
                    parsed = (parsed[0], f"{pp_m.group(1)}/{pp_m.group(2)}", parsed[2])

            name, pp, eff = parsed if isinstance(parsed, tuple) else (parsed, None, None)
            results[f"move_{i}"]     = name or ""
            results[f"move_{i}_pp"]  = pp or ""
            results[f"move_{i}_eff"] = eff or ""

        return results

    def _worker(self):
        while self._running:
            frame = None
            with self._lock:
                if self._frame_ready:
                    frame = self._frame
                    self._frame_ready = False

            if frame is not None:
                now = time.time()
                if now - self._last_process_time >= 5.0:  # ~4.6s per full cycle
                    try:
                        t0 = time.time()
                        results = self._process_frame(frame)
                        self._ocr_latency_ms = round((time.time() - t0) * 1000)
                        with self._lock:
                            self._results = results
                        self._last_process_time = now
                    except Exception as e:
                        print(f"OCR error: {e}")

            time.sleep(0.05)


# ---------------------------------------------------------------------------
# Info panel renderer
# ---------------------------------------------------------------------------

_STATE_COLORS = {
    STATE_BATTLE_IDLE:  (100, 200, 100),
    STATE_MOVE_SELECT:  (100, 200, 255),
    STATE_TEAM_SELECT:  (200, 200, 100),
    STATE_POST_BATTLE:  (200, 100, 200),
    STATE_PARTY_INFO:   (150, 150, 255),
    STATE_MATCHMAKING:  (150, 150, 150),
    STATE_UNKNOWN:      (80, 80, 80),
}

_EFF_COLORS = {
    "Super effective":    (50, 255, 50),
    "Not very effective": (80, 150, 255),
    "Has no effect":      (120, 120, 120),
    "Effective":          (200, 200, 200),
}


def draw_info_panel(panel, ocr_results, panel_w, panel_h):
    """Draw OCR results onto a right-side info panel."""
    panel[:] = (30, 30, 30)

    y = 30
    line_h = 28

    cv2.putText(panel, "BATTLE INFO", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 1)
    y += line_h + 8

    cv2.line(panel, (10, y), (panel_w - 10, y), (60, 60, 60), 1)
    y += 14

    # Player
    cv2.putText(panel, "PLAYER", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 100), 1)
    y += line_h
    cv2.putText(panel, ocr_results.get("player_name", "---"), (16, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    y += line_h
    hp = ocr_results.get("player_hp", "")
    if hp:
        cv2.putText(panel, f"HP: {hp}", (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)
    y += line_h + 10

    cv2.line(panel, (10, y), (panel_w - 10, y), (60, 60, 60), 1)
    y += 14

    # Enemy
    cv2.putText(panel, "ENEMY", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 1)
    y += line_h
    cv2.putText(panel, ocr_results.get("enemy_name", "---"), (16, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    y += line_h
    ehp = ocr_results.get("enemy_hp", "")
    if ehp:
        cv2.putText(panel, f"HP: {ehp}", (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 1)
    y += line_h + 10

    cv2.line(panel, (10, y), (panel_w - 10, y), (60, 60, 60), 1)
    y += 14

    # Moves
    cv2.putText(panel, "MOVES", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 100), 1)
    y += line_h
    for i in range(1, 5):
        name = ocr_results.get(f"move_{i}", "")
        pp   = ocr_results.get(f"move_{i}_pp", "")
        eff  = ocr_results.get(f"move_{i}_eff", "")
        label = name if name else "---"
        suffix = f"  {pp}" if pp else ""
        color = (255, 255, 200) if name else (70, 70, 70)
        cv2.putText(panel, f"{i}. {label}{suffix}", (14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += line_h - 6
        if eff:
            eff_color = _EFF_COLORS.get(eff, (180, 180, 180))
            cv2.putText(panel, f"   {eff}", (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, eff_color, 1)
        y += 22
