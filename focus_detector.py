"""
FocusDetector — identifies which button/slot is currently highlighted.

Uses yellow-score (high R+G, low B) as the detection signal, which
matches the game's yellow/gold highlight on the focused UI element.
Runs in <1ms per call (pure CV, no ML).

Regions are loaded from data/focus_regions.json, produced by
tools/annotate_focus.py.

Usage:
    fd = FocusDetector()
    slot_idx = fd.get_focus("MOVE_SELECT", frame)   # returns 0-3, or -1
    slot_idx, scores = fd.get_focus("TEAM_SELECT", frame, return_scores=True)
"""

import json
import os

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Interactive states that have focusable slots
# ---------------------------------------------------------------------------

FOCUSABLE_STATES = {"ACTION_SELECT", "MOVE_SELECT", "FORCED_SWITCH", "TEAM_SELECT", "POST_BATTLE"}

# Minimum yellow score for the winning slot to be considered a valid focus.
# Below this threshold we return -1 (transitioning / no clear focus).
MIN_YELLOW_THRESHOLD = 15.0

_DEFAULT_REGIONS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "focus_regions.json"
)


class FocusDetector:
    """
    Fast CV-based detector for which button/slot is currently focused.

    Loads calibrated region coordinates from focus_regions.json.
    Call get_focus(state, frame) each time you need the current focus.
    """

    def __init__(self, regions_path: str = _DEFAULT_REGIONS_PATH):
        if not os.path.exists(regions_path):
            raise FileNotFoundError(
                f"Focus regions file not found: {regions_path}\n"
                "Run tools/annotate_focus.py to create it."
            )
        with open(regions_path) as f:
            self._regions = json.load(f)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def get_focus(self, state: str, frame, return_scores: bool = False):
        """
        Return the index of the currently focused slot for the given state.

        Args:
            state        — one of the FOCUSABLE_STATES strings
            frame        — BGR image at 1920×1080 (or will be resized)
            return_scores — if True, also return the list of yellow scores

        Returns:
            slot_idx  — 0-based index of focused slot, or -1 if unclear
            scores    — (only if return_scores=True) list of float scores
        """
        if state not in self._regions:
            return (-1, []) if return_scores else -1

        h, w = frame.shape[:2]
        if w != 1920 or h != 1080:
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)

        scores = [
            self._yellow_score(frame, x, y, bw, bh)
            for (x, y, bw, bh) in self._regions[state]
        ]

        best_idx = int(np.argmax(scores))
        best_score = scores[best_idx]
        result = best_idx if best_score >= MIN_YELLOW_THRESHOLD else -1

        return (result, scores) if return_scores else result

    def slot_count(self, state: str) -> int:
        """Return the number of annotated slots for this state."""
        return len(self._regions.get(state, []))

    def states(self):
        """Return list of states that have annotated regions."""
        return list(self._regions.keys())

    # -----------------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------------

    @staticmethod
    def _yellow_score(frame, x: int, y: int, w: int, h: int) -> float:
        """
        Measure the yellow/gold signal in a region.
        Yellow = high (R+G)/2, low B.
        Returns mean of (R+G)/2 - B, clipped to ≥0.
        """
        crop = frame[y:y + h, x:x + w]
        if crop.size == 0:
            return 0.0
        b, g, r = cv2.split(crop)
        score = ((r.astype(np.int16) + g.astype(np.int16)) // 2
                 - b.astype(np.int16))
        return float(score.clip(0).mean())
