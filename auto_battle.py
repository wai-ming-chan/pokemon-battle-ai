"""
AutoBattle — state-driven battle automation.

Uses current_state (StateClassifier) + current_focus (FocusDetector) +
Qwen OCR (selection counter) to navigate all battle menus.

Observe → Act → Observe loop
────────────────────────────
Every action is gated by visual confirmation before AND after:
  Pre-click:   FocusDetector confirms cursor is on the correct slot
  Click:       send A (+ move cursor away for TEAM_SELECT Pokemon steps)
  Post-click:  either state transition or Qwen OCR counter increment

TEAM_SELECT phases
──────────────────
  nav       → navigate cursor to target slot using FocusDetector
  press     → cursor confirmed at target, send A this frame
  move_off  → wait _POST_A_WAIT, then send DOWN to expose badge
  ocr_wait  → wait _POST_MOVE_WAIT, then OCR counter to verify selection
  done_wait → Done pressed, _acted_state set, waiting for state change

Other states use simpler single-step logic:
  ACTION_SELECT / MOVE_SELECT / FORCED_SWITCH — navigate to slot 0, press A,
    verify via state transition.
  MATCHMAKING / POST_BATTLE — repeat A every 0.5 s until state changes.

Configuration
─────────────
Edit TEAM_POKEMON_SLOTS to choose which Pokemon to select (0-indexed,
top-to-bottom).  TEAM_DONE_SLOT is always 6 for a 7-region list.
"""

import re
import time
from dataclasses import dataclass
from typing import Optional

from controller import BTN_A, HAT_UP, HAT_DOWN, HAT_NEUTRAL

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TEAM_POKEMON_SLOTS = [1, 3, 4]   # which Pokemon slots to select (0-indexed)
TEAM_DONE_SLOT     = 6           # Done button — always last in the region list

# All TEAM_SELECT targets in order: Pokemon slots then Done
_TEAM_ALL_TARGETS = TEAM_POKEMON_SLOTS + [TEAM_DONE_SLOT]

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

_REPEAT_PRESS_INTERVAL = 0.5   # MATCHMAKING / POST_BATTLE repeat A interval

_TEAM_NAV_DELAY       = 0.15   # between D-pad navigation presses
_TEAM_POST_A_WAIT     = 0.5    # wait after pressing A before moving cursor away
_TEAM_POST_MOVE_WAIT  = 2.0    # wait after moving cursor before running OCR
_TEAM_RESET_GRACE     = 2.0    # leave TEAM_SELECT < this → treat as blip, keep state

# ---------------------------------------------------------------------------
# TEAM_SELECT counter OCR config
# Crop covers the "N/3" text at the bottom-left of the TEAM_SELECT screen.
# Region at 1920×1080: (x, y, w, h)
# ---------------------------------------------------------------------------

_COUNTER_REGION = (60, 900, 220, 90)
_COUNTER_PROMPT = (
    "What fraction is shown in the bottom-left of this image? "
    "Reply with only the fraction, e.g. 1/3 or 2/3 or 3/3."
)

# ---------------------------------------------------------------------------
# TEAM_SELECT phase constants
# ---------------------------------------------------------------------------

_T_NAV        = "nav"        # moving cursor toward current target
_T_PRESS      = "press"      # cursor confirmed at target, press A next frame
_T_MOVE_OFF   = "move_off"   # A pressed, waiting then moving cursor away
_T_OCR_WAIT   = "ocr_wait"   # cursor moved away, waiting then reading counter
_T_OCR_RECHECK = "ocr_recheck" # first OCR failed — re-read before re-pressing A
_T_DONE_WAIT  = "done_wait"  # Done pressed, waiting for state to change

# ---------------------------------------------------------------------------
# States where we just wait
# ---------------------------------------------------------------------------

_WAIT_STATES = frozenset({
    "BATTLE_IDLE", "ANIMATION", "MATCHMAKING_IN_PROGRESS", "UNKNOWN",
})

# ---------------------------------------------------------------------------
# Action type
# ---------------------------------------------------------------------------

@dataclass
class AutoAction:
    """One frame of controller input to inject."""
    buttons: int = 0
    hat: Optional[int] = None


_A    = AutoAction(buttons=BTN_A, hat=HAT_NEUTRAL)
_UP   = AutoAction(buttons=0,     hat=HAT_UP)
_DOWN = AutoAction(buttons=0,     hat=HAT_DOWN)


# ---------------------------------------------------------------------------
# AutoBattle
# ---------------------------------------------------------------------------

class AutoBattle:
    """
    Stateful observe→act→observe battle controller.

    Call get_action(state, focus, frame) each frame.
    Pass ocr=<BattleOCR instance> to enable Qwen OCR counter verification
    for TEAM_SELECT.  Without ocr, selection steps proceed optimistically.
    """

    def __init__(self, ocr=None):
        self._ocr = ocr   # BattleOCR — used for sync_infer during TEAM_SELECT
        self.reset()

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    def reset(self):
        """Reset all state.  Call when toggling auto-battle on."""
        # General
        self._acted_state    = ""
        self._prev_state     = ""
        self._repeat_next_at = 0.0

        # TEAM_SELECT
        self._team_target_idx = 0      # index into _TEAM_ALL_TARGETS
        self._team_phase      = _T_NAV
        self._team_next_at    = 0.0
        self._team_left_at    = 0.0    # time we last left TEAM_SELECT
        self._team_cursor     = -1     # tracked cursor slot; -1 = unknown (bootstrap from FocusDetector)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def get_action(self, current_state: str, current_focus: int,
                   frame=None, ocr_results: dict = None) -> Optional[AutoAction]:
        """
        Decide what input to send this frame.

        Args:
            current_state  — from StateClassifier
            current_focus  — from FocusDetector (-1 if unknown)
            frame          — latest BGR frame; used for OCR counter check

        Returns AutoAction or None.
        """
        self._on_state_entry(current_state)

        if current_state in _WAIT_STATES:
            return None

        if current_state == self._acted_state:
            return None

        if current_state in ("MATCHMAKING", "POST_BATTLE"):
            return self._repeat_press()

        if current_state == "ACTION_SELECT":
            return self._navigate_and_confirm(current_state, current_focus, target=0)

        if current_state == "MOVE_SELECT":
            target = self._pick_move_target(ocr_results)
            return self._navigate_and_confirm(current_state, current_focus, target=target)

        if current_state == "FORCED_SWITCH":
            return self._navigate_and_confirm(current_state, current_focus, target=0)

        if current_state == "TEAM_SELECT":
            return self._team_step(current_focus, frame)

        return None

    # -----------------------------------------------------------------------
    # State entry tracking
    # -----------------------------------------------------------------------

    def _on_state_entry(self, current_state: str):
        if current_state == self._prev_state:
            return

        now = time.time()

        if self._prev_state == "TEAM_SELECT":
            self._team_left_at = now

        if current_state == "TEAM_SELECT":
            away_for = now - self._team_left_at
            if away_for >= _TEAM_RESET_GRACE:
                self._team_target_idx = 0
                self._team_phase      = _T_NAV
                self._team_next_at    = 0.0

        self._repeat_next_at = 0.0
        self._prev_state = current_state

    # -----------------------------------------------------------------------
    # Simple state helpers
    # -----------------------------------------------------------------------

    def _repeat_press(self) -> Optional[AutoAction]:
        """Press A every _REPEAT_PRESS_INTERVAL seconds until state changes."""
        now = time.time()
        if now >= self._repeat_next_at:
            self._repeat_next_at = now + _REPEAT_PRESS_INTERVAL
            return _A
        return None

    def _navigate_and_confirm(self, state: str, focus: int,
                               target: int) -> Optional[AutoAction]:
        """Navigate to target slot via FocusDetector, press A, mark acted."""
        if focus < 0:
            return None
        if focus == target:
            self._acted_state = state
            return _A
        return _DOWN if focus < target else _UP

    # -----------------------------------------------------------------------
    # Move selection
    # -----------------------------------------------------------------------

    @staticmethod
    def _pick_move_target(ocr_results: dict) -> int:
        """
        Return the 0-based slot of the best move to use.

        Priority:
          1. Super effective
          2. Extremely effective
          3. Effective
          4. Slot 0 (first move) as fallback
        """
        if not ocr_results:
            return 0
        for eff in ("Super effective", "Extremely effective", "Effective"):
            for i in range(1, 5):
                if ocr_results.get(f"move_{i}_eff") == eff:
                    print(f"[AutoBattle] MOVE_SELECT: slot {i-1} is {eff}")
                    return i - 1
        print("[AutoBattle] MOVE_SELECT: no effective move found, using slot 0")
        return 0

    # -----------------------------------------------------------------------
    # TEAM_SELECT observe → act → observe
    # -----------------------------------------------------------------------

    def _team_step(self, focus: int, frame) -> Optional[AutoAction]:
        """
        TEAM_SELECT phase machine.

          nav        : D-pad until focus == target
          press      : send A (cursor confirmed at target)
          move_off   : wait _POST_A_WAIT, send DOWN to expose badge
          ocr_wait   : wait _POST_MOVE_WAIT, OCR counter
          ocr_recheck: first OCR failed — wait again and re-read before re-pressing
          done_wait  : Done pressed; outer loop sees state change and stops
        """
        if self._team_target_idx >= len(_TEAM_ALL_TARGETS):
            return None

        now    = time.time()
        target = _TEAM_ALL_TARGETS[self._team_target_idx]
        is_pokemon_step = self._team_target_idx < len(TEAM_POKEMON_SLOTS)

        # ── nav ──────────────────────────────────────────────────────────────
        if self._team_phase == _T_NAV:
            if now < self._team_next_at:
                return None
            if focus < 0:
                return None                     # detection not ready, wait
            if focus == target:
                self._team_phase = _T_PRESS     # confirmed — press next frame
                return None
            self._team_next_at = now + _TEAM_NAV_DELAY
            return _DOWN if focus < target else _UP

        # ── press ────────────────────────────────────────────────────────────
        elif self._team_phase == _T_PRESS:
            self._team_phase   = _T_MOVE_OFF
            self._team_next_at = now + _TEAM_POST_A_WAIT
            return _A

        # ── move_off ─────────────────────────────────────────────────────────
        elif self._team_phase == _T_MOVE_OFF:
            if now < self._team_next_at:
                return None
            if is_pokemon_step:
                # Move cursor off the selected slot so badge becomes visible
                self._team_phase   = _T_OCR_WAIT
                self._team_next_at = now + _TEAM_POST_MOVE_WAIT
                return _DOWN
            else:
                # Done button: mark acted, wait for state change
                self._acted_state = "TEAM_SELECT"
                self._team_phase  = _T_DONE_WAIT
                return None

        # ── ocr_wait ─────────────────────────────────────────────────────────
        elif self._team_phase == _T_OCR_WAIT:
            if now < self._team_next_at:
                return None

            expected = self._team_target_idx + 1   # 1 after 1st, 2 after 2nd…
            count    = self._read_selection_count(frame)

            if count == expected:
                print(f"[AutoBattle] TEAM_SELECT step {expected}/3 confirmed ✓")
                self._team_target_idx += 1
                self._team_phase   = _T_NAV
                self._team_next_at = now + _TEAM_NAV_DELAY
            else:
                # Don't re-press A immediately — OCR may have caught the counter
                # mid-animation.  Re-read once more before deciding to re-press.
                print(f"[AutoBattle] TEAM_SELECT step {expected}/3 OCR={count}, "
                      f"rechecking…")
                self._team_phase   = _T_OCR_RECHECK
                self._team_next_at = now + _TEAM_POST_MOVE_WAIT
            return None

        # ── ocr_recheck ───────────────────────────────────────────────────────
        elif self._team_phase == _T_OCR_RECHECK:
            if now < self._team_next_at:
                return None

            expected = self._team_target_idx + 1
            count    = self._read_selection_count(frame)

            if count == expected:
                # First read was bad (animation frame); selection is confirmed.
                print(f"[AutoBattle] TEAM_SELECT step {expected}/3 confirmed ✓ "
                      f"(recheck)")
                self._team_target_idx += 1
            else:
                # A genuinely didn't register — navigate back and re-press.
                print(f"[AutoBattle] TEAM_SELECT step {expected}/3 retry "
                      f"(recheck OCR={count})")

            self._team_phase   = _T_NAV
            self._team_next_at = now + _TEAM_NAV_DELAY
            return None

        # ── done_wait ────────────────────────────────────────────────────────
        elif self._team_phase == _T_DONE_WAIT:
            return None   # waiting for StateClassifier to see state change

        return None

    # -----------------------------------------------------------------------
    # Counter OCR helper
    # -----------------------------------------------------------------------

    def _read_selection_count(self, frame) -> int:
        """
        OCR the 'N/3' counter at the bottom-left of the TEAM_SELECT screen.
        Returns 1, 2, or 3 on success; -1 if OCR is unavailable or failed.
        """
        if frame is None or self._ocr is None:
            return -1
        try:
            raw = self._ocr.sync_infer(
                frame, _COUNTER_REGION, _COUNTER_PROMPT, max_tokens=8)
            m = re.search(r'([0123])/3', raw)
            if m:
                return int(m.group(1))
            print(f"[AutoBattle] counter OCR raw: {raw!r}")
        except Exception as e:
            print(f"[AutoBattle] counter OCR error: {e}")
        return -1
