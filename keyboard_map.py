"""
Keyboard-to-controller mapping with hold/release tracking.

Uses pynput to monitor keyboard state in a background thread.
Each frame, call get_controller_state() to get the current button/stick
state to send to the ESP32 via send_raw().

Keyboard layout:
    WASD        = D-pad
    Arrow keys  = Left stick
    J / Enter   = A
    K / Space   = B
    U           = X
    I           = Y
    Q           = L
    E           = R
    Z           = ZL
    C           = ZR
    1           = Minus
    2           = Plus
    H           = Home
    F10         = Toggle screen capture on/off
    F9          = Toggle clockwise circular stick movement
    F8          = Toggle auto-A (press A every 1 second)
    F7          = Toggle auto-battle mode
    F12         = Cycle display FPS (15 → 30 → 60)
    F6          = Trigger OCR on current frame
    F5          = Toggle recording (handled in play.py)
    F3          = Save single screenshot (960x540)
    F2          = Toggle game audio mute
    F1          = Toggle controller active
    Esc         = Quit (ignored when escape lock is ON)
    Shift+Esc   = Toggle escape lock on/off
"""

from pynput import keyboard as kb
from controller import (
    BTN_A, BTN_B, BTN_X, BTN_Y,
    BTN_L, BTN_R, BTN_ZL, BTN_ZR,
    BTN_PLUS, BTN_MINUS, BTN_HOME,
    HAT_UP, HAT_DOWN, HAT_LEFT, HAT_RIGHT,
    HAT_UP_LEFT, HAT_UP_RIGHT, HAT_DOWN_LEFT, HAT_DOWN_RIGHT,
    HAT_NEUTRAL, STICK_CENTER, STICK_MIN, STICK_MAX,
)
import threading

# ---------------------------------------------------------------------------
# Key → button mapping
# ---------------------------------------------------------------------------
# For regular character keys, use the character string.
# For special keys, use pynput Key enum values.

_CHAR_TO_BUTTON = {
    'j': BTN_A,
    'k': BTN_B,
    'u': BTN_X,
    'i': BTN_Y,
    'q': BTN_L,
    'e': BTN_R,
    'z': BTN_ZL,
    'c': BTN_ZR,
    '1': BTN_MINUS,
    '2': BTN_PLUS,
    'h': BTN_HOME,
}

_SPECIAL_TO_BUTTON = {
    kb.Key.enter: BTN_A,
    kb.Key.space: BTN_B,
}

# D-pad: WASD
_DPAD_KEYS = {'w', 'a', 's', 'd'}

# Left stick: arrow keys
_STICK_KEYS = {kb.Key.up, kb.Key.down, kb.Key.left, kb.Key.right}


def _resolve_dpad(held):
    """Resolve WASD keys to hat switch value."""
    up    = 'w' in held
    down  = 's' in held
    left  = 'a' in held
    right = 'd' in held

    if up and right:    return HAT_UP_RIGHT
    if up and left:     return HAT_UP_LEFT
    if down and right:  return HAT_DOWN_RIGHT
    if down and left:   return HAT_DOWN_LEFT
    if up:              return HAT_UP
    if down:            return HAT_DOWN
    if left:            return HAT_LEFT
    if right:           return HAT_RIGHT
    return HAT_NEUTRAL


def _resolve_stick(held_special):
    """Resolve arrow keys to left stick X/Y."""
    lx = STICK_CENTER
    ly = STICK_CENTER

    if kb.Key.left in held_special:   lx = STICK_MIN
    if kb.Key.right in held_special:  lx = STICK_MAX
    if kb.Key.up in held_special:     ly = STICK_MIN
    if kb.Key.down in held_special:   ly = STICK_MAX

    return lx, ly


class KeyboardInputManager:
    """Background keyboard listener that tracks held keys."""

    def __init__(self):
        self._held_chars = set()      # character keys currently held
        self._held_special = set()    # special keys currently held
        self._lock = threading.Lock()
        self._listener = None
        self.active = True            # controller forwarding active
        self._quit_requested = False
        self.escape_locked = False    # when True, plain Esc is ignored
        self._record_toggle = False   # pulse: True for one read after F5
        self._ocr_trigger = False     # pulse: True for one read after F6
        self._capture_toggle = False  # pulse: True for one read after F10
        self._auto_a_toggle = False   # pulse: True for one read after F8
        self._circular_toggle = False # pulse: True for one read after F9
        self._auto_battle_toggle = False  # pulse: True for one read after F7
        self._fps_cycle = False       # pulse: True for one read after F12
        self._mute_toggle = False     # pulse: True for one read after F2
        self._screenshot_requested = False  # pulse: True for one read after F3

    def start(self):
        self._listener = kb.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.daemon = True
        self._listener.start()

    def stop(self):
        if self._listener:
            self._listener.stop()

    def _on_press(self, key):
        with self._lock:
            try:
                ch = key.char
                if ch:
                    self._held_chars.add(ch.lower())
            except AttributeError:
                # Special key
                if key == kb.Key.f1:
                    self.active = not self.active
                elif key == kb.Key.f2:
                    self._mute_toggle = True
                elif key == kb.Key.f3:
                    self._screenshot_requested = True
                elif key == kb.Key.f5:
                    self._record_toggle = True
                elif key == kb.Key.f6:
                    self._ocr_trigger = True
                elif key == kb.Key.f7:
                    self._auto_battle_toggle = True
                elif key == kb.Key.f8:
                    self._auto_a_toggle = True
                elif key == kb.Key.f9:
                    self._circular_toggle = True
                elif key == kb.Key.f10:
                    self._capture_toggle = True
                elif key == kb.Key.f12:
                    self._fps_cycle = True
                elif key == kb.Key.esc:
                    shift_held = (kb.Key.shift   in self._held_special or
                                  kb.Key.shift_l in self._held_special or
                                  kb.Key.shift_r in self._held_special)
                    if shift_held:
                        self.escape_locked = not self.escape_locked
                    elif not self.escape_locked:
                        self._quit_requested = True
                else:
                    self._held_special.add(key)

    def _on_release(self, key):
        with self._lock:
            try:
                ch = key.char
                if ch:
                    self._held_chars.discard(ch.lower())
            except AttributeError:
                self._held_special.discard(key)

    @property
    def quit_requested(self):
        return self._quit_requested

    def pop_record_toggle(self):
        """Returns True once after F5 is pressed, then resets."""
        with self._lock:
            val = self._record_toggle
            self._record_toggle = False
            return val

    def pop_ocr_trigger(self):
        """Returns True once after F6 is pressed, then resets."""
        with self._lock:
            val = self._ocr_trigger
            self._ocr_trigger = False
            return val

    def pop_capture_toggle(self):
        """Returns True once after F11 is pressed, then resets."""
        with self._lock:
            val = self._capture_toggle
            self._capture_toggle = False
            return val

    def pop_auto_a_toggle(self):
        """Returns True once after F8 is pressed, then resets."""
        with self._lock:
            val = self._auto_a_toggle
            self._auto_a_toggle = False
            return val

    def pop_auto_battle_toggle(self):
        """Returns True once after F7 is pressed, then resets."""
        with self._lock:
            val = self._auto_battle_toggle
            self._auto_battle_toggle = False
            return val

    def pop_circular_toggle(self):
        """Returns True once after F9 is pressed, then resets."""
        with self._lock:
            val = self._circular_toggle
            self._circular_toggle = False
            return val

    def pop_fps_cycle(self):
        """Returns True once after F12 is pressed, then resets."""
        with self._lock:
            val = self._fps_cycle
            self._fps_cycle = False
            return val

    def pop_mute_toggle(self):
        """Returns True once after F2 is pressed, then resets."""
        with self._lock:
            val = self._mute_toggle
            self._mute_toggle = False
            return val

    def pop_screenshot_request(self):
        """Returns True once after F3 is pressed, then resets."""
        with self._lock:
            val = self._screenshot_requested
            self._screenshot_requested = False
            return val

    def get_held_keys_list(self):
        """Return list of currently held key names (for recording)."""
        with self._lock:
            keys = list(self._held_chars)
            for sk in self._held_special:
                keys.append(sk.name if hasattr(sk, 'name') else str(sk))
            return keys

    def get_controller_state(self):
        """
        Returns (buttons, hat, lx, ly, rx, ry) based on currently held keys.
        If controller is not active, returns all-neutral.
        """
        if not self.active:
            return 0, HAT_NEUTRAL, STICK_CENTER, STICK_CENTER, STICK_CENTER, STICK_CENTER

        with self._lock:
            chars = set(self._held_chars)
            specials = set(self._held_special)

        # Buttons
        buttons = 0
        for ch, btn in _CHAR_TO_BUTTON.items():
            if ch in chars:
                buttons |= btn
        for sk, btn in _SPECIAL_TO_BUTTON.items():
            if sk in specials:
                buttons |= btn

        # D-pad (WASD)
        hat = _resolve_dpad(chars)

        # Left stick (arrow keys)
        lx, ly = _resolve_stick(specials)

        # Right stick: not mapped (center)
        rx, ry = STICK_CENTER, STICK_CENTER

        return buttons, hat, lx, ly, rx, ry
