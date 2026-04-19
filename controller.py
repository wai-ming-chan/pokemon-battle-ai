"""
Switch 2 Controller — serial command sender for ESP32.

Sends 9-byte command frames to the ESP32 over UART serial.
The ESP32 firmware forwards these as USB HID reports to the Switch 2.

Frame format:
    [0xAB] [btn_lo] [btn_hi] [hat] [lx] [ly] [rx] [ry] [0x00]

Usage:
    ctrl = SwitchController("/dev/tty.usbmodem1101")
    ctrl.press(BTN_A)
    ctrl.press(BTN_A, duration=0.5)
    ctrl.dpad(HAT_UP)
    ctrl.stick_l(x=0xFF, y=0x80)   # full right
    ctrl.neutral()
    ctrl.close()
"""

import serial
import struct
import time

# ---------------------------------------------------------------------------
# Button bitmask (byte 0-1, little-endian)
# ---------------------------------------------------------------------------
BTN_Y       = 0x0001
BTN_B       = 0x0002
BTN_A       = 0x0004
BTN_X       = 0x0008
BTN_L       = 0x0010
BTN_R       = 0x0020
BTN_ZL      = 0x0040
BTN_ZR      = 0x0080
BTN_MINUS   = 0x0100
BTN_PLUS    = 0x0200
BTN_LSTICK  = 0x0400
BTN_RSTICK  = 0x0800
BTN_HOME    = 0x1000
BTN_CAPTURE = 0x2000

# ---------------------------------------------------------------------------
# Hat switch (D-pad) values
# ---------------------------------------------------------------------------
HAT_UP         = 0
HAT_UP_RIGHT   = 1
HAT_RIGHT      = 2
HAT_DOWN_RIGHT = 3
HAT_DOWN       = 4
HAT_DOWN_LEFT  = 5
HAT_LEFT       = 6
HAT_UP_LEFT    = 7
HAT_NEUTRAL    = 8

# ---------------------------------------------------------------------------
# Stick constants
# ---------------------------------------------------------------------------
STICK_CENTER = 0x80
STICK_MIN    = 0x00
STICK_MAX    = 0xFF

# Sync byte
_SYNC = 0xAB


class SwitchController:
    """Serial interface to the ESP32 Switch controller emulator."""

    def __init__(self, port, baud=115200):
        """
        Open serial connection to ESP32.

        port: serial device path, e.g. "/dev/tty.usbmodem1101" (macOS)
              Run `ls /dev/tty.usb*` to find it.
        """
        self.ser = serial.Serial(port, baud, timeout=0.1)
        time.sleep(0.5)  # wait for ESP32 to initialize
        self._buttons = 0
        self._hat = HAT_NEUTRAL
        self._lx = STICK_CENTER
        self._ly = STICK_CENTER
        self._rx = STICK_CENTER
        self._ry = STICK_CENTER
        self.neutral()

    def close(self):
        """Release everything and close serial port."""
        self.neutral()
        time.sleep(0.05)
        self.ser.close()

    # --- Low-level ---

    def _send(self):
        """Send the current state as a 9-byte frame."""
        frame = struct.pack("<BBBBBBBB",
                            self._buttons & 0xFF,
                            (self._buttons >> 8) & 0xFF,
                            self._hat,
                            self._lx,
                            self._ly,
                            self._rx,
                            self._ry,
                            0x00)
        self.ser.write(bytes([_SYNC]) + frame)
        self.ser.flush()

    def send_raw(self, buttons=0, hat=HAT_NEUTRAL,
                 lx=STICK_CENTER, ly=STICK_CENTER,
                 rx=STICK_CENTER, ry=STICK_CENTER):
        """Send a single raw frame (does not modify internal state)."""
        frame = struct.pack("<BBBBBBBB",
                            buttons & 0xFF,
                            (buttons >> 8) & 0xFF,
                            hat, lx, ly, rx, ry, 0x00)
        self.ser.write(bytes([_SYNC]) + frame)
        self.ser.flush()

    # --- State management ---

    def neutral(self):
        """Release all buttons, center sticks, neutral hat."""
        self._buttons = 0
        self._hat = HAT_NEUTRAL
        self._lx = STICK_CENTER
        self._ly = STICK_CENTER
        self._rx = STICK_CENTER
        self._ry = STICK_CENTER
        self._send()

    def hold_button(self, btn):
        """Hold a button (stays pressed until released)."""
        self._buttons |= btn
        self._send()

    def release_button(self, btn):
        """Release a specific button."""
        self._buttons &= ~btn
        self._send()

    def hold_hat(self, direction):
        """Hold D-pad direction."""
        self._hat = direction
        self._send()

    def release_hat(self):
        """Release D-pad to neutral."""
        self._hat = HAT_NEUTRAL
        self._send()

    def stick_l(self, x=STICK_CENTER, y=STICK_CENTER):
        """Set left stick position (0x00-0xFF, center=0x80)."""
        self._lx = x
        self._ly = y
        self._send()

    def stick_r(self, x=STICK_CENTER, y=STICK_CENTER):
        """Set right stick position."""
        self._rx = x
        self._ry = y
        self._send()

    # --- Convenience: press and release ---

    def press(self, btn, duration=0.1):
        """Press a button for `duration` seconds, then release."""
        self.hold_button(btn)
        time.sleep(duration)
        self.release_button(btn)
        time.sleep(0.05)

    def dpad(self, direction, duration=0.1):
        """Press a D-pad direction for `duration` seconds, then release."""
        self.hold_hat(direction)
        time.sleep(duration)
        self.release_hat()
        time.sleep(0.05)

    def press_a(self, duration=0.1):
        """Press A button."""
        self.press(BTN_A, duration)

    def press_b(self, duration=0.1):
        """Press B button."""
        self.press(BTN_B, duration)

    def press_up(self, duration=0.1):
        self.dpad(HAT_UP, duration)

    def press_down(self, duration=0.1):
        self.dpad(HAT_DOWN, duration)

    def press_left(self, duration=0.1):
        self.dpad(HAT_LEFT, duration)

    def press_right(self, duration=0.1):
        self.dpad(HAT_RIGHT, duration)

    def wait(self, seconds):
        """Do nothing for `seconds` (keeps current state)."""
        time.sleep(seconds)


# ---------------------------------------------------------------------------
# Display helpers — human-readable button/hat names for status bars
# ---------------------------------------------------------------------------

_BTN_DISPLAY = {
    BTN_A: "A", BTN_B: "B", BTN_X: "X", BTN_Y: "Y",
    BTN_L: "L", BTN_R: "R", BTN_ZL: "ZL", BTN_ZR: "ZR",
    BTN_MINUS: "-", BTN_PLUS: "+", BTN_HOME: "H",
}

_HAT_DISPLAY = {
    HAT_UP: "Up", HAT_UP_RIGHT: "UpR", HAT_RIGHT: "Right",
    HAT_DOWN_RIGHT: "DnR", HAT_DOWN: "Down", HAT_DOWN_LEFT: "DnL",
    HAT_LEFT: "Left", HAT_UP_LEFT: "UpL", HAT_NEUTRAL: "",
}


def buttons_str(buttons: int, hat: int) -> str:
    """Return a human-readable string of currently pressed buttons and D-pad."""
    parts = [name for mask, name in _BTN_DISPLAY.items() if buttons & mask]
    hat_name = _HAT_DISPLAY.get(hat, "")
    if hat_name:
        parts.append(hat_name)
    return "+".join(parts)


# ---------------------------------------------------------------------------
# Serial port auto-detection
# ---------------------------------------------------------------------------

def find_serial_port() -> str | None:
    """
    Auto-detect the ESP32 serial port on macOS.
    Checks common USB serial device name patterns.
    Returns the first match, or None if nothing is found.
    """
    import glob
    candidates = (glob.glob("/dev/tty.wchusbserial*") +
                  glob.glob("/dev/tty.usbmodem*") +
                  glob.glob("/dev/tty.usbserial*"))
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# CLI test mode
# ---------------------------------------------------------------------------


def main():
    import sys

    port = sys.argv[1] if len(sys.argv) > 1 else find_serial_port()
    if not port:
        print("Usage: python controller.py [serial_port]")
        print("No ESP32 serial port detected.")
        print("Try: ls /dev/tty.usb*")
        return

    print(f"Connecting to {port}...")
    ctrl = SwitchController(port)
    print("Connected! Running button test sequence...")
    print()

    tests = [
        ("A",     lambda: ctrl.press_a()),
        ("B",     lambda: ctrl.press_b()),
        ("X",     lambda: ctrl.press(BTN_X)),
        ("Y",     lambda: ctrl.press(BTN_Y)),
        ("Up",    lambda: ctrl.press_up()),
        ("Down",  lambda: ctrl.press_down()),
        ("Left",  lambda: ctrl.press_left()),
        ("Right", lambda: ctrl.press_right()),
        ("L",     lambda: ctrl.press(BTN_L)),
        ("R",     lambda: ctrl.press(BTN_R)),
        ("Plus",  lambda: ctrl.press(BTN_PLUS)),
    ]

    for name, action in tests:
        print(f"  Press {name}...", end=" ", flush=True)
        action()
        print("done")
        time.sleep(0.3)

    print()
    print("Test sequence complete.")
    ctrl.close()


if __name__ == "__main__":
    main()
