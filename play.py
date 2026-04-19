"""
Play Mode — live capture + keyboard control + OCR + audio + recording.

Play Pokemon Champion on Switch 2 through your Mac keyboard while
viewing real-time battle OCR info and recording training data.

Usage:
    python play.py                          # play with audio + OCR
    python play.py --record                 # play + record from start
    python play.py --port /dev/tty.usb...   # specify serial port
    python play.py --no-controller          # view only, no ESP32
    python play.py --no-ocr                 # disable OCR panel
    python play.py --no-audio               # disable game audio

Controls:
    WASD        = D-pad
    Arrow keys  = Left stick
    J / Enter   = A          K / Space = B
    U = X       I = Y
    Q = L       E = R        Z = ZL    C = ZR
    1 = Minus   2 = Plus     H = Home
    F1          = Toggle controller active
    F2          = Toggle game audio mute
    F3          = Save screenshot
    F5          = Toggle recording
    F6          = Trigger OCR on current frame
    F7          = Toggle auto-battle mode (state-driven automation)
    F8          = Toggle auto-A (press A every 1 second)
    F9          = Toggle clockwise circular stick movement
    F10         = Toggle screen capture on/off
    F12         = Cycle display FPS (15 → 30 → 60)
    Esc         = Quit (ignored when escape lock is ON)
    Shift+Esc   = Toggle escape lock

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ARCHITECTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  controller.py       ESP32 serial protocol, button/hat constants & display names
  keyboard_map.py    Keyboard listener → controller state + F-key pulse flags
  audio.py            Audio passthrough (HDMI input → system output)
  battle_ocr.py       Qwen2.5-VL-3B battle OCR (background thread, on-demand)
  state_classifier.py MobileNetV3-Small battle state classifier (background thread)
  focus_detector.py   CV-based focused slot detector (fast, no ML)
  recorder.py         Session recording — frames + actions → JSONL
  utils.py            Shared utilities (FPSCounter)
  display.py          Window helpers, frame compositing, status bar rendering
  play.py             Orchestration: PlayState, hardware wiring, main loop

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO ADD A NEW FEATURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
New toggle key:
    1. Add a pulse flag + pop_X() to KeyboardInputManager  (keyboard_map.py)
    2. Add a state field to PlayState below                 (play.py)
    3. Add an `if kb.pop_X()` block in _handle_toggles()   (play.py)
    4. Optionally add a status bar indicator in             (display.py)
       draw_status_bar()

New hardware subsystem:
    1. Add init logic in _setup_hardware()
    2. Add the object to the returned hw namespace
    3. Add cleanup in the teardown block at the end of main()

New status bar item:
    → See display.py draw_status_bar() docstring
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import argparse
import math
import os
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import numpy as np

from controller import SwitchController, BTN_A, HAT_DOWN, find_serial_port
from keyboard_map import KeyboardInputManager
from utils import FPSCounter
from display import (
    WINDOW_TITLE, STATUS_H,
    init_window_size, get_window_size,
    set_dock_icon, build_frame, draw_status_bar,
)

# ---------------------------------------------------------------------------
# Capture / processing config
# ---------------------------------------------------------------------------

DEVICE_INDEX       = 0
CAPTURE_W          = 1920
CAPTURE_H          = 1080
PROCESS_W          = 1920    # resolution used for recording and OCR
PROCESS_H          = 1080
FPS_OPTIONS        = [15, 30, 60]   # F12 cycles through these


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

@dataclass
class PlayState:
    """
    All mutable runtime state for the main play loop.

    Keeping state here (rather than as loose variables in main) makes it
    easy to see what exists and to add new fields for new features.
    """
    # Frame counters
    frame_count:       int   = 0
    rec_frame_count:   int   = 0
    # FPS control
    fps_idx:           int   = 0        # index into FPS_OPTIONS; default = 15 fps
    _last_frame_time:  float = 0.0
    # Feature toggles
    capture_active:    bool  = True
    auto_a_active:     bool  = False
    _last_auto_a_time: float = 0.0
    circular_active:    bool  = False
    auto_battle_active: bool  = False
    # Recording
    recording:         bool  = False
    recorder:          object = None
    # Latest OCR results from background thread
    ocr_results:       dict  = field(default_factory=dict)
    # Battle state classifier results
    current_state:     str   = "UNKNOWN"
    current_focus:     int   = -1
    # FPS measurement
    fps_counter:       FPSCounter = field(default_factory=FPSCounter)


# ---------------------------------------------------------------------------
# Hardware setup
# ---------------------------------------------------------------------------

def _setup_hardware(args) -> SimpleNamespace:
    """
    Initialise all hardware subsystems and return them as a namespace.

    To add a new subsystem:
        1. Initialise it here (or conditionally based on an args flag).
        2. Attach it to `hw` so _handle_toggles() and main() can reach it.
        3. Add teardown at the end of main().
    """
    from auto_battle import AutoBattle
    hw = SimpleNamespace(args=args, cap=None, ctrl=None,
                         audio=None, kb=None, ocr=None,
                         state_clf=None, focus_det=None,
                         auto_battle=None)  # set after ocr is initialised

    # Video capture (HDMI input via cv2.VideoCapture)
    hw.cap = cv2.VideoCapture(DEVICE_INDEX)
    hw.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_W)
    hw.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
    hw.cap.set(cv2.CAP_PROP_FPS, 15)
    actual_w = int(hw.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(hw.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Capture: {actual_w}x{actual_h}")

    # ESP32 controller
    if not args.no_controller:
        port = args.port or find_serial_port()
        if port:
            print(f"Controller: {port}")
            hw.ctrl = SwitchController(port)
        else:
            print("No ESP32 serial port found. Running without controller.")

    # Audio passthrough
    if not args.no_audio:
        from audio import AudioPassthrough, find_capture_audio, find_default_output
        in_idx, in_name   = find_capture_audio()
        out_idx, out_name = find_default_output()
        if in_idx is not None and out_idx is not None:
            print(f"Audio: {in_name} → {out_name}")
            hw.audio = AudioPassthrough(input_device=in_idx, output_device=out_idx)
            hw.audio.start()
        else:
            print("Audio: HDMI input or output device not found.")

    # Keyboard listener
    hw.kb = KeyboardInputManager()
    hw.kb.start()
    print("Keyboard listener started.")

    # OCR engine (Qwen2.5-VL-3B, loads model lazily on first F6 press)
    if not args.no_ocr:
        print("Loading OCR engine...")
        from battle_ocr import BattleOCR
        hw.ocr = BattleOCR()
        hw.ocr.start()
        print("OCR ready.")

    # Battle state classifier (MobileNetV3-Small, loads lazily on first frame)
    from state_classifier import StateClassifier
    hw.state_clf = StateClassifier()
    hw.state_clf.start()
    print("State classifier ready.")

    # Focus detector (CV-based, no ML — instantaneous)
    from focus_detector import FocusDetector
    try:
        hw.focus_det = FocusDetector()
        print("Focus detector ready.")
    except FileNotFoundError as e:
        print(f"Focus detector: {e}")

    # Auto-battle controller (needs ocr reference for TEAM_SELECT counter)
    from auto_battle import AutoBattle
    hw.auto_battle = AutoBattle(ocr=hw.ocr)
    print("Auto-battle controller ready.")

    return hw


# ---------------------------------------------------------------------------
# Toggle handler
# ---------------------------------------------------------------------------

def _handle_toggles(kb: KeyboardInputManager, state: PlayState,
                    hw: SimpleNamespace, frame_small=None):
    """
    Process all F-key pulse flags from the keyboard listener.

    Called every loop iteration regardless of capture state so that
    toggles like F8 (auto-A) and F1 (controller) always respond.

    To add a new toggle:
        1. Add a pulse flag + pop_X() to KeyboardInputManager (keyboard_map.py)
        2. Add a state field to PlayState above
        3. Add an `if kb.pop_X()` block here
    """
    # F5 — recording on/off
    if kb.pop_record_toggle():
        state.recording = not state.recording
        if state.recording and state.recorder is None:
            from recorder import SessionRecorder
            state.recorder = SessionRecorder(record_fps=hw.args.fps)
            session_path = state.recorder.start_session()
            print(f"Recording to: {session_path}")
        print("Recording ON" if state.recording else "Recording OFF")

    # F2 — audio mute
    if kb.pop_mute_toggle() and hw.audio:
        muted = hw.audio.toggle_mute()
        print("Audio MUTED" if muted else "Audio ON")

    # F10 — capture on/off
    if kb.pop_capture_toggle():
        if state.capture_active:
            state.capture_active = False
            print("Capture OFF")
        else:
            state.capture_active = True
            for _ in range(5):   # flush stale buffered frames
                hw.cap.read()
            print("Capture ON")

    # F7 — auto-battle toggle
    if kb.pop_auto_battle_toggle():
        state.auto_battle_active = not state.auto_battle_active
        if state.auto_battle_active:
            hw.auto_battle.reset()
            print("Auto-battle ON")
        else:
            print("Auto-battle OFF")

    # F8 — auto-A toggle
    if kb.pop_auto_a_toggle():
        state.auto_a_active = not state.auto_a_active
        print("Auto-A ON" if state.auto_a_active else "Auto-A OFF")

    # F9 — circular stick toggle
    if kb.pop_circular_toggle():
        state.circular_active = not state.circular_active
        print("Circular ON" if state.circular_active else "Circular OFF")

    # F12 — cycle display FPS
    if kb.pop_fps_cycle():
        state.fps_idx = (state.fps_idx + 1) % len(FPS_OPTIONS)
        print(f"FPS: {FPS_OPTIONS[state.fps_idx]}")

    # F3 — save screenshot (only when capture is active)
    if kb.pop_screenshot_request() and frame_small is not None:
        os.makedirs("screenshots", exist_ok=True)
        fname = f"screenshots/frame_{state.frame_count:06d}.png"
        cv2.imwrite(fname, frame_small)
        print(f"Screenshot saved: {fname}")

    # F6 — trigger OCR on current frame
    if kb.pop_ocr_trigger() and hw.ocr and frame_small is not None:
        hw.ocr.force_run(frame_small)
        print("OCR triggered")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Play Pokemon Champion with keyboard control")
    parser.add_argument("--record",        action="store_true", help="Start recording immediately")
    parser.add_argument("--fps",           type=int, default=15, help="Recording FPS (default: 15)")
    parser.add_argument("--port",          type=str, default=None, help="ESP32 serial port")
    parser.add_argument("--no-controller", action="store_true", help="View only, no ESP32")
    parser.add_argument("--no-ocr",        action="store_true", help="Disable OCR panel")
    parser.add_argument("--no-audio",      action="store_true", help="Disable game audio")
    args = parser.parse_args()

    hw    = _setup_hardware(args)
    state = PlayState(recording=args.record)

    if state.recording:
        from recorder import SessionRecorder
        state.recorder = SessionRecorder(record_fps=args.fps)
        session_path = state.recorder.start_session()
        print(f"Recording to: {session_path}")

    print()
    print("=== CONTROLS ===")
    print("  Face buttons:   J=A   K=B   U=X   I=Y   (Enter=A  Space=B)")
    print("  D-pad:          W=Up  S=Down  A=Left  D=Right")
    print("  Left stick:     Arrow keys")
    print("  Shoulders:      Q=L   E=R   Z=ZL   C=ZR")
    print("  System:         1=Minus  2=Plus  H=Home")
    print("  ---")
    print("  F1=Controller on/off   F2=Mute audio")
    print("  F3=Save screenshot     F5=Toggle recording   F6=Trigger OCR")
    print("  F7=Toggle A-Down combo F8=Toggle auto-A      F9=Toggle circular")
    print("  F10=Capture on/off")
    print("  F12=Cycle FPS")
    print("  Esc=Quit (ignored when locked)   Shift+Esc=Toggle escape lock")
    print("================")
    print()

    # Create window
    init_w, init_h = init_window_size(hw.ocr is not None)
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, init_w, init_h)

    frame_small = None   # latest processed frame; None until first capture

    # -------------------------------------------------------------------------
    # Main loop
    # -------------------------------------------------------------------------
    while True:

        # 1. Controller input — always runs, even when capture is off
        buttons, hat, lx, ly, rx, ry = hw.kb.get_controller_state()

        # Auto-A: inject BTN_A once per second (overrides F1 disable)
        if state.auto_a_active:
            now = time.time()
            if now - state._last_auto_a_time >= 1.0:
                buttons |= BTN_A
                state._last_auto_a_time = now

        # Auto-battle: state-driven input (overrides manual input when active)
        if state.auto_battle_active:
            action = hw.auto_battle.get_action(
                state.current_state, state.current_focus, frame_small,
                ocr_results=state.ocr_results)
            if action is not None:
                buttons |= action.buttons
                if action.hat is not None:
                    hat = action.hat

        # Circular stick: override left stick with clockwise rotation (~1.5s/rev)
        if state.circular_active:
            angle = (time.time() * (2 * math.pi / 1.5)) % (2 * math.pi)
            radius = 0xFE
            lx = max(0, min(255, int(0x80 + radius * math.sin(angle))))
            ly = max(0, min(255, int(0x80 - radius * math.cos(angle))))

        if hw.ctrl and (hw.kb.active or state.auto_a_active or state.circular_active or state.auto_battle_active):
            hw.ctrl.send_raw(buttons, hat, lx, ly, rx, ry)

        # 2. OCR results (poll latest; actual work happens on F6 press)
        if hw.ocr:
            state.ocr_results = hw.ocr.get_results()

        # 3. F-key toggles — always runs
        _handle_toggles(hw.kb, state, hw,
                        frame_small if state.capture_active else None)

        # target_fps is needed by both the status bar and the FPS pacer
        target_fps = FPS_OPTIONS[state.fps_idx]

        # 4. Capture off — show placeholder with status bar and skip video work
        if not state.capture_active:
            win_w, win_h = get_window_size(WINDOW_TITLE, init_w, init_h)
            ph_game_h = win_h - STATUS_H
            ph = np.zeros((win_h, win_w, 3), dtype=np.uint8)
            cv2.putText(ph, "CAPTURE OFF  (F10 to resume)",
                        (20, ph_game_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 1)
            draw_status_bar(ph, ph_game_h, win_w, state, hw,
                            target_fps, buttons, hat, lx, ly)
            cv2.imshow(WINDOW_TITLE, ph)
            cv2.waitKey(50)
            if hw.kb.quit_requested:
                break
            continue

        # 5. FPS pacing
        now = time.time()
        if now - state._last_frame_time < 1.0 / target_fps:
            cv2.waitKey(1)
            continue
        state._last_frame_time = now

        # 6. Capture frame
        ret, frame_full = hw.cap.read()
        if not ret:
            print("No frame — check HDMI.")
            break
        state.frame_count += 1
        state.fps_counter.tick()
        frame_small = cv2.resize(frame_full, (PROCESS_W, PROCESS_H),
                                 interpolation=cv2.INTER_AREA)

        # 7. State classifier — submit frame; poll latest result
        if hw.state_clf:
            hw.state_clf.submit_frame(frame_small)
            state.current_state = hw.state_clf.get_state()

        # Focus detector — only run for interactive states
        if hw.focus_det and state.current_state in {
            "ACTION_SELECT", "MOVE_SELECT", "FORCED_SWITCH", "TEAM_SELECT", "POST_BATTLE"
        }:
            state.current_focus = hw.focus_det.get_focus(
                state.current_state, frame_small)
        else:
            state.current_focus = -1

        # 8. Record frame
        if state.recording and state.recorder:
            action = {
                "buttons": buttons, "hat": hat,
                "lx": lx, "ly": ly, "rx": rx, "ry": ry,
                "keys": hw.kb.get_held_keys_list(),
            }
            if state.ocr_results:
                action["ocr"] = state.ocr_results
            if state.recorder.record_frame(frame_small, action, time.time()):
                state.rec_frame_count += 1

        # 9. Build and show display
        win_w, win_h = get_window_size(WINDOW_TITLE, init_w, init_h)
        display, game_h = build_frame(
            frame_full, state.ocr_results, win_w, win_h, hw.ocr is not None)
        draw_status_bar(display, game_h, win_w, state, hw,
                        target_fps, buttons, hat, lx, ly)
        cv2.imshow(WINDOW_TITLE, display)
        set_dock_icon()

        cv2.waitKey(1)
        if hw.kb.quit_requested:
            break

    # -------------------------------------------------------------------------
    # Teardown
    # -------------------------------------------------------------------------
    hw.kb.stop()
    if hw.state_clf:
        hw.state_clf.stop()
    if hw.ocr:
        hw.ocr.stop()
    if hw.audio:
        hw.audio.stop()
    if state.recording and state.recorder:
        state.recorder.end_session()
        print(f"Session saved. {state.rec_frame_count} frames recorded.")
    if hw.ctrl:
        hw.ctrl.neutral()
        hw.ctrl.close()
    hw.cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
