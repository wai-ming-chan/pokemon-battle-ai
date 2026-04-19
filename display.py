"""
Display layer for the play window.

Owns all display geometry constants and rendering logic so that play.py
stays focused on orchestration.

Contents:
  Constants    WINDOW_TITLE, DISPLAY_W/H, INFO_PANEL_W, STATUS_H
  init_window_size()   compute initial window dimensions
  get_window_size()    query actual window size at runtime (AppKit-first on macOS)
  set_dock_icon()      set macOS dock icon once after first imshow
  build_frame()        composite game video + OCR panel → single image
  draw_status_bar()    render all status-bar items onto the composite image

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO ADD A NEW STATUS BAR ITEM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. If you need new runtime state, add a field to PlayState in play.py.
2. Add a cv2.putText (or cv2.circle) call inside draw_status_bar(),
   advancing x_cursor by the appropriate pixel width.
3. Right-anchored items (audio, REC) use win_w as the reference.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------

WINDOW_TITLE = "Pokemon Champion - Play Mode"
DISPLAY_W    = 1440   # initial game area width  (pixels)
DISPLAY_H    = 810    # initial game area height (pixels)
INFO_PANEL_W = 320    # right-side OCR info panel width
STATUS_H     = 32     # status bar height (fixed — never scales with window)

# ---------------------------------------------------------------------------
# macOS helpers
# ---------------------------------------------------------------------------

_dock_icon_set = False


def set_dock_icon():
    """
    Set the macOS dock icon to icon.png (if present).
    Must be called after the first cv2.imshow so NSApplication exists.
    Safe to call every frame — sets the icon only once.
    """
    global _dock_icon_set
    if _dock_icon_set:
        return
    _dock_icon_set = True
    try:
        import AppKit
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png")
        if os.path.exists(icon_path):
            img = AppKit.NSImage.alloc().initWithContentsOfFile_(icon_path)
            AppKit.NSApplication.sharedApplication().setApplicationIconImage_(img)
    except (ImportError, Exception):
        pass


def get_window_size(title: str, fallback_w: int, fallback_h: int) -> tuple[int, int]:
    """
    Return the current content area (w, h) of the named OpenCV window.

    On macOS, cv2.getWindowImageRect is unreliable — it often returns the size
    of the last rendered image rather than the true window size.  AppKit gives
    the real NSWindow content size in logical points.  Falls back to the cv2
    API, then to the provided fallback values.
    """
    try:
        import AppKit
        for win in AppKit.NSApplication.sharedApplication().windows():
            if win.title() == title:
                r = win.contentView().bounds()
                w, h = int(r.size.width), int(r.size.height)
                if w >= 320 and h >= 200:
                    return w, h
    except Exception:
        pass
    try:
        r = cv2.getWindowImageRect(title)
        if r[2] >= 320 and r[3] >= 200:
            return r[2], r[3]
    except Exception:
        pass
    return fallback_w, fallback_h


def init_window_size(has_ocr: bool) -> tuple[int, int]:
    """Return the initial window (w, h) before the first frame is shown."""
    w = DISPLAY_W + (INFO_PANEL_W if has_ocr else 0)
    h = DISPLAY_H + STATUS_H
    return w, h


# ---------------------------------------------------------------------------
# Frame compositing
# ---------------------------------------------------------------------------

def build_frame(
    frame_full,
    ocr_results: dict,
    win_w: int,
    win_h: int,
    has_ocr: bool,
) -> tuple:
    """
    Composite the game video, optional OCR panel, and an empty status bar
    into a single image sized to the current window.

    Returns:
        (display, game_h)
        display  — BGR image ready for cv2.imshow
        game_h   — pixel height of the game area (used by draw_status_bar)
    """
    panel_w = INFO_PANEL_W if has_ocr else 0
    game_w  = max(win_w - panel_w, 160)
    game_h  = max(win_h - STATUS_H, 90)

    game_display = cv2.resize(frame_full, (game_w, game_h),
                              interpolation=cv2.INTER_AREA)

    if has_ocr:
        from battle_ocr import draw_info_panel
        info_panel = np.zeros((game_h, panel_w, 3), dtype=np.uint8)
        draw_info_panel(info_panel, ocr_results, panel_w, game_h)
        top_row = np.hstack([game_display, info_panel])
    else:
        top_row = game_display

    statusbar = np.zeros((STATUS_H, win_w, 3), dtype=np.uint8)
    display   = np.vstack([top_row, statusbar])
    return display, game_h


# ---------------------------------------------------------------------------
# Status bar renderer
# ---------------------------------------------------------------------------

def draw_status_bar(
    display,
    game_h: int,
    win_w: int,
    state,          # PlayState — accessed via duck typing, no circular import
    hw,             # SimpleNamespace of hardware objects
    target_fps: int,
    buttons: int,
    hat: int,
    lx: int,
    ly: int,
):
    """
    Draw all status bar items onto the bottom strip of *display* in-place.

    Items drawn left-to-right:
      actual/target fps  |  OCR latency  |  AUTO-A  |  CTRL  |  button names
    Right-anchored:
      audio mute  |  REC indicator

    Args:
        display   — full composite image (modified in-place)
        game_h    — y-coordinate of the status bar top edge
        win_w     — total window width (for right-anchoring)
        state     — PlayState (fps_counter, auto_a_active, recording, rec_frame_count)
        hw        — hardware namespace (ocr, audio, kb)
        target_fps — currently selected FPS cap
        buttons, hat, lx, ly — current controller state for button display
    """
    from controller import buttons_str, STICK_CENTER

    bar_ty   = game_h + 22   # text baseline inside the status bar strip
    x_cursor = 6

    # FPS — "actual/target fps" (0 when capture is off)
    actual_fps = state.fps_counter.fps if state.capture_active else 0
    fps_text = f"{actual_fps:.0f}/{target_fps}fps"
    cv2.putText(display, fps_text, (x_cursor, bar_ty),
                cv2.FONT_HERSHEY_PLAIN, 1.2, (180, 180, 0), 1)
    x_cursor += 100

    # Battle state (from CNN classifier)
    if hw.state_clf:
        _STATE_COLORS = {
            "MATCHMAKING":             (140, 140, 140),
            "MATCHMAKING_IN_PROGRESS": (180, 180,   0),
            "TEAM_SELECT":             (200, 200, 100),
            "BATTLE_IDLE":             ( 80, 200,  80),
            "ACTION_SELECT":           (  0, 200, 255),
            "MOVE_SELECT":             (  0, 160, 255),
            "FORCED_SWITCH":           (255, 120,   0),
            "ANIMATION":               (140, 100, 200),
            "POST_BATTLE":             (200,  80, 200),
            "UNKNOWN":                 ( 60,  60,  60),
        }
        s = state.current_state
        s_color = _STATE_COLORS.get(s, (150, 150, 150))
        focus_suffix = f":{state.current_focus}" if state.current_focus >= 0 else ""
        s_text = s.replace("_", "-") + focus_suffix
        cv2.putText(display, s_text, (x_cursor, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, s_color, 1)
        x_cursor += max(180, len(s_text) * 9)

    # OCR latency
    if hw.ocr:
        ocr_lat = f"OCR:{hw.ocr.latency_ms}ms"
        cv2.putText(display, ocr_lat, (x_cursor, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (180, 180, 0), 1)
        x_cursor += 140

    # Escape lock indicator
    if hw.kb.escape_locked:
        cv2.putText(display, "ESC-LOCK", (x_cursor, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 200, 255), 1)
        x_cursor += 95

    # Auto-A indicator
    if state.auto_a_active:
        cv2.putText(display, "AUTO-A", (x_cursor, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 255), 1)
        x_cursor += 80

    # Auto-battle indicator
    if state.auto_battle_active:
        cv2.putText(display, "AUTO", (x_cursor, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 120), 1)
        x_cursor += 60

    # Circular stick indicator
    if state.circular_active:
        cv2.putText(display, "CIRC", (x_cursor, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 200, 255), 1)
        x_cursor += 60

    # Controller on/off
    color  = (200, 200, 200) if hw.kb.active else (80, 80, 80)
    label  = "CTRL" if hw.kb.active else "ctrl OFF"
    cv2.putText(display, label, (x_cursor, bar_ty),
                cv2.FONT_HERSHEY_PLAIN, 1.2, color, 1)
    x_cursor += 80

    # Currently pressed buttons
    btn_text = buttons_str(buttons, hat)
    if lx != STICK_CENTER or ly != STICK_CENTER:
        btn_text += f" Stick({lx},{ly})"
    if btn_text:
        cv2.putText(display, btn_text, (x_cursor, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (100, 255, 100), 1)

    # Audio status (right-anchored)
    if hw.audio:
        aud_text  = "MUTE" if hw.audio.muted else "SND"
        aud_color = (80, 80, 80) if hw.audio.muted else (100, 200, 100)
        cv2.putText(display, aud_text, (win_w - 200, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, aud_color, 1)

    # Recording indicator (right-anchored, red dot + counter)
    if state.recording:
        cv2.circle(display, (win_w - 14, game_h + 14), 7, (0, 0, 255), -1)
        cv2.putText(display, f"REC {state.rec_frame_count}", (win_w - 120, bar_ty),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 0, 255), 1)
