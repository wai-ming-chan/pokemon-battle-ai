# pokemon-battle-ai

A real-time AI assistant for Pokemon battles on Nintendo Switch, using computer vision,
a lightweight CNN for battle state recognition, and a multimodal VLM for game perception.

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

> **Note:** This project is under active development. More AI-driven features are planned and will be added over time.

<table>
  <tr>
    <td><img src="docs/battle.jpg" alt="Battle in progress"/></td>
    <td><img src="docs/result.jpg" alt="Post-battle result screen"/></td>
  </tr>
  <tr>
    <td align="center"><em>Battle in progress</em></td>
    <td align="center"><em>Post-battle result</em></td>
  </tr>
</table>

---

## Features

- **Keyboard control**: full Switch controller emulation (D-pad, face buttons, sticks, shoulders)
- **Battle state classifier**: MobileNetV3-Small CNN that identifies 9 game states in real time
- **Move OCR**: Qwen2.5-VL-3B reads move names, PP, and type effectiveness from the screen
- **Focus detector**: fast, pure-CV tracker that identifies which menu slot the cursor is on
- **Auto-battle mode**: navigates team selection, move selection, and post-battle screens automatically
- **Session recording**: saves frames and actions as JSONL for later training
- **Audio passthrough**: routes game audio from HDMI input to speakers
- **Live display**: resizable window with status bar showing FPS, battle state, and active inputs

---

## Requirements

- Python 3.10+
- HDMI capture device (recognized by `cv2.VideoCapture`)
- ESP32 connected via USB (controller emulator)
- Qwen2.5-VL-3B model weights (for OCR; see Setup)

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the Qwen2.5-VL-3B model

The model is not included due to its size. Download it and place it in the project root as `qwen2vl-3b/`. If you want to skip OCR, use the `--no-ocr` flag instead.

### 3. Set your capture device index

Run the following snippet to find which index corresponds to your HDMI input:

```python
import cv2
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(i, cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
```

Set `DEVICE_INDEX` in `play.py` accordingly (default: `0`).

### 4. Find your ESP32 serial port

```bash
ls /dev/tty.usb*
```

Pass it with `--port /dev/tty.usbmodemXXXX` or let auto-detection handle it.

### 5. Configure audio (optional)

`audio.py` searches for the HDMI input device by name. Edit `find_capture_audio()` to match your device if auto-detection fails.

---

## Usage

```bash
python play.py                          # video + OCR + audio
python play.py --no-ocr                 # skip Qwen (faster startup)
python play.py --no-audio               # no audio passthrough
python play.py --no-controller          # view-only, no ESP32
python play.py --record                 # start recording immediately
python play.py --port /dev/tty.usb...   # specify serial port
```

### Key bindings

Manual control is optional. With auto-battle enabled (F7), the program plays through battles without any keyboard input.

| Key | Action |
|-----|--------|
| WASD | D-pad |
| Arrow keys | Left stick |
| J / Enter | A |
| K / Space | B |
| U / I | X / Y |
| Q / E | L / R |
| Z / C | ZL / ZR |
| 1 / 2 | Minus / Plus |
| H | Home |
| F1 | Toggle controller on/off |
| F2 | Toggle audio mute |
| F3 | Save screenshot |
| F5 | Toggle session recording |
| F6 | Trigger OCR on current frame |
| **F7** | **Toggle auto-battle** |
| F8 | Toggle auto-A (press A every 1 s) |
| F9 | Toggle circular stick |
| F10 | Toggle screen capture |
| F12 | Cycle display FPS (15 / 30 / 60) |
| Esc | Quit |
| Shift+Esc | Toggle escape lock |

---

## Auto-battle configuration

Edit `auto_battle.py` to choose which Pokemon slots to select during team selection:

```python
TEAM_POKEMON_SLOTS = [1, 3, 4]   # 0-indexed, top-to-bottom
```

Press **F7** in-game to toggle auto-battle on or off at any time.

---

## Architecture

```
play.py              Main loop, orchestrates all subsystems
controller.py        ESP32 serial protocol and button/hat constants
keyboard_map.py      Keyboard listener, controller state and F-key pulses
audio.py             HDMI audio passthrough
battle_ocr.py        Qwen2.5-VL-3B OCR for move names, HP, and effectiveness
state_classifier.py  MobileNetV3-Small CNN, 9-class battle state classifier
focus_detector.py    CV yellow-score detector for focused menu slot
auto_battle.py       State machine for the observe-act-observe battle loop
display.py           Window compositing and status bar rendering
recorder.py          Session recorder, frames and actions to JSONL
utils.py             FPSCounter utility

data/
  focus_regions.json   Calibrated UI regions for focus detection

models/
  state_classifier.pt  Trained MobileNetV3-Small weights (9 classes)
```

---

## Battle states

The classifier recognises 9 states:

| State | Description |
|-------|-------------|
| `MATCHMAKING` | Lobby / mode select |
| `MATCHMAKING_IN_PROGRESS` | Waiting for opponent |
| `TEAM_SELECT` | Select 3 Pokemon screen |
| `BATTLE_IDLE` | Battle field, FIGHT/POKEMON buttons visible |
| `ACTION_SELECT` | FIGHT / POKEMON / RUN menu |
| `MOVE_SELECT` | Move list panel |
| `FORCED_SWITCH` | Fainted, must choose next Pokemon |
| `ANIMATION` | Move animation playing |
| `POST_BATTLE` | Result screen |

---

## Disclaimer

This project is developed for academic research purposes. Use responsibly and in accordance with the
terms of service of the games and platforms involved.

---

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.

You are free to use, modify, and share this work for non-commercial purposes. Commercial use is not permitted. If you use this work in your project or research, please credit the original author and link back to this repository.

[![CC BY-NC 4.0](https://licensebuttons.net/l/by-nc/4.0/88x31.png)](https://creativecommons.org/licenses/by-nc/4.0/)

Copyright (c) 2026 Wai-Ming Chan
