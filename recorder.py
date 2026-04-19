"""
Training data recorder — saves (frame, action, state) tuples to disk.

Directory structure:
    recordings/
      session_20260409_143022/
        metadata.json
        frames/
          000000.jpg
          000001.jpg
          ...
        actions.jsonl
"""

import cv2
import json
import os
import time
from datetime import datetime


class SessionRecorder:
    """Records gameplay frames and actions for imitation learning."""

    def __init__(self, base_dir="recordings", record_fps=15):
        self.base_dir = base_dir
        self.record_fps = record_fps
        self._min_interval = 1.0 / record_fps
        self._session_dir = None
        self._frames_dir = None
        self._actions_file = None
        self._frame_id = 0
        self._last_save_time = 0

    def start_session(self):
        """Create a new recording session directory. Returns the path."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._session_dir = os.path.join(self.base_dir, f"session_{timestamp}")
        self._frames_dir = os.path.join(self._session_dir, "frames")
        os.makedirs(self._frames_dir, exist_ok=True)

        # Write metadata
        metadata = {
            "start_time": datetime.now().isoformat(),
            "record_fps": self.record_fps,
            "process_resolution": [960, 540],
            "version": "1.0",
        }
        with open(os.path.join(self._session_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        # Open actions file (append mode, crash-safe)
        self._actions_file = open(
            os.path.join(self._session_dir, "actions.jsonl"), "a"
        )
        self._frame_id = 0
        self._last_save_time = 0
        return self._session_dir

    def record_frame(self, frame, action_dict, timestamp):
        """
        Save a frame + action if enough time has passed since last save.
        Returns True if the frame was saved, False if skipped.
        """
        if self._actions_file is None:
            return False

        # FPS throttle
        if timestamp - self._last_save_time < self._min_interval:
            return False

        self._last_save_time = timestamp

        # Save frame as JPEG
        frame_filename = f"{self._frame_id:06d}.jpg"
        frame_path = os.path.join(self._frames_dir, frame_filename)
        cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Write action line
        record = {
            "t": round(timestamp, 3),
            "frame_id": self._frame_id,
            **action_dict,
        }
        self._actions_file.write(json.dumps(record) + "\n")
        self._actions_file.flush()

        self._frame_id += 1
        return True

    def end_session(self):
        """Close the current session."""
        if self._actions_file:
            self._actions_file.close()
            self._actions_file = None

        if self._session_dir:
            # Update metadata with end time and frame count
            meta_path = os.path.join(self._session_dir, "metadata.json")
            with open(meta_path, "r") as f:
                metadata = json.load(f)
            metadata["end_time"] = datetime.now().isoformat()
            metadata["total_frames"] = self._frame_id
            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=2)

            print(f"Session ended: {self._frame_id} frames in {self._session_dir}")
