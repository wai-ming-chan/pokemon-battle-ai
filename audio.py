"""
Audio passthrough — stream game audio from HDMI input to Mac speakers.

Uses sounddevice for low-latency audio streaming.
"""

import sounddevice as sd
import numpy as np
import threading


def find_capture_audio():
    """
    Find the HDMI capture device audio input index.
    Edit the name check below to match your capture device's name.
    """
    for i, dev in enumerate(sd.query_devices()):
        name = dev['name'].lower()
        if ('elgato' in name or '4k' in name or 'hdmi' in name or 'usb audio' in name):
            if dev['max_input_channels'] > 0:
                return i, dev['name']
    return None, None


def find_default_output():
    """Find the default audio output device index."""
    try:
        info = sd.query_devices(kind='output')
        # Find it in the full list
        for i, dev in enumerate(sd.query_devices()):
            if dev['name'] == info['name'] and dev['max_output_channels'] > 0:
                return i, dev['name']
    except Exception:
        pass
    return None, None


class AudioPassthrough:
    """Streams audio from HDMI input to speaker output."""

    def __init__(self, input_device=None, output_device=None,
                 samplerate=48000, channels=2, blocksize=1024):
        self._input_device = input_device
        self._output_device = output_device
        self._samplerate = samplerate
        self._channels = channels
        self._blocksize = blocksize
        self._stream = None
        self._muted = False
        self._running = False

    @property
    def muted(self):
        return self._muted

    def toggle_mute(self):
        self._muted = not self._muted
        return self._muted

    def start(self):
        """Start audio passthrough stream."""
        self._running = True
        self._stream = sd.Stream(
            samplerate=self._samplerate,
            blocksize=self._blocksize,
            device=(self._input_device, self._output_device),
            channels=self._channels,
            dtype='float32',
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        """Stop audio passthrough."""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _callback(self, indata, outdata, frames, time_info, status):
        """Audio callback — copy input to output (or silence if muted)."""
        if self._muted:
            outdata[:] = 0
        else:
            outdata[:] = indata
