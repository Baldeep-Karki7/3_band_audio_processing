"""
audio_stream.py
----------------
Handles real-time microphone-in / speaker-out using sounddevice.

We use a single duplex Stream (one callback that receives mic input and
writes speaker output) rather than PyAudio, because sounddevice:
  - hands us numpy float32 arrays directly (no manual byte packing/unpacking)
  - has a simpler callback signature
  - handles both blocking and callback-based use well

The callback runs on a dedicated high-priority audio thread managed by
PortAudio (sounddevice's backend). It must return quickly - no GUI calls,
no heavy allocation, no blocking I/O inside it - otherwise you get
underruns (crackling/dropouts). All we do here is call eq.process().
"""

import sounddevice as sd
import numpy as np

BLOCK_SIZE = 1024     # samples per block (~23ms @ 44.1kHz) - latency/stability tradeoff
SAMPLE_RATE = 44100    # Hz
CHANNELS = 1           # mono in/out keeps the DSP + GUI simple for this mini project


class AudioEngine:
    """Wraps a sounddevice duplex stream and routes audio through a processor."""

    def __init__(self, processor, samplerate=SAMPLE_RATE,
                 blocksize=BLOCK_SIZE, channels=CHANNELS,
                 input_device=None, output_device=None):
        self.processor = processor
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.channels = channels
        self.input_device = input_device
        self.output_device = output_device
        self._stream = None

    def _callback(self, indata, outdata, frames, time_info, status):
        """Called by PortAudio for every audio block. Keep this fast."""
        if status:
            # e.g. input/output underflow - just print, don't crash the stream
            print(f"[audio warning] {status}")

        # indata shape: (frames, channels) -> take mono channel as 1-D array
        mono_in = indata[:, 0].astype(np.float32)

        mono_out = self.processor.process(mono_in)

        outdata[:, 0] = mono_out
        if self.channels > 1:
            # duplicate mono to any extra output channels
            for ch in range(1, self.channels):
                outdata[:, ch] = mono_out

    def start(self):
        self._stream = sd.Stream(
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            dtype="float32",
            channels=self.channels,
            device=(self.input_device, self.output_device),
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @property
    def is_running(self):
        return self._stream is not None and self._stream.active


def list_devices():
    """Print available audio devices - useful for picking input_device/output_device."""
    print(sd.query_devices())
