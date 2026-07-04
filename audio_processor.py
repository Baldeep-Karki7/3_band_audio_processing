"""
audio_processor.py
-------------------
Owns the 3-band EQ chain and applies it to incoming audio blocks.

The important real-time detail handled here: scipy's sosfilt() is normally
called on a whole signal at once. If you call it fresh on every small block
(e.g. every 1024 samples) without saving state, you get an audible click/pop
at every block boundary because the filter "forgets" everything each time.

To fix this we:
  1. Keep a persistent "zi" (initial conditions) array per filter, updated
     after every block via sosfilt(..., zi=...) -> (output, new_zi).
  2. Protect gain changes (from slider updates on the GUI thread) with a
     lock, since the audio callback runs on a separate real-time thread.
  3. When gains change, we redesign the filter coefficients but deliberately
     KEEP the existing zi state (rather than resetting it to zero). This
     avoids a hard reset transient - the filter smoothly settles into the
     new response over the next few samples instead of clicking.
"""

import threading
import numpy as np
from scipy.signal import sosfilt, sosfilt_zi

import filters


class BandFilter:
    """A single EQ band (bass/mid/treble) with persistent filter state."""

    def __init__(self, design_func, fs):
        self._design_func = design_func
        self._fs = fs
        self.gain_db = 0.0
        self.sos = design_func(0.0, fs)
        # zi shape must match (n_sections, 2); scale by 0 since signal starts silent
        self.zi = sosfilt_zi(self.sos) * 0.0

    def set_gain(self, gain_db):
        """Recompute filter coefficients for a new gain value.

        Note: we do NOT reset self.zi here. Keeping the old state avoids
        an abrupt discontinuity (click) when the user moves a slider.
        """
        self.gain_db = gain_db
        self.sos = self._design_func(gain_db, self._fs)

    def process(self, block):
        """Filter one block of audio, carrying state to the next call."""
        out, self.zi = sosfilt(self.sos, block, zi=self.zi)
        return out


class ThreeBandEQ:
    """Bass -> Mid -> Treble filter chain, safe to update from another thread."""

    def __init__(self, fs, block_size=1024):
        self.fs = fs
        self._lock = threading.Lock()
        self.bass = BandFilter(filters.design_bass, fs)
        self.mid = BandFilter(filters.design_mid, fs)
        self.treble = BandFilter(filters.design_treble, fs)

        # Latest input/output blocks, kept for the GUI's live visualizer.
        # These are just copies of audio data (not filter state), so reading
        # them from the GUI thread under the same lock is cheap and safe.
        self._latest_input = np.zeros(block_size, dtype=np.float32)
        self._latest_output = np.zeros(block_size, dtype=np.float32)

        # --- Session recording state -------------------------------------
        # When recording is active, every block's input/output is appended
        # here (as small chunks, concatenated only once recording stops -
        # concatenating on every block would be wasteful for a long session).
        self._recording = False
        self._rec_input_chunks = []
        self._rec_output_chunks = []

    # --- called from the GUI thread whenever a slider moves ---------------
    def set_bass_db(self, gain_db):
        with self._lock:
            self.bass.set_gain(gain_db)

    def set_mid_db(self, gain_db):
        with self._lock:
            self.mid.set_gain(gain_db)

    def set_treble_db(self, gain_db):
        with self._lock:
            self.treble.set_gain(gain_db)

    # --- called from the audio callback (real-time thread) -----------------
    def process(self, block):
        """Run one audio block through the full bass->mid->treble chain.

        block: 1-D numpy float32 array (mono).
        """
        with self._lock:
            out = self.bass.process(block)
            out = self.mid.process(out)
            out = self.treble.process(out)

            # Simple safety clip to avoid harsh digital clipping artifacts
            # if a boosted band pushes samples outside [-1, 1].
            np.clip(out, -1.0, 1.0, out=out)
            out = out.astype(np.float32)

            # Stash copies for the visualizer. Copying a 1024-sample array
            # is cheap (microseconds) so this doesn't threaten real-time
            # performance, but we still do it inside the lock we already
            # hold, rather than adding a second lock.
            self._latest_input = block.copy()
            self._latest_output = out.copy()

            # If a recording session is active, append this block too.
            # Same reasoning as above: a cheap copy, done under the lock
            # we already hold, so no extra synchronization overhead.
            if self._recording:
                self._rec_input_chunks.append(block.copy())
                self._rec_output_chunks.append(out.copy())

        return out

    # --- called from the GUI thread (e.g. on a QTimer) ---------------------
    def get_latest_blocks(self):
        """Return copies of the most recent (input, output) audio blocks.

        Safe to call from the GUI thread - returns a snapshot rather than
        a live reference, so the visualizer can't race with the audio
        callback overwriting these arrays mid-read.
        """
        with self._lock:
            return self._latest_input.copy(), self._latest_output.copy()

    # --- recording controls (called from the GUI thread) --------------------
    def start_recording(self):
        """Begin capturing every subsequent block's input/output audio."""
        with self._lock:
            self._recording = True
            self._rec_input_chunks = []
            self._rec_output_chunks = []

    def stop_recording(self):
        """Stop capturing and return the full (original, processed) session.

        Returns (None, None) if nothing was recorded (e.g. stopped
        immediately after starting, before any blocks arrived).
        """
        with self._lock:
            self._recording = False
            if not self._rec_input_chunks:
                return None, None
            original = np.concatenate(self._rec_input_chunks)
            processed = np.concatenate(self._rec_output_chunks)
            self._rec_input_chunks = []
            self._rec_output_chunks = []
            return original, processed

    @property
    def is_recording(self):
        with self._lock:
            return self._recording
