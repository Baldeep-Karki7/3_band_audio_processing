"""
record_demo.py
---------------
Records a short demo session for your report: captures a few seconds of
live microphone audio, runs it through the same 3-band EQ used in the app,
and saves everything you'd want as evidence in a report:

  1. original.wav   - the raw, unprocessed microphone recording
  2. processed.wav  - the same audio after passing through the EQ
  3. comparison.png - a 4-panel figure: original waveform, processed
                       waveform, original spectrum, processed spectrum
                       (static matplotlib plot, good for pasting into a
                       Word/PDF report - unlike the live pyqtgraph GUI,
                       this is just an image file).

This is a separate, offline-style script (not the live GUI) because a
report needs a fixed recording you can attach/replay, not a live view.

Usage examples:
    # Record 8 seconds with flat EQ (0 dB every band) - a "control" clip
    python record_demo.py --duration 8

    # Record 8 seconds with Bass +8dB, Mid -3dB, Treble +6dB
    python record_demo.py --duration 8 --bass 8 --mid -3 --treble 6

    # List audio devices first if the default mic isn't the right one
    python record_demo.py --list-devices
    python record_demo.py --duration 8 --input-device 2
"""

import argparse
import os
import sys

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

from audio_processor import ThreeBandEQ
from audio_stream import SAMPLE_RATE, BLOCK_SIZE

# Resolve relative to this script's own location (not the current working
# directory), so "demo_output" always ends up in the project folder
# regardless of where you ran `python record_demo.py` from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "demo_output")


def record_audio(duration_sec, samplerate, input_device=None):
    """Record `duration_sec` seconds of mono mic audio and return as float32."""
    print(f"Recording {duration_sec:.1f}s of audio... speak/play something now.")
    frames = int(duration_sec * samplerate)
    recording = sd.rec(
        frames,
        samplerate=samplerate,
        channels=1,
        dtype="float32",
        device=input_device,
    )
    sd.wait()  # block until recording finishes
    print("Recording finished.")
    return recording[:, 0]


def process_offline(eq, signal, block_size):
    """Run a full (non-real-time) signal through the EQ, block by block.

    This reuses the exact same ThreeBandEQ/BandFilter code the live app
    uses (same filter design, same zi state-carrying logic), just called
    in a simple loop instead of from an audio callback. That guarantees
    the recorded demo matches what you actually hear live.
    """
    n_blocks = len(signal) // block_size
    out_chunks = []
    for i in range(n_blocks):
        block = signal[i * block_size:(i + 1) * block_size]
        out_chunks.append(eq.process(block))

    remainder = len(signal) % block_size
    if remainder:
        # Pad the final partial block so sosfilt gets a consistent shape,
        # then trim the padding back off afterward.
        tail = signal[n_blocks * block_size:]
        padded = np.zeros(block_size, dtype=np.float32)
        padded[:remainder] = tail
        out_tail = eq.process(padded)[:remainder]
        out_chunks.append(out_tail)

    return np.concatenate(out_chunks)


def save_wav(path, signal, samplerate):
    """Save a float32 [-1, 1] signal as a 16-bit PCM WAV file."""
    int16_signal = np.clip(signal, -1.0, 1.0)
    int16_signal = (int16_signal * 32767).astype(np.int16)
    wavfile.write(path, samplerate, int16_signal)
    print(f"Saved: {path}")


def make_comparison_figure(path, original, processed, samplerate, block_size):
    """Save a 4-panel PNG: waveforms + spectra, original vs processed."""
    import matplotlib
    matplotlib.use("Agg")  # no display needed, just write a file
    import matplotlib.pyplot as plt

    def magnitude_db(signal):
        window = np.hanning(len(signal))
        spectrum = np.fft.rfft(signal * window)
        mag = np.abs(spectrum) / len(signal)
        return 20 * np.log10(mag + 1e-10)

    freqs = np.fft.rfftfreq(len(original), d=1.0 / samplerate)
    t = np.arange(len(original)) / samplerate

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    axes[0, 0].plot(t, original, color="grey", linewidth=0.6)
    axes[0, 0].set_title("Original Waveform")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].set_ylim(-1, 1)

    axes[0, 1].plot(t, processed, color="darkorange", linewidth=0.6)
    axes[0, 1].set_title("Processed Waveform (after EQ)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")
    axes[0, 1].set_ylim(-1, 1)

    axes[1, 0].semilogx(freqs[1:], magnitude_db(original)[1:], color="grey", linewidth=0.8)
    axes[1, 0].set_title("Original Spectrum")
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("Magnitude (dB)")
    axes[1, 0].set_ylim(-80, 20)

    axes[1, 1].semilogx(freqs[1:], magnitude_db(processed)[1:], color="darkorange", linewidth=0.8)
    axes[1, 1].set_title("Processed Spectrum (after EQ)")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("Magnitude (dB)")
    axes[1, 1].set_ylim(-80, 20)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Record a before/after EQ demo for your report.")
    parser.add_argument("--duration", type=float, default=8.0, help="Seconds to record (default: 8)")
    parser.add_argument("--bass", type=float, default=0.0, help="Bass gain in dB (-12 to +12)")
    parser.add_argument("--mid", type=float, default=0.0, help="Mid gain in dB (-12 to +12)")
    parser.add_argument("--treble", type=float, default=0.0, help="Treble gain in dB (-12 to +12)")
    parser.add_argument("--input-device", type=int, default=None, help="Input device index (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--outdir", type=str, default=OUTPUT_DIR, help=f"Output folder (default: {OUTPUT_DIR})")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    os.makedirs(args.outdir, exist_ok=True)

    original = record_audio(args.duration, SAMPLE_RATE, input_device=args.input_device)

    eq = ThreeBandEQ(fs=SAMPLE_RATE, block_size=BLOCK_SIZE)
    eq.set_bass_db(args.bass)
    eq.set_mid_db(args.mid)
    eq.set_treble_db(args.treble)
    print(f"Applying EQ -> Bass: {args.bass:+.1f} dB, Mid: {args.mid:+.1f} dB, Treble: {args.treble:+.1f} dB")

    processed = process_offline(eq, original, BLOCK_SIZE)

    save_wav(os.path.join(args.outdir, "original.wav"), original, SAMPLE_RATE)
    save_wav(os.path.join(args.outdir, "processed.wav"), processed, SAMPLE_RATE)
    make_comparison_figure(
        os.path.join(args.outdir, "comparison.png"),
        original, processed, SAMPLE_RATE, BLOCK_SIZE,
    )

    print(f"\nDone. Files saved in: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
