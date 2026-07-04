"""
filters.py
----------
Filter *design* code for the 3-band equalizer (Bass / Mid / Treble).

We use the classic "Audio EQ Cookbook" (RBJ cookbook) biquad formulas to
design proper audio tone-control filters:

    - Bass   -> Low-shelf filter   (boosts/cuts everything below f0)
    - Mid    -> Peaking filter     (boosts/cuts a bell-shaped band around f0)
    - Treble -> High-shelf filter  (boosts/cuts everything above f0)

These are the same filter types used in real mixing-console EQs and are
much more musical than plain Butterworth low/high-pass filters.

Each design function returns coefficients in "sos" (second-order-sections)
form: [[b0, b1, b2, a0, a1, a2]], which is the numerically stable format
expected by scipy.signal.sosfilt / sosfilt_zi.
"""

import numpy as np


def _low_shelf(f0, gain_db, fs, s=0.7):
    """Design a low-shelf biquad.

    f0      : shelf corner frequency (Hz)
    gain_db : boost/cut in dB (0 = flat/no change)
    fs      : sample rate (Hz)
    s       : shelf slope (1.0 = steepest without overshoot; ~0.7 is gentle)
    """
    A = 10 ** (gain_db / 40.0)  # sqrt of linear gain
    w0 = 2 * np.pi * f0 / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2)
    sqrtA = np.sqrt(A)

    b0 = A * ((A + 1) - (A - 1) * cos_w0 + 2 * sqrtA * alpha)
    b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
    b2 = A * ((A + 1) - (A - 1) * cos_w0 - 2 * sqrtA * alpha)
    a0 = (A + 1) + (A - 1) * cos_w0 + 2 * sqrtA * alpha
    a1 = -2 * ((A - 1) + (A + 1) * cos_w0)
    a2 = (A + 1) + (A - 1) * cos_w0 - 2 * sqrtA * alpha

    return _normalize(b0, b1, b2, a0, a1, a2)


def _high_shelf(f0, gain_db, fs, s=0.7):
    """Design a high-shelf biquad (mirror of the low-shelf formulas)."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2)
    sqrtA = np.sqrt(A)

    b0 = A * ((A + 1) + (A - 1) * cos_w0 + 2 * sqrtA * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
    b2 = A * ((A + 1) + (A - 1) * cos_w0 - 2 * sqrtA * alpha)
    a0 = (A + 1) - (A - 1) * cos_w0 + 2 * sqrtA * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
    a2 = (A + 1) - (A - 1) * cos_w0 - 2 * sqrtA * alpha

    return _normalize(b0, b1, b2, a0, a1, a2)


def _peaking(f0, gain_db, fs, q=1.0):
    """Design a peaking (bell) biquad.

    q : "quality factor" -> higher Q = narrower bell around f0.
        Q around 0.7-1.0 gives a wide, musical mid-band bump.
    """
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2 * q)

    b0 = 1 + alpha * A
    b1 = -2 * cos_w0
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * cos_w0
    a2 = 1 - alpha / A

    return _normalize(b0, b1, b2, a0, a1, a2)


def _normalize(b0, b1, b2, a0, a1, a2):
    """Return a single second-order-section row, normalized so a0 == 1."""
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    return sos


# ---------------------------------------------------------------------------
# Public band definitions. Feel free to tweak these corner frequencies.
# ---------------------------------------------------------------------------
BASS_FREQ = 200.0      # Hz - low-shelf corner
MID_FREQ = 1000.0      # Hz - peaking center
MID_Q = 0.8            # peaking bandwidth
TREBLE_FREQ = 4000.0   # Hz - high-shelf corner


def design_bass(gain_db, fs):
    return _low_shelf(BASS_FREQ, gain_db, fs)


def design_mid(gain_db, fs):
    return _peaking(MID_FREQ, gain_db, fs, q=MID_Q)


def design_treble(gain_db, fs):
    return _high_shelf(TREBLE_FREQ, gain_db, fs)
