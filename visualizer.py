"""
visualizer.py
-------------
Live visualization of the original (input) vs. processed (output) audio.

Layout:
  1. Waveform - TWO STACKED panels (Original on top, Processed below),
     each on its own axes. This used to be a single overlaid plot, but
     when the EQ gains are near 0 dB the input and output signals are
     almost identical, so the "processed" line was drawn directly on top
     of the "original" line and completely hid it. Stacking them in
     separate panels guarantees both are always visible, regardless of
     how similar the two signals are.
  2. Spectrum - one overlaid plot (frequency content differs more
     noticeably once EQ is applied, so overlay is still informative
     here), but drawn with the original as a dashed line on top of the
     processed solid line, so it can never be fully hidden either.

Design notes:
  - Uses pyqtgraph instead of matplotlib because pyqtgraph is built for
    fast, repeated redraws (matplotlib redraws are too slow for ~30fps
    live updates and would visibly lag behind the audio).
  - This widget does NOT touch the audio callback at all. It is driven by
    a QTimer on the GUI thread (see gui.py), which pulls the latest block
    via ThreeBandEQ.get_latest_blocks() and redraws. This keeps the
    real-time audio path completely untouched by plotting work.
"""

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt5.QtCore import Qt

# Colors: original = grey (reference), processed = orange (the "after" signal)
COLOR_INPUT = (200, 200, 200)
COLOR_OUTPUT = (255, 140, 0)


class VisualizerWidget(QWidget):
    def __init__(self, fs, block_size):
        super().__init__()
        self.fs = fs
        self.block_size = block_size

        pg.setConfigOptions(antialias=True)

        layout = QVBoxLayout()

        # --- Waveform: two stacked panels (guarantees both are visible) ---
        layout.addWidget(QLabel("Waveform - Original (mic input)"))
        self.wave_plot_in = pg.PlotWidget()
        self.wave_plot_in.setYRange(-1.0, 1.0)
        self.wave_plot_in.setLabel("bottom", "Sample")
        self.wave_plot_in.setLabel("left", "Amplitude")
        self.wave_curve_in = self.wave_plot_in.plot(
            pen=pg.mkPen(COLOR_INPUT, width=1.2)
        )
        layout.addWidget(self.wave_plot_in)

        layout.addWidget(QLabel("Waveform - Processed (after EQ)"))
        self.wave_plot_out = pg.PlotWidget()
        self.wave_plot_out.setYRange(-1.0, 1.0)
        self.wave_plot_out.setLabel("bottom", "Sample")
        self.wave_plot_out.setLabel("left", "Amplitude")
        self.wave_curve_out = self.wave_plot_out.plot(
            pen=pg.mkPen(COLOR_OUTPUT, width=1.2)
        )
        layout.addWidget(self.wave_plot_out)

        # Keep the two waveform panels zoomed/panned together on the x-axis
        self.wave_plot_out.setXLink(self.wave_plot_in)

        # --- Spectrum plot (overlay; dashed original drawn on top) --------
        layout.addWidget(QLabel("Frequency Spectrum (original vs. processed)"))
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.setLabel("bottom", "Frequency (Hz)")
        self.spec_plot.setLabel("left", "Magnitude (dB)")
        self.spec_plot.setLogMode(x=True, y=False)  # log-frequency axis, easier to read bass/mid/treble
        self.spec_plot.setYRange(-80, 20)
        self.spec_plot.addLegend(offset=(10, 10))
        # Processed drawn first (solid, underneath)...
        self.spec_curve_out = self.spec_plot.plot(
            pen=pg.mkPen(COLOR_OUTPUT, width=1.5), name="Processed"
        )
        # ...original drawn second (dashed, on top) so it's never fully hidden
        # even where the two spectra nearly coincide.
        dashed_pen = pg.mkPen(COLOR_INPUT, width=1.5, style=Qt.DashLine)
        self.spec_curve_in = self.spec_plot.plot(pen=dashed_pen, name="Original")
        layout.addWidget(self.spec_plot)

        self.setLayout(layout)

        # Precompute the frequency axis for the FFT (only depends on fs/block_size)
        self._freqs = np.fft.rfftfreq(self.block_size, d=1.0 / self.fs)
        # Avoid log(0) on the frequency axis by dropping the DC (0 Hz) bin
        self._freqs_for_plot = self._freqs[1:]
        self._sample_axis = np.arange(self.block_size)

        # A small Hann window reduces "spectral leakage" so the FFT plot
        # looks like clean peaks instead of smeared energy everywhere.
        self._window = np.hanning(self.block_size)

    def _magnitude_db(self, block):
        """Compute FFT magnitude in dB for one audio block."""
        windowed = block * self._window
        spectrum = np.fft.rfft(windowed)
        mag = np.abs(spectrum) / self.block_size
        mag_db = 20 * np.log10(mag + 1e-10)  # +1e-10 avoids log(0)
        return mag_db[1:]  # drop DC bin to match _freqs_for_plot

    def update_plots(self, input_block, output_block):
        """Redraw all plots with a new pair of (input, output) blocks."""
        # Waveform (two separate panels now, so both are always visible)
        self.wave_curve_in.setData(self._sample_axis, input_block)
        self.wave_curve_out.setData(self._sample_axis, output_block)

        # Spectrum
        mag_in_db = self._magnitude_db(input_block)
        mag_out_db = self._magnitude_db(output_block)
        self.spec_curve_out.setData(self._freqs_for_plot, mag_out_db)
        self.spec_curve_in.setData(self._freqs_for_plot, mag_in_db)
