"""
gui.py
------
PyQt5 window with three sliders (Bass / Mid / Treble) plus Start/Stop.

Threading note: QSlider.valueChanged fires on the GUI (main) thread, while
the actual audio filtering happens on PortAudio's callback thread. We never
touch the GUI from the audio thread, and we only touch the EQ's gain values
through ThreeBandEQ's lock-protected setters - so this is safe in both
directions.
"""

import os
import sys
import time
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QSlider, QPushButton, QGroupBox, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer

from audio_processor import ThreeBandEQ
from audio_stream import AudioEngine, SAMPLE_RATE, BLOCK_SIZE
from visualizer import VisualizerWidget
from record_demo import save_wav, make_comparison_figure, OUTPUT_DIR

# How often the GUI redraws the waveform/spectrum plots. This is
# independent of the audio block rate - it's just a display refresh rate.
# ~30fps is smooth to the eye without wasting CPU on redraws.
VISUALIZER_REFRESH_MS = 33

# How often the recording elapsed-time label updates.
RECORD_TIMER_MS = 250

GAIN_MIN_DB = -12
GAIN_MAX_DB = 12


class BandSlider(QWidget):
    """One labeled vertical slider representing +-12 dB gain for a band."""

    def __init__(self, name, on_change):
        super().__init__()
        self._on_change = on_change

        layout = QVBoxLayout()
        self.value_label = QLabel("0 dB")
        self.value_label.setAlignment(Qt.AlignCenter)

        self.slider = QSlider(Qt.Vertical)
        self.slider.setMinimum(GAIN_MIN_DB)
        self.slider.setMaximum(GAIN_MAX_DB)
        self.slider.setValue(0)
        self.slider.setTickInterval(3)
        self.slider.setTickPosition(QSlider.TicksBothSides)
        self.slider.valueChanged.connect(self._changed)

        name_label = QLabel(name)
        name_label.setAlignment(Qt.AlignCenter)

        layout.addWidget(self.value_label)
        layout.addWidget(self.slider, alignment=Qt.AlignHCenter)
        layout.addWidget(name_label)
        self.setLayout(layout)

    def _changed(self, value):
        self.value_label.setText(f"{value:+d} dB")
        self._on_change(float(value))


class EqWindow(QWidget):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time 3-Band Equalizer")
        self.resize(720, 700)

        self.eq = ThreeBandEQ(fs=SAMPLE_RATE, block_size=BLOCK_SIZE)
        self.engine = AudioEngine(self.eq, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE)

        self._build_ui()

        # Timer that periodically pulls the latest audio blocks and
        # redraws the visualizer. Runs on the GUI thread only - never
        # touches the audio callback thread directly.
        self._viz_timer = QTimer(self)
        self._viz_timer.timeout.connect(self._refresh_visualizer)
        self._viz_timer.start(VISUALIZER_REFRESH_MS)

        # Timer that just updates the "Recording... Xs" label text.
        self._record_timer = QTimer(self)
        self._record_timer.timeout.connect(self._update_record_label)
        self._record_start_time = None

    def _build_ui(self):
        root = QVBoxLayout()

        info = QLabel(
            f"Sample rate: {SAMPLE_RATE} Hz | Block size: {BLOCK_SIZE} "
            f"samples (~{1000 * BLOCK_SIZE / SAMPLE_RATE:.0f} ms latency)"
        )
        info.setWordWrap(True)
        root.addWidget(info)

        sliders_box = QGroupBox("Bands")
        sliders_layout = QHBoxLayout()
        sliders_layout.addWidget(BandSlider("Bass", self.eq.set_bass_db))
        sliders_layout.addWidget(BandSlider("Mid", self.eq.set_mid_db))
        sliders_layout.addWidget(BandSlider("Treble", self.eq.set_treble_db))
        sliders_box.setLayout(sliders_layout)
        root.addWidget(sliders_box)

        controls_layout = QHBoxLayout()

        self.toggle_btn = QPushButton("Start")
        self.toggle_btn.clicked.connect(self._toggle_stream)
        controls_layout.addWidget(self.toggle_btn)

        self.record_btn = QPushButton("Start Recording")
        self.record_btn.clicked.connect(self._toggle_recording)
        self.record_btn.setEnabled(False)  # can't record until the stream is running
        controls_layout.addWidget(self.record_btn)

        root.addLayout(controls_layout)

        self.status_label = QLabel("Status: stopped")
        root.addWidget(self.status_label)

        self.record_status_label = QLabel("")
        root.addWidget(self.record_status_label)

        self.visualizer = VisualizerWidget(fs=SAMPLE_RATE, block_size=BLOCK_SIZE)
        root.addWidget(self.visualizer)

        self.setLayout(root)

    def _toggle_stream(self):
        try:
            if self.engine.is_running:
                if self.eq.is_recording:
                    self._stop_recording_and_save()
                self.engine.stop()
                self.toggle_btn.setText("Start")
                self.status_label.setText("Status: stopped")
                self.record_btn.setEnabled(False)
            else:
                self.engine.start()
                self.toggle_btn.setText("Stop")
                self.status_label.setText("Status: running (mic -> EQ -> speakers)")
                self.record_btn.setEnabled(True)
        except Exception as exc:
            QMessageBox.critical(self, "Audio error", str(exc))

    def _toggle_recording(self):
        if self.eq.is_recording:
            self._stop_recording_and_save()
        else:
            self.eq.start_recording()
            self._record_start_time = time.time()
            self._record_timer.start(RECORD_TIMER_MS)
            self.record_btn.setText("Stop && Save Recording")
            self.record_status_label.setText("Recording... 0.0s")

    def _update_record_label(self):
        elapsed = time.time() - self._record_start_time
        self.record_status_label.setText(f"Recording... {elapsed:.1f}s")

    def _stop_recording_and_save(self):
        self._record_timer.stop()
        self.record_btn.setText("Start Recording")
        original, processed = self.eq.stop_recording()

        if original is None:
            self.record_status_label.setText("Recording too short - nothing saved.")
            return

        self.record_status_label.setText("Saving recording...")
        QApplication.processEvents()  # let the label update before the (brief) save work

        try:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            save_wav(os.path.join(OUTPUT_DIR, "original.wav"), original, SAMPLE_RATE)
            save_wav(os.path.join(OUTPUT_DIR, "processed.wav"), processed, SAMPLE_RATE)
            make_comparison_figure(
                os.path.join(OUTPUT_DIR, "comparison.png"),
                original, processed, SAMPLE_RATE, BLOCK_SIZE,
            )
            duration = len(original) / SAMPLE_RATE
            self.record_status_label.setText(
                f"Saved {duration:.1f}s recording to: {OUTPUT_DIR}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save error", str(exc))
            self.record_status_label.setText("Save failed - see error dialog.")

    def _refresh_visualizer(self):
        """Pull the latest audio blocks and redraw the plots.

        Only does work while the stream is running, so the plots don't
        needlessly redraw flat zero-lines while stopped.
        """
        if not self.engine.is_running:
            return
        input_block, output_block = self.eq.get_latest_blocks()
        self.visualizer.update_plots(input_block, output_block)

    def closeEvent(self, event):
        self._viz_timer.stop()
        if self.eq.is_recording:
            self._stop_recording_and_save()
        self.engine.stop()
        event.accept()


def run_app():
    app = QApplication(sys.argv)
    window = EqWindow()
    window.show()
    sys.exit(app.exec_())
