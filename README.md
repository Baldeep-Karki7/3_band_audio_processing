# Real-Time 3-Band Audio Equalizer

This project is a simple real-time audio equalizer built in Python. It captures live microphone input, applies independent Bass, Mid, and Treble adjustments, and plays the processed audio back through the speakers or headphones.

## What the project does

- Processes live audio in real time
- Uses three digital filters for bass, mid, and treble control
- Provides a graphical user interface for adjusting gain levels
- Displays the input and processed audio visually
- Saves demo audio and comparison output for reporting purposes

## Project files

The main Python files are:

- `audio_processor.py` – handles the equalizer processing logic
- `audio_stream.py` – manages the live audio stream
- `filters.py` – defines the filter coefficients
- `gui.py` – creates the user interface
- `visualizer.py` – displays waveform and spectrum plots
- `record_demo.py` – records demo audio and generates comparison output
- `main.py` – starts the application

## Demo outputs

Example audio and visualization files are stored in the `demo_output` directory, including:

- `demo_output/original.wav`
- `demo_output/processed.wav`
- `demo_output/comparison.png`

## How to run

Install the required packages:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
python main.py
```

## Notes

This project demonstrates core DSP concepts such as real-time block processing, IIR filtering, and state persistence between audio blocks.
