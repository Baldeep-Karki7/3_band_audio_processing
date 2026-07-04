"""
main.py
-------
Entry point for the real-time 3-band equalizer mini project.

Run:
    python main.py

Run with --list-devices to see available audio input/output devices first
(useful if the default mic/speaker picked by your OS isn't the one you want):
    python main.py --list-devices
"""

import sys


def main():
    if "--list-devices" in sys.argv:
        from audio_stream import list_devices
        list_devices()
        return

    from gui import run_app
    run_app()


if __name__ == "__main__":
    main()
