#!/usr/bin/env python3
"""Exit 0 if both devices open as float32 streams at RATE, else exit 1.

Usage (run with easy/.venv/bin/python):
    probe_rate.py <input_device_index> <output_device_index> <rate>

Channels: 1 input channel (the microphone is mono for the server) and up to
2 output channels (BlackHole 2ch). Only the device-open check is done; no audio is played.
"""
import sys


def probe(in_index, out_index, rate):
    import sounddevice as sd

    in_info = sd.query_devices(in_index)
    out_info = sd.query_devices(out_index)
    in_channels = min(int(in_info["max_input_channels"]), 1)
    out_channels = min(int(out_info["max_output_channels"]), 2)
    if in_channels < 1:
        raise RuntimeError("input device %d has no input channels" % in_index)
    if out_channels < 1:
        raise RuntimeError("output device %d has no output channels" % out_index)
    sd.check_input_settings(device=in_index, channels=in_channels, dtype="float32", samplerate=rate)
    sd.check_output_settings(device=out_index, channels=out_channels, dtype="float32", samplerate=rate)


def main(argv):
    if len(argv) != 4:
        sys.stderr.write("usage: probe_rate.py <input_index> <output_index> <rate>\n")
        return 2
    in_index = int(argv[1])
    out_index = int(argv[2])
    rate = int(argv[3])
    try:
        probe(in_index, out_index, rate)
    except Exception as err:
        sys.stderr.write("rate %d not supported by devices %d/%d: %s\n" % (rate, in_index, out_index, err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
