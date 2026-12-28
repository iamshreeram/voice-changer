#!/usr/bin/env python3
"""Write the speech probe fixture as raw little-endian int16 mono PCM at RATE.

Usage (run with easy/.venv/bin/python):
    make_fixture.py <rate> <out.pcm> [chunk]

Source: server/test.wav (stereo or mono 16-bit). It is downmixed to mono,
resampled to RATE (resampy if installed, else linear interpolation), and
repeated if shorter than PROBE_BLOCKS blocks of block_samples(chunk, rate).
"""
import os
import sys
import wave

import numpy as np

EASY_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(EASY_DIR)
TEST_WAV = os.path.join(REPO_DIR, "server", "test.wav")
DEFAULT_CHUNK = 64
PROBE_BLOCKS = 12  # must match vc_easy.PROBE_BLOCKS


def block_samples(chunk, rate):
    return int(chunk) * 128 * int(rate) // 48000


def load_mono(path):
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise SystemExit("test.wav must be 16-bit PCM")
        channels = wav.getnchannels()
        src_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, src_rate


def resample(audio, src_rate, dst_rate):
    if src_rate == dst_rate:
        return audio
    try:
        import resampy

        return resampy.resample(audio, src_rate, dst_rate).astype(np.float32)
    except ImportError:
        pass
    out_len = int(round(len(audio) * dst_rate / float(src_rate)))
    positions = np.arange(out_len) * (src_rate / float(dst_rate))
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


def main(argv):
    if len(argv) not in (3, 4):
        sys.stderr.write("usage: make_fixture.py <rate> <out.pcm> [chunk]\n")
        return 2
    rate = int(argv[1])
    out_path = argv[2]
    chunk = int(argv[3]) if len(argv) == 4 else DEFAULT_CHUNK
    audio, src_rate = load_mono(TEST_WAV)
    audio = resample(audio, src_rate, rate)
    needed = PROBE_BLOCKS * block_samples(chunk, rate)
    if len(audio) < needed:
        audio = np.resize(audio, needed)
    if float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) < 0.01:
        sys.stderr.write("test audio is too quiet to be a useful probe\n")
        return 1
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as handle:
        handle.write(pcm.tobytes())
    os.replace(tmp_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
