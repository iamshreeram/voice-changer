"""Authoritative spec for easy/vc_easy.py pure functions (DESIGN.md Revision 4).

Run (stdlib only, no hardware):  python3 -m unittest discover -s easy -p "test_vc_easy.py" -v
"""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vc_easy  # noqa: E402
from vc_easy import VCError  # noqa: E402


def dev(index, name, inch=0, outch=0, rate=48000):
    return {
        "kind": "audioinput" if inch else "audiooutput",
        "index": index,
        "name": name,
        "hostAPI": "Core Audio",
        "maxInputChannels": inch,
        "maxOutputChannels": outch,
        "default_samplerate": rate,
        "available_samplerates": [],
    }


MIC = dev(0, "MacBook Pro Microphone", inch=1)
BH2_IN = dev(1, "BlackHole 2ch", inch=2)
BH16_IN = dev(2, "BlackHole 16ch", inch=16)
ZOOM_IN = dev(3, "ZoomAudioDevice", inch=2)
TEAMS_IN = dev(4, "Microsoft Teams Audio", inch=1)
SPK = dev(10, "MacBook Pro Speakers", outch=2)
BH2_OUT = dev(11, "BlackHole 2ch", outch=2)
BH16_OUT = dev(12, "BlackHole 16ch", outch=16)
ZOOM_OUT = dev(13, "ZoomAudioDevice", outch=2)


def info(ins, outs):
    return {"serverAudioInputDevices": ins, "serverAudioOutputDevices": outs}


class PickDevicesTest(unittest.TestCase):
    def test_normal_selection(self):
        r = vc_easy.pick_devices(info([MIC, BH2_IN, ZOOM_IN], [SPK, BH2_OUT, ZOOM_OUT]))
        self.assertEqual(r["in_index"], 0)
        self.assertEqual(r["out_index"], 11)
        self.assertEqual(r["in_name"], "MacBook Pro Microphone")
        self.assertEqual(r["out_name"], "BlackHole 2ch")

    def test_2ch_chosen_when_16ch_also_present(self):
        r = vc_easy.pick_devices(info([MIC, BH16_IN, BH2_IN], [SPK, BH16_OUT, BH2_OUT]))
        self.assertEqual(r["out_index"], 11)

    def test_exact_name_case_insensitive(self):
        o = dev(11, "blackhole 2CH", outch=2)
        r = vc_easy.pick_devices(info([MIC], [SPK, o]))
        self.assertEqual(r["out_index"], 11)

    def test_missing_blackhole_gives_brew_hint(self):
        with self.assertRaises(VCError) as cm:
            vc_easy.pick_devices(info([MIC], [SPK, ZOOM_OUT]))
        self.assertIn("brew install --cask blackhole-2ch", str(cm.exception))

    def test_out_name_override_exact(self):
        r = vc_easy.pick_devices(info([MIC], [SPK, BH16_OUT, BH2_OUT]), out_name="BlackHole 16ch")
        self.assertEqual(r["out_index"], 12)

    def test_out_name_substring_unique_ok(self):
        r = vc_easy.pick_devices(info([MIC], [SPK, BH2_OUT]), out_name="Blackhole")
        self.assertEqual(r["out_index"], 11)

    def test_out_name_substring_ambiguous_rejected(self):
        with self.assertRaises(VCError) as cm:
            vc_easy.pick_devices(info([MIC], [SPK, BH16_OUT, BH2_OUT]), out_name="Black")
        self.assertIn("BlackHole 16ch", str(cm.exception))
        self.assertIn("BlackHole 2ch", str(cm.exception))

    def test_blackhole_never_chosen_as_input_even_with_hint(self):
        with self.assertRaises(VCError):
            vc_easy.pick_devices(info([BH2_IN], [BH2_OUT]), mic_name="BlackHole")
        with self.assertRaises(VCError):
            vc_easy.pick_devices(info([MIC, BH2_IN], [SPK, BH2_OUT]), mic_name="BlackHole 2ch")

    def test_mic_hint_selects_unique_match(self):
        usb = dev(5, "USB Audio Microphone", inch=1)
        r = vc_easy.pick_devices(info([MIC, usb, BH2_IN], [BH2_OUT]), mic_name="usb")
        self.assertEqual(r["in_index"], 5)

    def test_mic_hint_ambiguous_rejected(self):
        usb = dev(5, "USB Audio Microphone", inch=1)
        with self.assertRaises(VCError):
            vc_easy.pick_devices(info([MIC, usb, BH2_IN], [BH2_OUT]), mic_name="Microphone")

    def test_mic_hint_no_match_rejected(self):
        with self.assertRaises(VCError):
            vc_easy.pick_devices(info([MIC, BH2_IN], [BH2_OUT]), mic_name="Nonexistent")

    def test_default_mic_skips_virtual_devices(self):
        usb = dev(5, "USB Audio Microphone", inch=1)
        r = vc_easy.pick_devices(info([ZOOM_IN, TEAMS_IN, BH2_IN, usb], [BH2_OUT]))
        self.assertEqual(r["in_index"], 5)

    def test_default_mic_prefers_macbook_microphone(self):
        usb = dev(5, "USB Audio Microphone", inch=1)
        r = vc_easy.pick_devices(info([usb, MIC, BH2_IN], [BH2_OUT]))
        self.assertEqual(r["in_index"], 0)

    def test_only_virtual_inputs_rejected(self):
        with self.assertRaises(VCError):
            vc_easy.pick_devices(info([BH2_IN, ZOOM_IN, TEAMS_IN], [BH2_OUT]))

    def test_empty_lists_rejected(self):
        with self.assertRaises(VCError):
            vc_easy.pick_devices(info([], [BH2_OUT]))
        with self.assertRaises(VCError):
            vc_easy.pick_devices(info([MIC], []))
        with self.assertRaises(VCError):
            vc_easy.pick_devices({})


class PickRateTest(unittest.TestCase):
    def test_48k_preferred(self):
        calls = []

        def probe(i, o, r):
            calls.append((i, o, r))
            return True

        self.assertEqual(vc_easy.pick_rate(MIC, BH2_OUT, probe), 48000)
        self.assertEqual(calls, [(0, 11, 48000)])

    def test_falls_back_to_44100(self):
        self.assertEqual(vc_easy.pick_rate(MIC, BH2_OUT, lambda i, o, r: r == 44100), 44100)

    def test_none_supported_names_both_devices(self):
        with self.assertRaises(VCError) as cm:
            vc_easy.pick_rate(MIC, BH2_OUT, lambda i, o, r: False)
        msg = str(cm.exception)
        self.assertIn("MacBook Pro Microphone", msg)
        self.assertIn("BlackHole 2ch", msg)
        self.assertIn("48000", msg)
        self.assertIn("44100", msg)

    def test_probe_exception_counts_as_unsupported(self):
        def probe(i, o, r):
            if r == 48000:
                raise RuntimeError("boom")
            return True

        self.assertEqual(vc_easy.pick_rate(MIC, BH2_OUT, probe), 44100)


class ConfigTest(unittest.TestCase):
    def _write(self, text):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "config.env")
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_defaults_when_file_missing(self):
        c = vc_easy.load_config("/nonexistent/dir/config.env")
        self.assertEqual(c["PORT"], 18888)
        self.assertEqual(c["CHUNK"], 64)
        self.assertEqual(c["PITCH"], 0)
        self.assertEqual(c["MIC_NAME"], "")
        self.assertEqual(c["OUT_NAME"], "BlackHole 2ch")

    def test_comments_blank_lines_and_overrides(self):
        p = self._write("# comment\n\nPORT=19000\n  CHUNK = 32  \nPITCH=-5 # inline\nMIC_NAME=\"USB Mic\"\nOUT_NAME='BlackHole 16ch'\n")
        c = vc_easy.load_config(p)
        self.assertEqual((c["PORT"], c["CHUNK"], c["PITCH"]), (19000, 32, -5))
        self.assertEqual(c["MIC_NAME"], "USB Mic")
        self.assertEqual(c["OUT_NAME"], "BlackHole 16ch")

    def test_unknown_keys_ignored_incl_removed_voice_slot(self):
        c = vc_easy.load_config(self._write("FOO=bar\nVOICE_SLOT=2\n"))
        self.assertNotIn("FOO", c)
        self.assertNotIn("VOICE_SLOT", c)

    def test_bad_int_rejected(self):
        with self.assertRaises(VCError):
            vc_easy.load_config(self._write("PORT=abc\n"))

    def test_out_of_range_rejected(self):
        for bad in ("PORT=80", "PORT=70000", "CHUNK=8", "CHUNK=1000", "PITCH=30", "PITCH=-25"):
            with self.subTest(bad=bad), self.assertRaises(VCError):
                vc_easy.load_config(self._write(bad + "\n"))

    def test_range_boundaries_ok(self):
        c = vc_easy.load_config(self._write("PORT=1024\nCHUNK=16\nPITCH=-24\n"))
        self.assertEqual((c["PORT"], c["CHUNK"], c["PITCH"]), (1024, 16, -24))
        c = vc_easy.load_config(self._write("PORT=65535\nCHUNK=512\nPITCH=24\n"))
        self.assertEqual((c["PORT"], c["CHUNK"], c["PITCH"]), (65535, 512, 24))


class BlockSamplesTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual(vc_easy.block_samples(64, 48000), 8192)
        self.assertEqual(vc_easy.block_samples(64, 44100), 7526)
        self.assertEqual(vc_easy.block_samples(32, 48000), 4096)
        self.assertEqual(vc_easy.block_samples(256, 48000), 32768)


def sample(open_=True, inf=0, outf=0, inr=0.0, outr=0.0):
    return {"streamsOpen": open_, "inFrames": inf, "outFrames": outf, "inRms": inr, "outRms": outr}


class ClassifyAudioTest(unittest.TestCase):
    def test_streams_closed(self):
        s = [sample(False), sample(False)]
        self.assertEqual(vc_easy.classify_audio(s), "streams_closed")

    def test_empty_samples_is_waiting_or_closed(self):
        self.assertIn(vc_easy.classify_audio([]), ("streams_closed", "waiting"))

    def test_open_but_frames_not_increasing(self):
        s = [sample(True, 5, 5), sample(True, 5, 5)]
        self.assertEqual(vc_easy.classify_audio(s), "no_frames")

    def test_mic_silent(self):
        s = [sample(True, 1, 1, 0.0, 0.0), sample(True, 10, 10, 0.0001, 0.0)]
        self.assertEqual(vc_easy.classify_audio(s), "streams_open_mic_silent")

    def test_mic_present_output_silent(self):
        s = [sample(True, 1, 1, 0.05, 0.0), sample(True, 10, 10, 0.08, 0.0)]
        self.assertEqual(vc_easy.classify_audio(s), "mic_present_output_silent")

    def test_output_frames_not_increasing_is_not_verified(self):
        s = [sample(True, 1, 3, 0.05, 0.05), sample(True, 10, 3, 0.08, 0.05)]
        self.assertEqual(vc_easy.classify_audio(s), "mic_present_output_silent")

    def test_verified(self):
        s = [sample(True, 1, 1, 0.05, 0.0), sample(True, 10, 9, 0.08, 0.04)]
        self.assertEqual(vc_easy.classify_audio(s), "verified")

    def test_threshold_is_respected(self):
        s = [sample(True, 1, 1, 0.01, 0.01), sample(True, 10, 10, 0.01, 0.01)]
        self.assertEqual(vc_easy.classify_audio(s, threshold=0.003), "verified")
        self.assertEqual(vc_easy.classify_audio(s, threshold=0.02), "streams_open_mic_silent")


def tone(n, amp=8000, f=220.0, rate=48000):
    return [int(amp * math.sin(2 * math.pi * f * i / rate)) for i in range(n)]


class CheckProbeOutputTest(unittest.TestCase):
    def test_ok_after_warmup_with_silent_warmup_blocks(self):
        n = 8192
        blocks = [[0] * n for _ in range(4)] + [tone(n) for _ in range(8)]
        r = vc_easy.check_probe_output(blocks, expected_len=n)
        self.assertGreater(r["rms"], 0.003)
        self.assertEqual(r["n_blocks"], 8)

    def test_all_zero_pcm_rejected(self):
        n = 8192
        with self.assertRaises(VCError):
            vc_easy.check_probe_output([[0] * n for _ in range(12)], expected_len=n)

    def test_too_few_blocks_rejected(self):
        n = 8192
        with self.assertRaises(VCError):
            vc_easy.check_probe_output([tone(n) for _ in range(4)], expected_len=n)
        with self.assertRaises(VCError):
            vc_easy.check_probe_output([], expected_len=n)

    def test_wrong_length_rejected(self):
        n = 8192
        blocks = [tone(n) for _ in range(4)] + [tone(n // 2) for _ in range(8)]
        with self.assertRaises(VCError):
            vc_easy.check_probe_output(blocks, expected_len=n)

    def test_length_within_10_percent_ok(self):
        n = 8192
        blocks = [tone(n) for _ in range(4)] + [tone(int(n * 0.95)) for _ in range(8)]
        self.assertGreater(vc_easy.check_probe_output(blocks, expected_len=n)["rms"], 0.003)

    def test_very_quiet_output_rejected(self):
        n = 8192
        blocks = [tone(n) for _ in range(4)] + [tone(n, amp=2) for _ in range(8)]
        with self.assertRaises(VCError):
            vc_easy.check_probe_output(blocks, expected_len=n)


class LockTest(unittest.TestCase):
    def test_second_holder_refused_and_release_allows_reacquire(self):
        p = os.path.join(tempfile.mkdtemp(), "easy.lock")
        l1 = vc_easy.acquire_lock(p)
        with self.assertRaises(VCError):
            vc_easy.acquire_lock(p)
        l1.release()
        self.assertTrue(os.path.exists(p), "lock file must not be unlinked on release")
        l2 = vc_easy.acquire_lock(p)
        l2.release()
        self.assertTrue(os.path.exists(p))


class LatencyGateTest(unittest.TestCase):
    BLOCK = 0.17  # seconds per block at CHUNK=64, 48 kHz

    def test_all_fast_passes(self):
        vc_easy.check_probe_latency([0.05] * 12, self.BLOCK)

    def test_exactly_90_percent_fast_passes(self):
        durations = [0.0] * 4 + [0.01] * 9 + [1.0]  # 4 warm-up calls, then 10 post-warm-up: 9 fast
        vc_easy.check_probe_latency(durations, self.BLOCK)

    def test_89_percent_fast_fails(self):
        durations = [0.0] * 4 + [0.01] * 89 + [1.0] * 11
        with self.assertRaises(VCError) as cm:
            vc_easy.check_probe_latency(durations, self.BLOCK)
        self.assertEqual(cm.exception.code, vc_easy.TOO_SLOW_CODE)
        self.assertIn("too slow", str(cm.exception))
        self.assertIn("ms per block", str(cm.exception))

    def test_warmup_is_excluded(self):
        # 4 very slow warm-up calls must not count; 8 fast post-warm-up calls pass.
        durations = [9.0] * 4 + [0.01] * 8
        vc_easy.check_probe_latency(durations, self.BLOCK)
        # the same slow calls after warm-up do fail
        with self.assertRaises(VCError):
            vc_easy.check_probe_latency([0.01] * 4 + [9.0] * 8, self.BLOCK)

    def test_reports_p90_and_block_duration(self):
        with self.assertRaises(VCError) as cm:
            vc_easy.check_probe_latency([0.0] * 4 + [0.5] * 10, self.BLOCK)
        message = str(cm.exception)
        self.assertIn("500 ms", message)
        self.assertIn("170 ms per block", message)

    def test_empty_or_too_few_after_warmup_rejected(self):
        with self.assertRaises(VCError):
            vc_easy.check_probe_latency([], self.BLOCK)
        with self.assertRaises(VCError):
            vc_easy.check_probe_latency([0.0] * 4, self.BLOCK)
        with self.assertRaises(VCError):
            vc_easy.check_probe_latency([0.0] * 4 + [0.01] * 5, self.BLOCK)

    def test_non_positive_block_duration_rejected(self):
        with self.assertRaises(VCError):
            vc_easy.check_probe_latency([0.01] * 12, 0)
        with self.assertRaises(VCError):
            vc_easy.check_probe_latency([0.01] * 12, -0.5)


class ChunkRetryAndReadyTest(unittest.TestCase):
    def test_chunk_doubles_up_to_cap_only(self):
        self.assertEqual(vc_easy.next_chunk_after_slow(64), 128)
        self.assertEqual(vc_easy.next_chunk_after_slow(128), 256)
        self.assertIsNone(vc_easy.next_chunk_after_slow(256))
        self.assertIsNone(vc_easy.next_chunk_after_slow(300))  # configured above the cap: no retry

    def test_ready_message_blackhole_mentions_mic_pick(self):
        msg = vc_easy.ready_message("BlackHole 2ch", "BlackHole 2ch")
        self.assertTrue(msg.startswith("Voice changer ready"))
        self.assertIn("Then pick it as the microphone", msg)
        self.assertIn("'BlackHole 2ch'", msg)

    def test_ready_message_other_output_uses_headphones_text(self):
        msg = vc_easy.ready_message("Built-in Output", "MacBook Pro Speakers")
        self.assertIn("'MacBook Pro Speakers'", msg)
        self.assertIn("Speak now", msg)
        self.assertNotIn("Then pick it as the microphone", msg)

    def test_lock_message_keeps_leading_text(self):
        p = os.path.join(tempfile.mkdtemp(), "easy.lock")
        held = vc_easy.acquire_lock(p)
        try:
            with self.assertRaises(VCError) as cm:
                vc_easy.acquire_lock(p)
            self.assertTrue(str(cm.exception).startswith("Voice changer is already running"))
        finally:
            held.release()


class LockInheritanceTest(unittest.TestCase):
    """The lock must stay held by owned children after the supervisor drops its own descriptor."""

    def test_lock_fd_passed_to_child_keeps_flock_held(self):
        p = os.path.join(tempfile.mkdtemp(), "easy.lock")
        held = vc_easy.acquire_lock(p)
        child = vc_easy.spawn_owned(["sleep", "30"], pass_fds=(held.fileno(),))
        try:
            held.release()  # the supervisor closes its copy; the child still holds the open file
            with self.assertRaises(VCError):
                vc_easy.acquire_lock(p)
        finally:
            vc_easy.stop_many([child], grace=5)
        again = vc_easy.acquire_lock(p)  # released once the child is gone
        again.release()

    def test_only_pass_fds_children_inherit_the_lock(self):
        p = os.path.join(tempfile.mkdtemp(), "easy.lock")
        held = vc_easy.acquire_lock(p)
        fd = held.fileno()
        try:
            # exit 7 if the descriptor is visible in the child, 0 if it was closed
            probe = 'test -e /dev/fd/%d && exit 7; exit 0' % fd
            plain = vc_easy.spawn_owned(["sh", "-c", probe])
            self.assertEqual(vc_easy.wait_owned(plain, timeout=10), 0)
            passed = vc_easy.spawn_owned(["sh", "-c", probe], pass_fds=(fd,))
            self.assertEqual(vc_easy.wait_owned(passed, timeout=10), 7)
        finally:
            held.release()


class PassthroughAndDecodeTest(unittest.TestCase):
    """Fix C (DESIGN R3-7): the probe must reject echoes, and /test replies are decoded strictly."""

    def _blocks(self, make, size):
        count = vc_easy.WARMUP_BLOCKS + 8
        return [make(index) for index in range(count)]

    def test_echo_is_rejected(self):
        size = 960
        inputs = self._blocks(lambda i: tone(size, amp=8000, f=220.0 + i), size)
        outputs = [list(block) for block in inputs]
        with self.assertRaises(VCError) as ctx:
            vc_easy.check_probe_output(outputs, expected_len=size, inputs=inputs)
        self.assertIn("passed through", str(ctx.exception))

    def test_scaled_echo_is_rejected(self):
        size = 960
        inputs = self._blocks(lambda i: tone(size, amp=8000, f=220.0 + i), size)
        outputs = [[v // 2 for v in block] for block in inputs]
        with self.assertRaises(VCError):
            vc_easy.check_probe_output(outputs, expected_len=size, inputs=inputs)

    def test_sign_flipped_echo_is_rejected(self):
        size = 960
        inputs = self._blocks(lambda i: tone(size, amp=8000, f=220.0 + i), size)
        outputs = [[-v for v in block] for block in inputs]
        with self.assertRaises(VCError):
            vc_easy.check_probe_output(outputs, expected_len=size, inputs=inputs)

    def test_unrelated_output_passes_the_passthrough_check(self):
        import random

        size = 960
        rng = random.Random(7)
        inputs = self._blocks(lambda i: tone(size, amp=8000, f=220.0 + i), size)
        outputs = self._blocks(lambda i: [int(rng.uniform(-6000, 6000)) for _ in range(size)], size)
        result = vc_easy.check_probe_output(outputs, expected_len=size, inputs=inputs)
        self.assertLess(result["corr"], vc_easy.PASSTHROUGH_MAX_CORR)

    def test_without_inputs_the_old_checks_still_apply(self):
        size = 960
        outputs = self._blocks(lambda i: tone(size, amp=8000, f=220.0), size)
        result = vc_easy.check_probe_output(outputs, expected_len=size)
        self.assertIsNone(result["corr"])

    def test_decode_round_trip(self):
        import base64
        import struct

        samples = [0, 1, -1, 32767, -32768]
        text = base64.b64encode(struct.pack("<5h", *samples)).decode("ascii")
        self.assertEqual(vc_easy.decode_converted({"changedVoiceBase64": text}), samples)

    def test_decode_rejects_malformed_base64(self):
        for bad in ("!!!not-base64!!!", "AAA", "AA==AA==", "AB CD"):
            with self.assertRaises(VCError, msg=bad):
                vc_easy.decode_converted({"changedVoiceBase64": bad})

    def test_decode_rejects_odd_length_and_wrong_types(self):
        import base64

        odd = base64.b64encode(b"\x01\x02\x03").decode("ascii")
        with self.assertRaises(VCError):
            vc_easy.decode_converted({"changedVoiceBase64": odd})
        with self.assertRaises(VCError):
            vc_easy.decode_converted({"changedVoiceBase64": 12})
        with self.assertRaises(VCError):
            vc_easy.decode_converted({})
        with self.assertRaises(VCError):
            vc_easy.decode_converted(None)


if __name__ == "__main__":
    unittest.main()
