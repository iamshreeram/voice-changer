"""Part B: the supervisor (easy/vc_easy.py run) with the FAKE server and a fake setup.sh, plus the
device / rate / config / fixture checks. Every supervisor run happens in a temp layout under
'/tmp/vc layout XXXX' (path with a space) that holds a COPY of vc_easy.py, a copied config.env,
a fake setup.sh, and the fake server. The real repo is only read.

Heavy runs (the real venv: probe_rate, make_fixture, device capture) are skipped with a reason if easy/.venv is missing.
Config corner cases (B14, in-process) need no venv.
"""
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testsupport import harness as h  # noqa: E402
import vc_easy  # noqa: E402  (stdlib only, no import-time side effects)

SKIP_REASON = "easy/.venv is missing: run easy/setup.sh first (these checks use the real venv)"
READY_WAIT = 150
EXIT_WAIT = 30
PROBE_CASES = [
    ("silent output", {"out": "silent"}, "Conversion check failed"),
    ("short output", {"out": "short"}, "Conversion check failed"),
    ("malformed JSON", {"out": "malformed"}, "converted audio"),
    ("HTTP 500", {"out": "http500"}, "HTTP 500"),
]


def tail(run, limit=900):
    return run.text()[-limit:]


def count(run, needle):
    return run.text().count(needle)


@unittest.skipUnless(h.venv_ready(), SKIP_REASON)
class SupervisorTests(unittest.TestCase):
    """B1..B13 (run-level). Each test owns its layout; cleanup kills every group it started."""

    def layout(self, **kwargs):
        return h.Layout(self, **kwargs)

    def assert_no_servers(self, lay):
        alive = [pid for pid in lay.server_pids() if h.pid_alive(pid)]
        self.assertEqual(alive, [], "orphan server processes left behind: %s" % alive)

    # B1 ---------------------------------------------------------------------------------------
    def test_B1_second_instance_refused_and_lock_released(self):
        lay = self.layout()
        first = lay.launch()
        self.assertTrue(first.wait_for_or_exit("Voice changer ready", READY_WAIT), "first run: " + tail(first))
        first_pids = lay.server_pids()
        second = lay.launch()
        self.assertEqual(second.wait(EXIT_WAIT), 1, "second instance must exit 1: " + tail(second))
        self.assertIn("already running", second.text())
        self.assertIsNone(first.proc.poll(), "first instance died when the second was refused")
        self.assertTrue(all(h.pid_alive(p) for p in first_pids), "first instance's server disappeared")

        first.signal(signal.SIGINT)
        self.assertEqual(first.wait(EXIT_WAIT), 0, "first instance did not stop cleanly: " + tail(first))
        self.assertFalse(any(h.pid_alive(p) for p in first_pids), "server survived the first instance's stop")
        self.assertTrue(h.lock_is_free(lay.lock_path), "lock held after the first instance stopped")

        third = lay.launch()
        self.assertTrue(third.wait_for_or_exit("Voice changer ready", READY_WAIT), "third start: " + tail(third))
        # server_pids() lists each server twice (mark file + ready file): de-duplicate.
        orphans = sorted(set(p for p in lay.server_pids() if h.pid_alive(p) and p not in first_pids))
        self.assertEqual(len(orphans), 1, "expected exactly one live server before the SIGKILL: %s" % orphans)
        lay.set_control(hold_orphan=True)  # the orphan stays up for the refusal checks (no poll race)
        third.proc.kill()  # SIGKILL: no cleanup code runs in the supervisor
        third.proc.wait(timeout=10)

        # Owner fix: the lock fd is inherited by the server, so the orphan keeps the lock while it lives.
        with self.subTest("SIGKILL: the orphaned server is still alive and still holds the lock"):
            self.assertTrue(h.pid_alive(orphans[0]), "orphan exited at once; the watchdog must need a poll, not 0 s")
            self.assertFalse(h.lock_is_free(lay.lock_path), "lock is free while the orphaned server runs")

        starts = lay.fake_start_count()
        fourth = lay.launch()
        with self.subTest("restart while the orphan lives is refused and starts no second server"):
            self.assertEqual(fourth.wait(EXIT_WAIT), 1, "restart must exit 1: " + tail(fourth))
            self.assertIn("already running", fourth.text())
            self.assertIn("still shutting down", fourth.text())
            self.assertEqual(lay.fake_start_count(), starts, "a second server was started while the first lived")

        lay.set_control(hold_orphan=False)  # release: the watchdog may now exit it
        # The fake exits by itself through the parent watchdog (FAKE_PARENT_POLL_S), mirroring the real server.
        with self.subTest("the orphan exits by itself and frees the port and the lock"):
            self.assertTrue(h.wait_until(lambda: not h.pid_alive(orphans[0]), 15, 0.2),
                            "orphaned server still alive 15 s after its supervisor died")
            self.assertTrue(h.wait_until(lambda: h.lock_is_free(lay.lock_path), 5, 0.2), "lock still held")
            self.assertTrue(h.wait_until(lambda: not h.port_listening(lay.port), 5, 0.2), "port still open")
            self.assertTrue(lay.events("parent_gone"), "fake did not record the parent-death exit")

        fifth = lay.launch()
        with self.subTest("a start after the orphan exited works"):
            self.assertTrue(fifth.wait_for_or_exit("Voice changer ready", READY_WAIT), "fifth start: " + tail(fifth))
        fifth.signal(signal.SIGINT)
        self.assertEqual(fifth.wait(EXIT_WAIT), 0, "fifth instance did not stop cleanly: " + tail(fifth))

    # B2 ---------------------------------------------------------------------------------------
    def test_B2_setup_failure_exits_friendly_no_server_lock_free(self):
        lay = self.layout()
        lay.write_setup(h.SETUP_FAIL)
        run = lay.launch()
        self.assertEqual(run.wait(60), 1, "setup failure must exit 1: " + tail(run))
        self.assertIn("Setup did not finish", run.text())
        self.assertNotIn("Traceback", run.text())
        self.assertFalse(os.path.exists(lay.fake_mark), "server started although setup failed")
        self.assertEqual(lay.fake_requests(), [])
        self.assertTrue(h.lock_is_free(lay.lock_path))
        again = lay.launch()
        again.wait(60)
        self.assertNotIn("already running", again.text(), "lock was not released after the setup failure")

    # B3 ---------------------------------------------------------------------------------------
    def test_B3_signal_during_setup_kills_whole_group(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=sig.name):
                lay = self.layout()
                lay.write_setup(h.SETUP_SLEEP)
                run = lay.launch()
                self.assertTrue(
                    h.wait_until(lambda: os.path.exists(lay.sleep_pid_file), 60, 0.1), "setup never started"
                )
                setup_pid = h.read_pid_files(lay.setup_pid_file)[0]
                sleep_pid = h.read_pid_files(lay.sleep_pid_file)[0]
                run.signal(sig)
                code = run.wait(8)
                self.assertIsNotNone(code, "supervisor still running 8 s after %s" % sig.name)
                self.assertEqual(code, 0, "%s during setup: exit %s; %s" % (sig.name, code, tail(run, 300)))
                time.sleep(1.0)
                self.assertFalse(h.group_alive(setup_pid), "setup process group survived %s" % sig.name)
                self.assertFalse(h.pid_alive(sleep_pid), "sleep child orphaned after %s" % sig.name)
                self.assertTrue(h.lock_is_free(lay.lock_path), "lock held after %s" % sig.name)
                self.assertFalse(os.path.exists(lay.fake_mark), "server started during setup")

    # B4 ---------------------------------------------------------------------------------------
    def test_B4_server_dies_early_prints_last_15_lines(self):
        lay = self.layout()
        lay.fake(ready="die_early")
        run = lay.launch()
        self.assertEqual(run.wait(READY_WAIT), 1, "early server death must exit 1: " + tail(run))
        text = run.text()
        self.assertIn("stopped while starting (exit 3)", text)
        self.assertIn("fake line 20", text)
        self.assertIn("fake line 6", text)
        self.assertNotIn("fake line 5\n", text, "more than the last 15 log lines were printed")
        self.assert_no_servers(lay)

    def test_B4b_server_never_writes_ready_is_bounded(self):
        """Uses vc_easy.READY_TIMEOUT_S=4 (the production value is 120 s; not waited here)."""
        lay = self.layout()
        lay.fake(ready="never")
        run = lay.launch(code=lay.wrapper_code(READY_TIMEOUT_S=4.0))
        self.assertEqual(run.wait(90), 1, "no ready file must end in a bounded failure: " + tail(run))
        self.assertIn("did not start within 4 seconds", run.text())
        self.assertEqual(lay.fake_requests(), [], "HTTP was sent before the server was ready")
        self.assert_no_servers(lay)
        self.assertTrue(h.lock_is_free(lay.lock_path))

    # B5 ---------------------------------------------------------------------------------------
    def test_B5_untrusted_ready_file_is_ignored(self):
        for mode in ("wrong_token", "wrong_pid"):
            with self.subTest(ready=mode):
                lay = self.layout()
                lay.fake(ready=mode)
                run = lay.launch(code=lay.wrapper_code(READY_TIMEOUT_S=4.0))
                self.assertEqual(run.wait(90), 1, "%s ready file was trusted: %s" % (mode, tail(run)))
                self.assertNotIn("Voice changer ready", run.text())
                self.assertIn("did not start within 4 seconds", run.text())
                self.assertEqual(lay.fake_requests(), [], "HTTP was sent to an untrusted server")
                self.assert_no_servers(lay)

    # B6 ---------------------------------------------------------------------------------------
    def test_B6_port_busy_before_start_is_friendly(self):
        port = h.free_port()
        dummy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dummy.bind(("127.0.0.1", port))
        dummy.listen(1)
        self.addCleanup(dummy.close)
        lay = self.layout(port=port)
        run = lay.launch()
        self.assertEqual(run.wait(60), 1, "busy port must exit 1: " + tail(run))
        self.assertIn("is already in use", run.text())
        self.assertNotIn("Traceback", run.text())
        self.assertFalse(os.path.exists(lay.fake_mark), "server started on a busy port")

    # B7 ---------------------------------------------------------------------------------------
    def test_B7_settings_readback_mismatch_stops_before_capture(self):
        # Each model-rate read-back key in turn (apply_settings checks all three). A wrong /info value for any
        # one of them must stop the run at the read-back: no /test probe, no serverAudioStated=1.
        for key in ("serverAudioSampleRate", "inputSampleRate", "outputSampleRate"):
            with self.subTest(key=key):
                lay = self.layout()
                lay.fake(readback=json.dumps({key: 44100}))
                run = lay.launch()
                self.assertEqual(run.wait(READY_WAIT), 1, "%s mismatch must exit 1: %s" % (key, tail(run)))
                self.assertIn("The server did not accept the settings", run.text())
                self.assertIn("%s is 44100" % key, run.text())
                sent = lay.posted(key)
                self.assertTrue(sent and sent[0] != "44100", "precondition: %s was not sent with another rate: %r" % (key, sent))
                tests_sent = [r for r in lay.fake_requests() if r.get("path") == "/test"]
                self.assertEqual(tests_sent, [], "%s mismatch still sent a /test probe" % key)
                self.assertEqual(lay.posted("serverAudioStated"), [], "capture was started despite the %s mismatch" % key)
                self.assert_no_servers(lay)

    # B8 ---------------------------------------------------------------------------------------
    def test_B8_slot0_not_default_voice_fails(self):
        lay = self.layout()
        lay.fake(sample_id="Some-other-voice_o")
        run = lay.launch()
        self.assertEqual(run.wait(READY_WAIT), 1, "wrong slot-0 sample must exit 1: " + tail(run))
        self.assertIn("Voice slot 0 is not the default sample voice", run.text())
        self.assertEqual(lay.posted("serverAudioStated"), [])
        self.assert_no_servers(lay)

    # B9 ---------------------------------------------------------------------------------------
    # Correctness failures (silent, short, malformed, HTTP 500) are raised at once, never retried.
    def test_B9_probe_failures_never_start_capture(self):
        for label, switches, expected in PROBE_CASES:
            with self.subTest(probe=label):
                lay = self.layout()
                lay.fake(**switches)
                run = lay.launch()
                self.assertEqual(run.wait(READY_WAIT), 1, "%s: must exit 1: %s" % (label, tail(run)))
                self.assertIn(expected, run.text(), "%s: message missing %r: %s" % (label, expected, tail(run, 400)))
                self.assertNotIn("Traceback", run.text())
                self.assertNotIn("Voice changer ready", run.text())
                self.assertEqual(lay.posted("serverAudioStated"), [], "%s: serverAudioStated=1 was posted" % label)
                self.assert_no_servers(lay)

    def test_B9_pass_through_and_bad_base64_fail_once_without_capture(self):
        # The probe must reject an echo, a scaled echo, a sign flip and a non-base64 reply. Each case: exit 1,
        # no ready line, capture never started, and exactly one settings round (no CHUNK retry).
        cases = [
            ("echo", {"out": "echo"}, ("Conversion check failed", "passed through")),
            ("scaled echo", {"out": "scaled_echo"}, ("Conversion check failed", "passed through")),
            ("inverted echo", {"out": "inverted_echo"}, ("Conversion check failed", "passed through")),
            ("bad base64", {"out": "bad_base64"}, ("not valid base64",)),
        ]
        for label, switches, expected in cases:
            with self.subTest(probe=label):
                lay = self.layout()
                lay.fake(**switches)
                run = lay.launch()
                self.assertEqual(run.wait(READY_WAIT), 1, "%s: must exit 1: %s" % (label, tail(run)))
                for needle in expected:
                    self.assertIn(needle, run.text(), "%s: message missing %r: %s" % (label, needle, tail(run, 400)))
                self.assertNotIn("Traceback", run.text())
                self.assertNotIn("Voice changer ready", run.text())
                self.assertEqual(lay.posted("serverAudioStated"), [], "%s: serverAudioStated=1 was posted" % label)
                self.assertEqual(lay.posted("serverReadChunkSize"), ["64"], "%s: settings were retried" % label)
                self.assert_no_servers(lay)

    # B9 latency gate (DESIGN R3-6/R3-7 + owner's retry): the real-time check and the CHUNK doubling ---------
    def test_B9_latency_too_slow_at_every_size_fails_at_cap(self):
        lay = self.layout()
        lay.fake(out="slow", slow_s="1.0")  # > one block at 64/128/256 (0.17/0.34/0.68 s at 48 kHz)
        run = lay.launch()
        self.assertEqual(run.wait(READY_WAIT), 1, "too slow at every size must exit 1: " + tail(run))
        text = run.text()
        self.assertIn("Conversion is too slow on this Mac for real time", text)
        self.assertIn("using CHUNK=128", text)
        self.assertIn("using CHUNK=256", text)
        self.assertNotIn("using CHUNK=512", text, "retried above the cap")
        self.assertEqual(lay.posted("serverReadChunkSize"), ["64", "128", "256"], "settings rounds: wrong order")
        self.assertNotIn("Voice changer ready", text)
        self.assertEqual(lay.posted("serverAudioStated"), [], "capture started on a too-slow Mac")
        self.assert_no_servers(lay)

    def test_B9_slow_only_at_64_retries_once_and_captures_at_128(self):
        lay = self.layout()
        lay.fake(out="slow", slow_s="0.5", slow_chunks="64")  # slow at 64 (0.17 s block), fast at 128
        run = lay.launch()
        self.assertTrue(run.wait_for_or_exit("Voice changer ready", READY_WAIT), "retry did not succeed: " + tail(run))
        text = run.text()
        self.assertEqual(count(run, "This Mac needs a larger audio buffer"), 1, "retry message not printed once")
        self.assertIn("using CHUNK=128 (a little more delay)", text)
        self.assertEqual(lay.posted("serverReadChunkSize"), ["64", "128"])
        order = lay.settings_order()
        last_128 = max(i for i, pair in enumerate(order) if pair == ("serverReadChunkSize", "128"))
        self.assertLess(last_128, order.index(("serverAudioStated", "1")), "CHUNK 128 was not set before capture")
        status, info = h.get_info(lay.port)
        self.assertEqual(status, 200)
        self.assertEqual(info["serverReadChunkSize"], 128, "read-back does not match the retried CHUNK")
        run.signal(signal.SIGINT)
        self.assertEqual(run.wait(EXIT_WAIT), 0, "SIGINT after the retried capture: " + tail(run))

    def test_B9_configured_chunk_above_cap_is_never_retried(self):
        lay = self.layout(chunk=512)
        lay.fake(out="slow", slow_s="1.6")  # block at 512 = 1.37 s at 48 kHz
        run = lay.launch()
        self.assertEqual(run.wait(READY_WAIT), 1, "configured CHUNK 512 too slow must exit 1: " + tail(run))
        self.assertIn("Conversion is too slow on this Mac for real time", run.text())
        self.assertNotIn("using CHUNK", run.text(), "a configured CHUNK above 256 was retried")
        self.assertEqual(lay.posted("serverReadChunkSize"), ["512"])
        self.assertEqual(lay.posted("serverAudioStated"), [])
        self.assert_no_servers(lay)

    def test_B9_silent_output_is_correctness_failure_with_no_retry(self):
        lay = self.layout()
        lay.fake(out="silent")
        run = lay.launch()
        self.assertEqual(run.wait(READY_WAIT), 1, "silent output must exit 1: " + tail(run))
        self.assertIn("Conversion check failed", run.text())
        self.assertNotIn("larger audio buffer", run.text(), "a correctness failure triggered a retry")
        self.assertEqual(lay.posted("serverReadChunkSize"), ["64"], "more than one settings round")
        self.assertEqual(lay.posted("serverAudioStated"), [])

    # B10 --------------------------------------------------------------------------------------
    def test_B10_streams_never_open_is_bounded_with_details(self):
        lay = self.layout()
        lay.fake(streams="never", last_error="PortAudioError: device busy (test)")
        run = lay.launch()
        self.assertEqual(run.wait(READY_WAIT), 1, "streams never open must exit 1: " + tail(run))
        text = run.text()
        self.assertIn("Audio did not start", text)
        self.assertIn("device busy (test)", text)
        self.assertIn("MacBook Pro Microphone", text)
        self.assertIn("MacBook Pro Speakers", text)
        self.assertIn("48000 Hz", text)
        self.assertEqual(lay.posted("serverAudioStated"), ["1", "0"], "capture stop was not posted on failure")
        self.assertNotIn("Voice changer ready", text, "ready printed although streams never opened")
        self.assert_no_servers(lay)

    # B11 --------------------------------------------------------------------------------------
    def test_B11a_mic_silent_warning_never_claims_verified_or_denial(self):
        lay = self.layout()
        lay.fake(mic="silent")
        run = lay.launch()
        self.assertTrue(run.wait_for_or_exit("Say something", READY_WAIT), "no state message: " + tail(run))
        text = run.text()
        self.assertIn("no microphone signal yet", text)
        self.assertNotIn("VERIFIED", text)
        self.assertNotIn("denied", text.lower())
        run.signal(signal.SIGINT)
        self.assertEqual(run.wait(EXIT_WAIT), 0)

    def test_B11bc_verified_once_no_spam_output_silent_warning_then_sigint(self):
        lay = self.layout()
        run = lay.launch()
        self.assertTrue(run.wait_for_or_exit("VERIFIED", READY_WAIT), "never verified: " + tail(run))
        with self.subTest("VERIFIED tells the user which device to pick (wording check, see NOTES)"):
            self.assertIn("VERIFIED: converted voice is reaching 'MacBook Pro Speakers'", run.text())
        time.sleep(20)  # several monitor cycles with an unchanged state
        self.assertEqual(count(run, "VERIFIED"), 1, "VERIFIED repeated while nothing changed")
        self.assertNotIn("WARNING", run.text())
        self.assertNotIn("No microphone signal", run.text())

        lay.set_control(out="silent")
        self.assertTrue(h.wait_until(lambda: "converted output is silent" in run.text(), 90, 0.5),
                        "output-silent state never reported: " + tail(run))
        time.sleep(12)
        self.assertEqual(count(run, "converted output is silent"), 1, "output-silent warning repeated")
        self.assertEqual(count(run, "VERIFIED"), 1)

        # B12: SIGINT during steady capture
        pids = lay.server_pids()
        run.signal(signal.SIGINT)
        self.assertEqual(run.wait(EXIT_WAIT), 0, "SIGINT during capture: " + tail(run))
        self.assertIn("Voice changer stopped.", run.text())
        self.assertEqual(lay.posted("serverAudioStated")[-1:], ["0"], "serverAudioStated=0 not posted on stop")
        self.assertFalse(any(h.pid_alive(p) for p in pids), "server survived SIGINT")
        self.assertTrue(h.lock_is_free(lay.lock_path), "lock held after SIGINT")

    def test_B11d_ready_line_printed_only_after_streams_open(self):
        lay = self.layout()
        lay.fake(streams_delay_s="3.0")  # streamsOpen turns true only 3 s after serverAudioStated=1
        run = lay.launch()
        seen = None
        deadline = time.time() + READY_WAIT
        while time.time() < deadline:
            if "Voice changer ready" in run.text():
                seen = lay.events("streams_open")  # snapshot the moment the line is first observed
                break
            if run.proc.poll() is not None:
                break
            time.sleep(0.05)
        self.assertIsNotNone(seen, "ready line never printed: " + tail(run))
        self.assertEqual(len(seen), 1, "the ready line was printed before the server reported streamsOpen=true")
        started = [r for r in lay.fake_requests() if r.get("form") and r["form"].get("key") == "serverAudioStated"
                   and r["form"].get("val") == "1"]
        self.assertGreaterEqual(seen[0]["t"] - started[-1]["t"], 2.8, "streams opened earlier than the switch allows")
        self.assertIn("Voice changer ready (audio streams are open). Speak now", run.text())
        self.assertIn("reaching 'MacBook Pro Speakers'", run.text(), "ready line does not name the output device")
        self.assertNotIn("is playing", run.text(), "ready line claims converted voice is playing")
        run.signal(signal.SIGINT)
        self.assertEqual(run.wait(EXIT_WAIT), 0, "SIGINT: " + tail(run))

    def test_B11e_frozen_counters_never_claim_playing(self):
        # Streams report open, but inFrames/outFrames never move. The ready line and every later state
        # must avoid 'is playing' and VERIFIED; the state line must say that no audio is moving.
        lay = self.layout()
        lay.fake(frozen="1")
        run = lay.launch()
        self.assertTrue(run.wait_for_or_exit("Voice changer ready", READY_WAIT), "no ready line: " + tail(run))
        self.assertIn("Voice changer ready (audio streams are open)", run.text())
        self.assertTrue(h.wait_until(lambda: "no audio is moving" in run.text(), 90, 0.5),
                        "frozen counters never reported: " + tail(run))
        text = run.text()
        self.assertNotIn("is playing", text, "frozen counters: a line claims converted voice is playing")
        self.assertNotIn("VERIFIED", text, "frozen counters: VERIFIED printed")
        run.signal(signal.SIGINT)
        self.assertEqual(run.wait(EXIT_WAIT), 0, "SIGINT: " + tail(run))

    # B13 --------------------------------------------------------------------------------------
    def test_B13_blackhole_missing_no_brew_when_not_a_tty(self):
        lay = self.layout(out="BlackHole 2ch")
        run = lay.launch()
        self.assertEqual(run.wait(READY_WAIT), 1, "missing BlackHole must exit 1: " + tail(run))
        text = run.text()
        self.assertIn("BlackHole 2ch is not installed", text)
        self.assertNotIn("Install BlackHole now", text)
        self.assertFalse(os.path.exists(lay.brew_marker), "brew was run without a TTY")
        self.assert_no_servers(lay)


@unittest.skipUnless(h.venv_ready(), SKIP_REASON)
class DeviceAndRateTests(unittest.TestCase):
    """B13 selection against the REAL local devices, plus probe_rate and pick_rate on this Mac."""

    @classmethod
    def setUpClass(cls):
        cls.info = h.capture_devices()
        cls.mic = h.find_device(cls.info, "serverAudioInputDevices", h.MIC_NAME)
        cls.spk = h.find_device(cls.info, "serverAudioOutputDevices", h.SPEAKER_NAME)

    def test_B13_real_names_chosen(self):
        picked = vc_easy.pick_devices(self.info, h.MIC_NAME, h.SPEAKER_NAME)
        self.assertEqual((picked["in_index"], picked["in_name"]), (self.mic["index"], h.MIC_NAME))
        self.assertEqual((picked["out_index"], picked["out_name"]), (self.spk["index"], h.SPEAKER_NAME))

    def test_B13_mic_empty_uses_default_mic_logic(self):
        picked = vc_easy.pick_devices(self.info, "", h.SPEAKER_NAME)
        self.assertEqual(picked["in_name"], h.MIC_NAME)

    def test_B13_out_name_not_found_is_blackhole_message_with_code(self):
        with self.assertRaises(vc_easy.VCError) as ctx:
            vc_easy.pick_devices(self.info, "", "BlackHole 2ch")
        self.assertEqual(ctx.exception.code, vc_easy.BLACKHOLE_MISSING_CODE)
        self.assertIn("brew install --cask blackhole-2ch", str(ctx.exception))

    def test_B13_ambiguous_names_are_clear_errors(self):
        info = {
            "serverAudioInputDevices": [
                {"index": 0, "name": "MacBook Pro Microphone"},
                {"index": 5, "name": "USB Microphone"},
            ],
            "serverAudioOutputDevices": [
                {"index": 1, "name": "Speakers A"},
                {"index": 2, "name": "Speakers B"},
            ],
        }
        with self.assertRaises(vc_easy.VCError) as ctx:
            vc_easy.pick_devices(info, "Microphone", "Speakers A")
        self.assertIn("matches more than one device", str(ctx.exception))
        with self.assertRaises(vc_easy.VCError) as ctx:
            vc_easy.pick_devices(info, "", "Speakers")
        self.assertIn("matches more than one device", str(ctx.exception))

    def test_B13_excluded_virtual_inputs_never_chosen(self):
        for hint in ("Zoom", "Teams", "BlackHole"):
            with self.subTest(mic=hint):
                with self.assertRaises(vc_easy.VCError) as ctx:
                    vc_easy.pick_devices(self.info, hint, h.SPEAKER_NAME)
                self.assertIn("No microphone matches", str(ctx.exception))

    def test_B13_probe_rate_real_venv(self):
        # Test-spec correction (not a weakened product assertion): on this Mac CoreAudio accepts ANY sample rate
        # (a real output stream at 7000 Hz opens), so "an unsupported rate must fail" cannot be observed here.
        # The 44.1 kHz fallback of pick_rate is covered by the pure unit tests with a fake probe (test_vc_easy.py).
        probe = vc_easy.PROBE_SCRIPT
        mic, spk = str(self.mic["index"]), str(self.spk["index"])
        cases = [
            ("default rate", mic, spk, str(int(self.spk["default_samplerate"])), True),
            ("invalid device index 999", "999", spk, "48000", False),
            ("rate 0", mic, spk, "0", False),
            ("negative rate", mic, spk, "-48000", False),
        ]
        for label, in_index, out_index, rate, want_zero in cases:
            with self.subTest(case=label):
                res = subprocess.run(
                    [h.VENV_PY, probe, in_index, out_index, rate],
                    cwd=h.EASY_DIR, capture_output=True, text=True, timeout=60,
                )
                print("\nB13 probe_rate %s (%s Hz) -> exit %s %s" % (label, rate, res.returncode, res.stderr.strip()[-160:]))
                if want_zero:
                    self.assertEqual(res.returncode, 0, res.stderr[-300:])
                else:
                    self.assertNotEqual(res.returncode, 0, "%s: accepted (exit 0)" % label)
                    self.assertNotIn("Traceback", res.stderr, "%s: traceback instead of a message" % label)

    def test_B13_pick_rate_real_probe_on_this_mac(self):
        picked_log = os.path.join(tempfile.mkdtemp(prefix="vc probe ", dir="/tmp"), "probe.log")
        self.addCleanup(shutil.rmtree, os.path.dirname(picked_log), True)
        with mock.patch.object(vc_easy, "SERVER_LOG", picked_log):
            rate = vc_easy.pick_rate(self.mic, self.spk, vc_easy.probe_rate_ok)
        print("\nB13 pick_rate(mic=%r, speakers=%r) on this Mac -> %d Hz" % (h.MIC_NAME, h.SPEAKER_NAME, rate))
        self.assertEqual(rate, 48000)
        self.assertEqual(vc_easy.pick_rate(self.mic, self.spk, lambda i, o, r: r == 44100), 44100)
        with self.assertRaises(vc_easy.VCError) as ctx:
            vc_easy.pick_rate(self.mic, self.spk, lambda i, o, r: False)
        self.assertIn(h.MIC_NAME, str(ctx.exception))
        self.assertIn(h.SPEAKER_NAME, str(ctx.exception))

    def test_B15_make_fixture_real_venv_at_three_rates(self):
        work = tempfile.mkdtemp(prefix="vc fixture ", dir="/tmp")
        self.addCleanup(shutil.rmtree, work, True)
        for rate in (16000, 44100, 48000):
            with self.subTest(rate=rate):
                paths = [os.path.join(work, "fixture_%d_%s.pcm" % (rate, tag)) for tag in ("a", "b")]
                for path in paths:
                    res = subprocess.run(
                        [h.VENV_PY, vc_easy.FIXTURE_SCRIPT, str(rate), path, "64"],
                        cwd=h.EASY_DIR, capture_output=True, text=True, timeout=120,
                    )
                    self.assertEqual(res.returncode, 0, "make_fixture %d Hz failed: %s" % (rate, res.stderr[-300:]))
                raw = h.read_bytes(paths[0])
                self.assertEqual(len(raw) % 2, 0, "not int16 (odd byte count)")
                n = len(raw) // 2
                block = vc_easy.block_samples(64, rate)
                self.assertGreaterEqual(n, 12 * block, "fixture shorter than 12 blocks (%d < %d)" % (n, 12 * block))
                samples = struct.unpack("<%dh" % n, raw)
                rms = math.sqrt(sum(s * s for s in samples) / float(n)) / 32768.0
                self.assertGreater(rms, 0.01, "fixture is silent or nearly silent")
                full_scale = sum(1 for s in samples if abs(s) >= 32767)
                self.assertLess(full_scale / float(n), 0.001, "fixture is clipped")
                self.assertEqual(hashlib.sha256(raw).hexdigest(),
                                 hashlib.sha256(h.read_bytes(paths[1])).hexdigest(), "not deterministic")
                print("\nB15 %d Hz: %d samples (>= %d), rms=%.4f, full-scale=%d" % (rate, n, 12 * block, rms, full_scale))


class ConfigCornerTests(unittest.TestCase):
    """B14 in-process: load_config and its messages. No venv needed."""

    def cfg(self, text):
        folder = tempfile.mkdtemp(prefix="vc config ", dir="/tmp")
        self.addCleanup(shutil.rmtree, folder, True)
        path = os.path.join(folder, "config.env")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return vc_easy.load_config(path)

    def test_missing_file_gives_defaults(self):
        folder = tempfile.mkdtemp(prefix="vc config ", dir="/tmp")
        self.addCleanup(shutil.rmtree, folder, True)
        cfg = vc_easy.load_config(os.path.join(folder, "absent.env"))
        self.assertEqual(cfg["PORT"], vc_easy.DEFAULTS["PORT"])
        self.assertEqual(cfg["OUT_NAME"], "BlackHole 2ch")

    def test_bad_values_give_clean_voicechanger_errors(self):
        bad = [
            ("PORT=abc", "PORT must be a whole number"),
            ("PORT=", "PORT must be a whole number"),
            ("PORT=0", "PORT must be between 1024 and 65535"),
            ("PORT=70000", "PORT must be between 1024 and 65535"),
            ("PORT=80", "PORT must be between 1024 and 65535"),
            ("CHUNK=0", "CHUNK must be between 16 and 512"),
            ("CHUNK=-5", "CHUNK must be between 16 and 512"),
            ("CHUNK=100000", "CHUNK must be between 16 and 512"),
            ("PITCH=99", "PITCH must be between -24 and 24"),
            ("PITCH=1.5", "PITCH must be a whole number"),
            ("PITCH=x", "PITCH must be a whole number"),
        ]
        for line, message in bad:
            with self.subTest(line=line):
                with self.assertRaises(vc_easy.VCError) as ctx:
                    self.cfg(line + "\n")
                self.assertIn(message, str(ctx.exception))

    def test_whitespace_quotes_comments_duplicates_are_handled(self):
        cfg = self.cfg(
            "# PORT=9999 is a comment\n"
            "   PORT   =   8123   \n"
            "CHUNK=64  # trailing comment\n"
            "PITCH = -3\n"
            "MIC_NAME=\"MacBook Pro Microphone\"\n"
            "OUT_NAME='MacBook Pro Speakers'  # the speakers\n"
            "UNKNOWN_KEY=whatever\n"
        )
        self.assertEqual(cfg["PORT"], 8123)
        self.assertEqual(cfg["CHUNK"], 64)
        self.assertEqual(cfg["PITCH"], -3)
        self.assertEqual(cfg["MIC_NAME"], "MacBook Pro Microphone")
        self.assertEqual(cfg["OUT_NAME"], "MacBook Pro Speakers")
        dup = self.cfg("PORT=8123\nPORT=8124\r\n")
        self.assertEqual(dup["PORT"], 8124, "duplicate key: the last value is used")


@unittest.skipUnless(h.venv_ready(), SKIP_REASON)
class ConfigRunTests(unittest.TestCase):
    """B14 through the real supervisor: a bad config is a clean message, never a traceback."""

    def test_bad_config_run_is_clean(self):
        lay = h.Layout(self, config_text="PORT=abc\n")
        run = lay.launch()
        self.assertEqual(run.wait(60), 1, "bad config must exit 1: " + tail(run))
        self.assertIn("PORT must be a whole number", run.text())
        self.assertNotIn("Traceback", run.text())
        self.assertFalse(os.path.exists(lay.fake_mark), "server started with a bad config")


if __name__ == "__main__":
    unittest.main()
