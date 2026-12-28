"""Part A: the REAL headless server (server/MMVCServerSIO.py --headless 1), no model loaded.

Run through the suite (easy/logs/integration.log). Needs easy/.venv; skipped with a reason otherwise.
A6 touches the local microphone and speakers and runs only with VC_REAL_AUDIO_TESTS=1 (silence only).
Every server runs on a free ephemeral port, in a temp copy of easy/data, in its own session;
addCleanup kills the group. Shutdown budget: 5 s watchdog (DESIGN R3-1/R4-1) + 0.5 s OS reaping slack.
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testsupport import harness as h  # noqa: E402

SKIP_REASON = "easy/.venv is missing: run easy/setup.sh first (the real server needs the venv's torch/uvicorn)"
SHUTDOWN_BUDGET_S = 5.5
START_BUDGET_S = 120
REQUIRED_STATS = {"streamsOpen", "inFrames", "outFrames", "inRms", "outRms", "underruns", "lateBlocks", "lastError"}


@unittest.skipUnless(h.venv_ready(), SKIP_REASON)
class RealServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vc server test ", dir="/tmp")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.log = os.path.join(self.tmp, "server.log")
        self.cwd = h.make_data_copy(os.path.join(self.tmp, "data"))

    def start(self, cwd=None, port=None):
        server = h.RealServer(self, cwd or self.cwd, port or h.free_port(), self.log)
        server.start()
        return server

    def wait_ready(self, server):
        """Wait for the ready file. The file must only ever appear once /info answers 200."""
        deadline = time.time() + START_BUDGET_S
        while time.time() < deadline:
            if server.proc.poll() is not None:
                return None
            data = server.ready_data()
            if data is not None:
                status, _ = h.get_info(server.port)
                self.assertEqual(status, 200, "ready file exists but /info did not answer 200")
                return data
            time.sleep(0.1)
        self.fail("server did not write the ready file within %d s; log tail: %s" % (START_BUDGET_S, self.tail()))

    def tail(self, lines=12):
        try:
            with open(self.log, "r", encoding="utf-8", errors="replace") as handle:
                return " | ".join(handle.read().splitlines()[-lines:])
        except OSError:
            return "(no log)"

    def stop_and_measure(self, server, sig):
        """Send sig to the server process, return (exit_code, seconds). Fails if it does not exit in budget."""
        started = time.time()
        server.proc.send_signal(sig)
        code = None
        try:
            code = server.proc.wait(timeout=SHUTDOWN_BUDGET_S)
        except Exception:
            self.fail("server still running %.1f s after %s; log tail: %s" % (SHUTDOWN_BUDGET_S, sig.name, self.tail()))
        return code, time.time() - started

    # A1 -----------------------------------------------------------------------------------------
    def test_A1_ready_file_info_stats_and_real_devices(self):
        server = self.start()
        data = self.wait_ready(server)
        self.assertIsNotNone(data, "server exited before ready; log tail: %s" % self.tail())
        self.assertEqual(data.get("token"), server.token, "ready token does not match the launch token")
        self.assertEqual(data.get("pid"), server.proc.pid, "ready pid is not the child pid")
        self.assertEqual(data.get("port"), server.port)

        status, info = h.get_info(server.port)
        self.assertEqual(status, 200)
        self.assertIsInstance(info, dict)
        stats = info.get("serverAudioStats")
        self.assertIsInstance(stats, dict, "/info has no serverAudioStats dict")
        self.assertTrue(REQUIRED_STATS <= set(stats), "serverAudioStats keys missing: %s" % (REQUIRED_STATS - set(stats)))

        real = h.capture_devices()
        mic = h.find_device(info, "serverAudioInputDevices", h.MIC_NAME)
        spk = h.find_device(info, "serverAudioOutputDevices", h.SPEAKER_NAME)
        mic_real = h.find_device(real, "serverAudioInputDevices", h.MIC_NAME)
        spk_real = h.find_device(real, "serverAudioOutputDevices", h.SPEAKER_NAME)
        self.assertEqual((mic["index"], mic["name"]), (mic_real["index"], mic_real["name"]))
        self.assertEqual((spk["index"], spk["name"]), (spk_real["index"], spk_real["name"]))
        print(
            "\nA1 REAL DEVICES  input: index=%s name=%r hostAPI=%r maxIn=%s default_rate=%s | "
            "output: index=%s name=%r hostAPI=%r maxOut=%s default_rate=%s | stats keys ok"
            % (mic["index"], mic["name"], mic["hostAPI"], mic["maxInputChannels"], mic["default_samplerate"],
               spk["index"], spk["name"], spk["hostAPI"], spk["maxOutputChannels"], spk["default_samplerate"])
        )
        code, _ = self.stop_and_measure(server, signal.SIGTERM)
        self.assertEqual(code, 0)

    # A2 -----------------------------------------------------------------------------------------
    def test_A2_listens_only_on_loopback(self):
        server = self.start()
        self.wait_ready(server)
        listeners = h.lsof_listeners(server.port)
        self.assertTrue(listeners, "lsof shows no LISTEN socket on port %d" % server.port)
        for line in listeners:
            self.assertIn("127.0.0.1:%d" % server.port, line, "not loopback: %s" % line)
            for wide in ("*:%d" % server.port, "0.0.0.0:%d" % server.port, "[::]:%d" % server.port):
                self.assertNotIn(wide, line, "listening on all interfaces: %s" % line)
        code, _ = self.stop_and_measure(server, signal.SIGTERM)
        self.assertEqual(code, 0)

    # A3 -----------------------------------------------------------------------------------------
    def test_A3_signals_exit_zero_within_budget(self):
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(signal=sig.name):
                server = self.start()
                self.wait_ready(server)
                before = h.read_bytes(server.ready_path)
                pgid = server.proc.pid
                code, elapsed = self.stop_and_measure(server, sig)
                self.assertEqual(code, 0, "%s exit code %s after %.2f s" % (sig.name, code, elapsed))
                self.assertLessEqual(elapsed, SHUTDOWN_BUDGET_S)
                if os.path.exists(server.ready_path):
                    self.assertEqual(h.read_bytes(server.ready_path), before, "ready file changed on shutdown")
                self.assertFalse(h.group_alive(pgid), "process group survived %s" % sig.name)
                self.assertFalse(h.port_listening(server.port), "port still open after %s" % sig.name)
                print("\nA3 %s: exit=%s after %.2f s, port freed, group gone" % (sig.name, code, elapsed))

    # A4 -----------------------------------------------------------------------------------------
    def test_A4_bind_failure_exits_one_without_ready_file(self):
        port = h.free_port()
        dummy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dummy.bind(("127.0.0.1", port))
        dummy.listen(1)
        self.addCleanup(dummy.close)
        server = self.start(port=port)
        code = None
        try:
            code = server.proc.wait(timeout=START_BUDGET_S)
        except Exception:
            self.fail("server with a busy port did not exit; log tail: %s" % self.tail())
        self.assertEqual(code, 1, "bind failure must exit 1, got %s" % code)
        self.assertFalse(os.path.exists(server.ready_path), "ready file written although the bind failed")
        with open(self.log, "r", encoding="utf-8", errors="replace") as handle:
            log = handle.read().lower()
        self.assertTrue(
            any(word in log for word in ("address already in use", "errno 48", "error while attempting to bind")),
            "no clear bind error in the log; tail: %s" % self.tail(),
        )

    # A5 -----------------------------------------------------------------------------------------
    def test_A5_missing_catalogs_is_bounded_and_clear(self):
        cwd = h.make_data_copy(os.path.join(self.tmp, "nocat"), catalogs=False)
        server = self.start(cwd=cwd)
        outcome = None
        deadline = time.time() + START_BUDGET_S
        while time.time() < deadline and outcome is None:
            if server.proc.poll() is not None:
                outcome = "exit %s" % server.proc.returncode
            else:
                try:
                    status, _ = h.get_info(server.port, timeout=3)
                except OSError:  # connection refused: not listening yet, keep waiting for exit or /info
                    status = None
                if status is not None and server.ready_data() is not None:
                    outcome = "serves /info (HTTP %s)" % status
            time.sleep(0.5)
        print("\nA5 missing catalogs -> %s; log tail: %s" % (outcome, self.tail(6)))
        self.assertIsNotNone(outcome, "neither exit nor /info within %d s: hang" % START_BUDGET_S)
        if server.proc.poll() is None:
            code, _ = self.stop_and_measure(server, signal.SIGTERM)
            self.assertEqual(code, 0)
        else:
            self.assertNotEqual(server.proc.returncode, 0, "missing catalogs exit 0")

    # A6 -----------------------------------------------------------------------------------------
    def test_A6_open_stream_no_model_silent_output_and_sigterm(self):
        """Capture shutdown on REAL audio devices. Touches the local microphone and speakers, so it is OFF
        unless VC_REAL_AUDIO_TESTS=1. It posts serverAudioStated=1 with no model loaded (silence only).

        A never-open stream is a SKIP with the server's lastError, never a pass of the shutdown assertion.
        Only when streamsOpen is true: inFrames must grow, outRms must be 0, and SIGTERM must exit 0 in budget.
        """
        if os.environ.get("VC_REAL_AUDIO_TESTS") != "1":
            self.skipTest("real audio devices not exercised; set VC_REAL_AUDIO_TESTS=1")
        server = self.start()
        self.wait_ready(server)
        _, info = h.get_info(server.port)
        mic = h.find_device(info, "serverAudioInputDevices", h.MIC_NAME)
        spk = h.find_device(info, "serverAudioOutputDevices", h.SPEAKER_NAME)
        steps = [
            ("serverReadChunkSize", 64),
            ("serverInputDeviceId", mic["index"]),
            ("serverOutputDeviceId", spk["index"]),
            ("serverAudioSampleRate", int(spk["default_samplerate"])),
            ("serverAudioStated", 1),
        ]
        for key, val in steps:
            status, body = h.http(server.port, "POST", "/update_settings", form={"key": key, "val": str(val)}, timeout=60)
            print("\nA6 POST %s=%s -> HTTP %s %s" % (key, val, status, body[:120]))
            self.assertEqual(status, 200, "update_settings %s refused" % key)

        opened, stats = False, {}
        deadline = time.time() + 20
        while time.time() < deadline:
            _, info = h.get_info(server.port)
            stats = info["serverAudioStats"]
            if stats.get("streamsOpen"):
                opened = True
                break
            time.sleep(0.5)
        print("\nA6 streamsOpen=%s lastError=%r" % (opened, stats.get("lastError")))

        if not opened:
            code, elapsed = self.stop_and_measure(server, signal.SIGTERM)
            self.skipTest("streams did not open (no model loaded / microphone permission?): lastError=%r; "
                          "SIGTERM then exit %s in %.2f s" % (stats.get("lastError"), code, elapsed))

        _, first = h.get_info(server.port)
        time.sleep(2.0)
        _, second = h.get_info(server.port)
        moved = second["serverAudioStats"]["inFrames"] - first["serverAudioStats"]["inFrames"]
        print("\nA6 inFrames grew by %d in 2 s; inRms=%s outRms=%s" % (
            moved, second["serverAudioStats"]["inRms"], second["serverAudioStats"]["outRms"]))
        self.assertGreater(moved, 0, "streams open but no input frames arrived in 2 s (microphone permission "
                                     "denied for the terminal app?): lastError=%r" % second["serverAudioStats"].get("lastError"))
        self.assertEqual(second["serverAudioStats"]["outRms"], 0.0, "output is not silent with no model loaded")
        code, elapsed = self.stop_and_measure(server, signal.SIGTERM)
        self.assertEqual(code, 0, "SIGTERM during an open stream: exit %s after %.2f s" % (code, elapsed))
        self.assertFalse(h.group_alive(server.proc.pid), "server process group left behind after SIGTERM")
        print("\nA6 SIGTERM with stream open -> exit %s in %.2f s" % (code, elapsed))

    # A7 -----------------------------------------------------------------------------------------
    def test_A7_parallel_info_during_shutdown_does_not_hang(self):
        server = self.start()
        self.wait_ready(server)
        results = []

        def probe():
            began = time.time()
            try:
                status, _ = h.get_info(server.port, timeout=5)
                results.append(("status %s" % status, round(time.time() - began, 2)))
            except OSError as err:
                results.append(("error %s" % type(err).__name__, round(time.time() - began, 2)))

        threads = [threading.Thread(target=probe) for _ in range(2)]
        server.proc.send_signal(signal.SIGTERM)
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=8)
        self.assertFalse(any(t.is_alive() for t in threads), "a parallel /info request hung during shutdown")
        code = None
        try:
            code = server.proc.wait(timeout=SHUTDOWN_BUDGET_S)
        except Exception:
            self.fail("server still running after SIGTERM with parallel requests")
        print("\nA7 parallel /info during shutdown: %s; exit=%s" % (results, code))
        self.assertEqual(code, 0)


# Launcher for W1: a plain python process that starts the REAL server exactly like the supervisor does
# (VC_PARENT_PID = the launcher's own pid), then waits. The test SIGKILLs the launcher, not the server.
LAUNCHER_CODE = r'''
import os, subprocess, sys
ready, server_dir, venv_py, script, port, cwd, log_path, pid_path = sys.argv[1:9]
env = dict(os.environ)
env.update({"VC_HEADLESS": "1", "VC_READY_FILE": ready, "PYTHONPATH": server_dir, "VC_PARENT_PID": str(os.getpid())})
with open(log_path, "ab") as log:
    child = subprocess.Popen([venv_py, script, "--headless", "1", "-p", port, "--host", "127.0.0.1"],
                             cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
with open(pid_path, "w") as handle:
    handle.write(str(child.pid))
child.wait()
'''


@unittest.skipUnless(h.venv_ready(), SKIP_REASON)
class ParentWatchdogTests(unittest.TestCase):
    """Owner's orphan guard (DESIGN R4, VC_PARENT_PID): the real server stops itself when its supervisor dies.

    The helpers are the RealServerTests functions (plain functions that only use self.log / self.assert*).
    """

    setUp = RealServerTests.setUp
    start = RealServerTests.start
    wait_ready = RealServerTests.wait_ready
    tail = RealServerTests.tail
    stop_and_measure = RealServerTests.stop_and_measure

    def log_text(self):
        with open(self.log, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()

    def start_with_parent(self, value):
        server = h.RealServer(self, self.cwd, h.free_port(), self.log)
        server.start(extra_env={"VC_PARENT_PID": value})
        return server

    def test_W1_real_server_stops_when_its_supervisor_is_sigkilled(self):
        port = h.free_port()
        ready_path = os.path.join(self.cwd, "ready.launcher")
        pid_path = os.path.join(self.tmp, "child.pid")
        launcher = subprocess.Popen(
            [sys.executable, "-c", LAUNCHER_CODE, ready_path, h.SERVER_DIR, h.VENV_PY, h.SERVER_SCRIPT,
             str(port), self.cwd, self.log, pid_path],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )

        def reap_launcher():
            if launcher.poll() is None:
                launcher.kill()
                launcher.wait(timeout=10)

        self.addCleanup(reap_launcher)
        ready = h.wait_until(lambda: os.path.exists(pid_path) and h.read_json(ready_path) is not None,
                             START_BUDGET_S, 0.1)
        self.assertTrue(ready, "launched server never became ready; log tail: " + self.tail())
        with open(pid_path, "r", encoding="utf-8") as handle:
            child_pid = int(handle.read().strip())
        self.addCleanup(h.kill_group, child_pid)
        self.assertEqual(h.read_json(ready_path).get("pid"), child_pid, "ready pid is not the launched server")
        status, _ = h.get_info(port)
        self.assertEqual(status, 200)

        launcher.kill()  # the supervisor is SIGKILLed: it cannot stop the server
        launcher.wait(timeout=10)
        gone = h.wait_until(lambda: not h.pid_alive(child_pid) and not h.port_listening(port), 8.0, 0.1)
        self.assertTrue(gone, "server still running 8 s after its supervisor was SIGKILLed; log tail: " + self.tail())
        self.assertIn("is gone, stopping", self.log_text(), "server stopped, but not through the parent watchdog")
        self.assertNotIn("Traceback", self.log_text())

    def test_W2_malformed_parent_values_are_ignored(self):
        for value in ("abc", "0", "-3", ""):
            with self.subTest(VC_PARENT_PID=value):
                server = self.start_with_parent(value)
                self.assertIsNotNone(self.wait_ready(server), "no ready file; log tail: " + self.tail())
                time.sleep(3.0)  # three watchdog polls
                self.assertIsNone(server.proc.poll(), "server stopped on malformed VC_PARENT_PID %r" % value)
                status, _ = h.get_info(server.port)
                self.assertEqual(status, 200)
                code, _ = self.stop_and_measure(server, signal.SIGTERM)
                self.assertEqual(code, 0, "SIGTERM exit code %s" % code)
        self.assertNotIn("is gone, stopping", self.log_text(), "a malformed VC_PARENT_PID armed the watchdog")

    def test_W3_control_live_parent_keeps_server_running(self):
        server = self.start_with_parent(str(os.getpid()))  # this test process is alive and is the parent
        self.assertIsNotNone(self.wait_ready(server), "no ready file; log tail: " + self.tail())
        time.sleep(3.0)
        self.assertIsNone(server.proc.poll(), "server stopped although its parent is alive")
        code, _ = self.stop_and_measure(server, signal.SIGTERM)
        self.assertEqual(code, 0)
        self.assertNotIn("is gone, stopping", self.log_text())


PROBE = os.path.join(h.TESTSUPPORT_DIR, "starved_probe.py")
PROBE_BLOCK = 64  # frames per callback block used by starved_probe.py


@unittest.skipUnless(h.venv_ready(), SKIP_REASON)
class StarvedQueueTests(unittest.TestCase):
    """T1 (DESIGN R4-1): audio output queue starved while capture is active. No audio device, no model.

    starved_probe.py stubs `sounddevice` before the server code is imported, so no stream is ever opened.
    (1)+(2) drive the REAL ServerDevice callbacks. (3) runs the REAL HeadlessRunner (the --headless exit path) on a
    stub ASGI app while a non-daemon thread is blocked. The real start() loop cannot open streams without a model
    (its get_processing_sampling_rate() call fails), so the probe marks the capture active itself and every such
    state is asserted as a precondition before the behaviour under test.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vc starved test ", dir="/tmp")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.log = os.path.join(self.tmp, "probe.log")

    def probe_env(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = h.SERVER_DIR
        return env

    def read_log(self):
        try:
            with open(self.log, "r", encoding="utf-8", errors="replace") as handle:
                return handle.read()
        except OSError:
            return ""

    def wait_json_line(self, prefix, proc, budget):
        deadline = time.time() + budget
        while time.time() < deadline:
            for line in self.read_log().splitlines():
                if line.startswith(prefix):
                    return json.loads(line[len(prefix):])
            if proc.poll() is not None:
                self.fail("probe exited (%s) before printing %s: %s" % (proc.returncode, prefix.strip(), self.read_log()[-800:]))
            time.sleep(0.1)
        self.fail("probe did not print %s within %d s: %s" % (prefix.strip(), budget, self.read_log()[-800:]))

    def wait_serving(self, port, proc):
        deadline = time.time() + START_BUDGET_S
        while time.time() < deadline:
            try:
                status, _ = h.http(port, "GET", "/", timeout=2.0)
            except OSError:
                status = None
            if status == 200:
                return
            if proc.poll() is not None:
                self.fail("headless runner exited (%s) before serving: %s" % (proc.returncode, self.read_log()[-800:]))
            time.sleep(0.1)
        self.fail("headless runner did not answer 200 on / within %d s" % START_BUDGET_S)

    def reap(self, proc):
        if proc.poll() is None:
            h.kill_group(proc.pid)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if h.group_alive(proc.pid):
            h.kill_group(proc.pid)

    # (1) and (2) ----------------------------------------------------------------------------------
    def test_T1_1_2_callbacks_empty_queue_is_silence_and_input_counts(self):
        proc = subprocess.run([h.VENV_PY, PROBE, "callbacks"], cwd=self.tmp, env=self.probe_env(),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=START_BUDGET_S)
        out = proc.stdout.decode("utf-8", "replace")
        self.assertEqual(proc.returncode, 0, "callbacks probe failed: " + out[-800:])
        lines = [ln for ln in out.splitlines() if ln.startswith("PROBE_RESULT ")]
        self.assertTrue(lines, "precondition: the probe printed no result: " + out[-800:])
        result = json.loads(lines[-1][len("PROBE_RESULT "):])
        self.assertTrue(result["headless"] and result["statsEnabled"], "precondition: not in headless stats mode")
        stats, seq = result["stats"], result["sequence"]

        # (1) empty output queue: the callback writes silence, counts an underrun and the frames it wrote
        self.assertEqual(seq["starved_1_rms"], 0.0, "an empty output queue must write zeros")
        self.assertEqual(seq["starved_2_rms"], 0.0, "a second empty output queue must write zeros")
        self.assertEqual(stats["underruns"], 2, "each empty-queue callback must count one underrun: %r" % stats)
        self.assertEqual(stats["outFrames"], 3 * PROBE_BLOCK, "every output callback counts its frames: %r" % stats)
        self.assertEqual(stats["outRms"], 0.0, "the last block written was silence")

        # (2) input callback with non-silent frames: inFrames and inRms update, the block is queued for output
        self.assertEqual(stats["inFrames"], PROBE_BLOCK, "input frames not counted: %r" % stats)
        self.assertAlmostEqual(stats["inRms"], 0.25, places=3, msg="input RMS not recorded")
        self.assertEqual(seq["queued_after_input"], 1, "the converted block was not queued for output")
        self.assertAlmostEqual(seq["consumed_rms"], 0.25, places=3, msg="the queued block did not reach the output")
        self.assertEqual(seq["pending_after"], 0, "the output queue was not drained by the consumed block")
        print("\nT1-1/2 callbacks: underruns=%d outFrames=%d inFrames=%d inRms=%.3f consumed_rms=%.3f" % (
            stats["underruns"], stats["outFrames"], stats["inFrames"], stats["inRms"], seq["consumed_rms"]))

    # (3) ------------------------------------------------------------------------------------------
    def test_T1_3_starved_capture_sigterm_exits_zero_within_budget(self):
        port = h.free_port()
        with open(self.log, "ab") as log:
            proc = subprocess.Popen([h.VENV_PY, PROBE, "runner", str(port)], cwd=self.tmp, env=self.probe_env(),
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        self.addCleanup(self.reap, proc)
        pre = self.wait_json_line("PRECONDITIONS ", proc, START_BUDGET_S)
        self.assertTrue(pre["headless"] and pre["streamsOpen"], "precondition: capture not marked active: %r" % pre)
        self.assertTrue(pre["blocked_alive"], "precondition: the blocked non-daemon thread is not alive")
        self.assertGreaterEqual(pre["inFrames"], PROBE_BLOCK, "precondition: no input frames were received")
        self.assertGreaterEqual(pre["underruns"], 2, "precondition: the output queue was not starved")
        self.assertEqual(pre["sequence"]["starved_2_rms"], 0.0, "precondition: starved output was not silent")
        self.wait_serving(port, proc)

        pgid = proc.pid
        started = time.time()
        proc.send_signal(signal.SIGTERM)
        try:
            code = proc.wait(timeout=SHUTDOWN_BUDGET_S)
        except subprocess.TimeoutExpired:
            self.fail("SIGTERM during a starved capture: still running after %.1f s; log: %s"
                      % (SHUTDOWN_BUDGET_S, self.read_log()[-800:]))
        elapsed = time.time() - started
        self.assertEqual(code, 0, "SIGTERM during a starved capture must exit 0, got %s: %s" % (code, self.read_log()[-500:]))
        self.assertLessEqual(elapsed, SHUTDOWN_BUDGET_S)
        self.assertFalse(h.group_alive(pgid), "process group survived SIGTERM (a non-daemon thread kept it alive)")
        self.assertFalse(h.port_listening(port), "port still open after SIGTERM")
        print("\nT1-3 starved capture + blocked non-daemon thread: SIGTERM exit=%s after %.2f s, group gone" % (code, elapsed))


if __name__ == "__main__":
    unittest.main()
