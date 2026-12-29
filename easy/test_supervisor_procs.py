"""Process-ownership tests for the supervisor (real child processes, no hardware).

Run: python3 -m unittest discover -s easy -p "test_supervisor_procs.py" -v
"""
import os
import signal
import subprocess
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vc_easy  # noqa: E402


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class OwnedProcessTests(unittest.TestCase):
    def tearDown(self):
        # Never leave sleep processes behind, even when an assertion failed.
        vc_easy.stop_many(list(vc_easy._OWNED), grace=0.5)
        self.assertEqual(vc_easy._OWNED, [])

    def test_child_gets_its_own_process_group(self):
        proc = vc_easy.spawn_owned(["sleep", "300"])
        self.assertEqual(os.getpgid(proc.pid), proc.pid)
        self.assertIn(proc, vc_easy._OWNED)
        vc_easy.stop_many([proc], grace=5)

    def test_term_reaps_the_whole_group_including_nested_children(self):
        proc = vc_easy.spawn_owned(["sh", "-c", "sleep 300 & wait"])
        time.sleep(0.3)  # give sh time to start its background sleep
        pgid = proc.pid
        self.assertTrue(group_exists(pgid))
        vc_easy.stop_many([proc], grace=5)
        self.assertFalse(group_exists(pgid))
        self.assertEqual(vc_easy._OWNED, [])

    def test_child_ignoring_term_is_killed_after_grace(self):
        proc = vc_easy.spawn_owned(["sh", "-c", "trap '' TERM; sleep 300 & wait"])
        time.sleep(0.3)
        pgid = proc.pid
        started = time.time()
        vc_easy.stop_many([proc], grace=0.5)
        elapsed = time.time() - started
        self.assertGreaterEqual(elapsed, 0.4)  # the grace period was honoured
        self.assertLess(elapsed, 5.0)
        self.assertFalse(group_exists(pgid))
        self.assertEqual(proc.returncode, -signal.SIGKILL)
        self.assertEqual(vc_easy._OWNED, [])

    def test_registry_is_empty_after_stopping_several_children(self):
        procs = [vc_easy.spawn_owned(["sleep", "300"]) for _ in range(3)]
        self.assertEqual(len(vc_easy._OWNED), 3)
        vc_easy.stop_many(list(vc_easy._OWNED), grace=5)
        self.assertEqual(vc_easy._OWNED, [])
        for proc in procs:
            self.assertIsNotNone(proc.returncode)

    def test_wait_owned_returns_exit_code_and_forgets_child(self):
        proc = vc_easy.spawn_owned(["sh", "-c", "exit 3"])
        self.assertEqual(vc_easy.wait_owned(proc, timeout=10), 3)
        self.assertEqual(vc_easy._OWNED, [])

    def test_wait_owned_timeout_stops_the_group(self):
        proc = vc_easy.spawn_owned(["sh", "-c", "sleep 300 & wait"])
        pgid = proc.pid
        self.assertIsNone(vc_easy.wait_owned(proc, timeout=0.5))
        self.assertFalse(group_exists(pgid))
        self.assertEqual(vc_easy._OWNED, [])


class SpawnSignalTests(unittest.TestCase):
    """Fix E: a termination signal that arrives during spawn_owned is deferred until the child is registered."""

    def tearDown(self):
        vc_easy.stop_many(list(vc_easy._OWNED), grace=0.5)
        self.assertEqual(vc_easy._OWNED, [])

    def test_signal_during_spawn_is_seen_only_after_registration(self):
        from unittest import mock
        import subprocess

        seen = []

        def handler(signum, frame):
            seen.append(list(vc_easy._OWNED))

        real_popen = subprocess.Popen

        class SignallingPopen(real_popen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                os.kill(os.getpid(), signal.SIGTERM)  # arrives while spawn_owned is still in progress

        previous = signal.signal(signal.SIGTERM, handler)
        try:
            with mock.patch.object(vc_easy.subprocess, "Popen", SignallingPopen):
                child = vc_easy.spawn_owned(["sleep", "5"])
        finally:
            signal.signal(signal.SIGTERM, previous)
        self.assertEqual(len(seen), 1, "the deferred signal was not delivered after spawn")
        self.assertEqual(seen[0], [child], "the child was not registered when the signal was delivered")
        self.assertNotIn(signal.SIGTERM, signal.pthread_sigmask(signal.SIG_BLOCK, []), "spawn left TERM blocked")

    def test_child_does_not_inherit_the_blocked_mask(self):
        script = (
            "import signal; m = signal.pthread_sigmask(signal.SIG_BLOCK, []); "
            "print(int(signal.SIGTERM) in m, int(signal.SIGINT) in m, int(signal.SIGHUP) in m)"
        )
        child = vc_easy.spawn_owned([sys.executable, "-c", script], stdout=subprocess.PIPE)
        out, _err = child.communicate(timeout=20)
        vc_easy._forget(child)
        self.assertEqual(out.decode("ascii").strip(), "False False False")


if __name__ == "__main__":
    unittest.main()
