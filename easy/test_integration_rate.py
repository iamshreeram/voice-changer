"""44.1 kHz ordering test (supervisor + fake server; the temp layout's probe is faked, production is untouched).

Forced pick: the layout's copy of probe_rate.py accepts 44100 only, so pick_rate must refuse 48000 and choose
44100 (DEFAULT_RATES = 48000, 44100). Everything else is the production vc_easy.py talking to the fake server.

Asserted from the fake server's request log (in order):
  - serverAudioSampleRate / inputSampleRate / outputSampleRate / serverReadChunkSize are posted with 44100 / 64
  - a /info read-back happens after those posts and BEFORE the first /test (apply_settings does the
    settings read-back and the slot check on that one response)
  - the first 12 /test bodies are block_samples(64, 44100) = 7526 samples each
  - serverAudioStated=1 is posted only after the last /test (after the probe)
Needs easy/.venv (the supervisor copies its real venv into the layout); skipped with a reason otherwise.
"""
import json
import os
import signal
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testsupport import harness as h  # noqa: E402
import vc_easy  # noqa: E402  (stdlib only, no import-time side effects)

SKIP_REASON = "easy/.venv is missing: run easy/setup.sh first (these checks use the real venv)"
READY_WAIT = 150
EXIT_WAIT = 30
RATE = 44100
CHUNK = 64
RATE_KEYS = ("serverAudioSampleRate", "inputSampleRate", "outputSampleRate")

FAKE_PROBE = """import sys
# Test-layout stand-in for probe_rate.py: only 44100 Hz is "supported" on this fake Mac.
sys.exit(0 if int(sys.argv[3]) == 44100 else 1)
"""


@unittest.skipUnless(h.venv_ready(), SKIP_REASON)
class Rate44Tests(unittest.TestCase):
    def layout(self):
        lay = h.Layout(self, chunk=CHUNK)  # real device names, PORT free, CHUNK 64
        with open(os.path.join(lay.easy, "probe_rate.py"), "w", encoding="utf-8") as handle:
            handle.write(FAKE_PROBE)
        return lay

    def test_44100_pick_posts_44100_and_reads_back_before_first_test(self):
        lay = self.layout()
        run = lay.launch()
        self.assertTrue(run.wait_for_or_exit("Voice changer ready", READY_WAIT),
                        "no ready line (forced 44.1 kHz run): " + run.text()[-800:])
        run.signal(signal.SIGINT)
        self.assertEqual(run.wait(EXIT_WAIT), 0, "SIGINT: " + run.text()[-800:])

        reqs = lay.fake_requests()
        settings = [(i, r["form"]["key"], r["form"]["val"]) for i, r in enumerate(reqs)
                    if r.get("form") and r.get("path") == "/update_settings"]
        print("\nRATE44 settings order: %r" % [(k, v) for _, k, v in settings][:12])

        # 1. the forced 44.1 kHz pick reaches every rate key; chunk 64 is posted
        for key in RATE_KEYS:
            vals = [v for _, k, v in settings if k == key]
            self.assertEqual(vals, [str(RATE)], "%s posted %r, expected only 44100" % (key, vals))
        chunk_vals = [v for _, k, v in settings if k == "serverReadChunkSize"]
        self.assertEqual(chunk_vals, [str(CHUNK)], "serverReadChunkSize posted %r" % chunk_vals)

        # 2. read-back ordering: settings -> /info -> first /test
        test_idx = [i for i, r in enumerate(reqs) if r.get("path") == "/test"]
        self.assertTrue(test_idx, "no /test request was sent")
        first_test = test_idx[0]
        rate_post_idx = [i for i, k, _ in settings if k in RATE_KEYS + ("serverReadChunkSize",)]
        self.assertLess(max(rate_post_idx), first_test, "a rate/chunk setting was posted after the first /test")
        infos = [i for i, r in enumerate(reqs)
                 if r.get("method") == "GET" and r.get("path", "").split("?")[0] == "/info"]
        readbacks = [i for i in infos if max(rate_post_idx) < i < first_test]
        self.assertTrue(readbacks, "no /info read-back between the 44.1 kHz settings and the first /test")

        # 3. probe blocks: 12 bodies, each block_samples(64, 44100) samples
        block = vc_easy.block_samples(CHUNK, RATE)
        self.assertEqual(block, 7526, "block_samples(64, 44100) changed: %d" % block)
        sizes = [reqs[i].get("samples") for i in test_idx]
        self.assertGreaterEqual(len(sizes), vc_easy.PROBE_BLOCKS, "probe sent %d blocks" % len(sizes))
        self.assertEqual(sizes[:vc_easy.PROBE_BLOCKS], [block] * vc_easy.PROBE_BLOCKS,
                         "test block sizes %r, expected %d samples each" % (sizes[:vc_easy.PROBE_BLOCKS], block))

        # 4. capture starts only after the probe
        started = [i for i, k, v in settings if k == "serverAudioStated" and v == "1"]
        self.assertEqual(len(started), 1, "serverAudioStated=1 posted %d times" % len(started))
        probe_end = test_idx[vc_easy.PROBE_BLOCKS - 1]  # the 12th probe block
        self.assertGreater(started[0], probe_end, "serverAudioStated=1 was posted before the probe finished")

    def test_44100_wrong_model_rate_readback_stops_before_probe(self):
        """A wrong /info value for EACH rate key in turn must stop the run at the read-back, before any /test."""
        for key in RATE_KEYS:
            with self.subTest(key=key):
                lay = self.layout()
                lay.fake(readback=json.dumps({key: 48000}))  # the forced pick is 44100, so 48000 is a wrong read-back
                run = lay.launch()
                self.assertEqual(run.wait(READY_WAIT), 1, "%s wrong read-back must exit 1: %s" % (key, run.text()[-800:]))
                self.assertIn("The server did not accept the settings", run.text())
                self.assertIn("%s is 48000" % key, run.text())
                reqs = lay.fake_requests()
                posts = [r["form"]["key"] for r in reqs if r.get("form") and r.get("path") == "/update_settings"]
                self.assertIn(key, posts, "precondition: %s was never posted" % key)
                infos = [r for r in reqs if r.get("method") == "GET" and r.get("path", "").split("?")[0] == "/info"]
                self.assertTrue(infos, "precondition: no /info read-back happened for %s" % key)
                tests_sent = [r for r in reqs if r.get("path") == "/test"]
                self.assertEqual(tests_sent, [], "a /test probe was sent after a wrong %s read-back" % key)
                self.assertEqual(lay.posted("serverAudioStated"), [], "capture started after a wrong %s read-back" % key)
                alive = [pid for pid in lay.server_pids() if h.pid_alive(pid)]
                self.assertEqual(alive, [], "orphan servers after %s mismatch: %s" % (key, alive))


if __name__ == "__main__":
    unittest.main()
