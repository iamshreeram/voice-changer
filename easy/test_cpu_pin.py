"""VC_FORCE_CPU: the one-click launcher keeps the RVC torch models off the Apple GPU (MPS).

Why: on torch 2.0.1 the hubert embedder hits `aten::_weight_norm_interface`, which MPS does not implement,
so every conversion block crashed (real run, easy/server.log). VC_FORCE_CPU=1 is an RVC-torch MPS opt-out set
only by the launcher's server child. It is not a global CPU guarantee (ONNX providers are chosen separately).

Device cases run in the venv interpreter (real torch) with CUDA mocked absent and MPS mocked available, and a
FRESH DeviceManager per case (the class is a singleton in production, so the env is read at construction).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

EASY_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.join(os.path.dirname(EASY_DIR), "server")
VENV_PYTHON = os.path.join(EASY_DIR, ".venv", "bin", "python")
SKIP_REASON = "easy/.venv is missing: run easy/setup.sh first (the probe needs the venv's torch)"
SENTINEL = "@@RESULT@@"

PROBE = r"""
import json, os
from unittest import mock
import torch
with mock.patch("torch.cuda.device_count", return_value=0), \
     mock.patch("torch.backends.mps.is_available", return_value=True):
    from voice_changer.RVC.deviceManager.DeviceManager import DeviceManager
    dm = DeviceManager()
    print("@@RESULT@@" + json.dumps({"d0": str(dm.getDevice(0)), "dm1": str(dm.getDevice(-1))}))
"""


def run_probe(env_value):
    env = {k: v for k, v in os.environ.items() if k != "VC_FORCE_CPU"}
    env["PYTHONPATH"] = SERVER_DIR
    if env_value is not None:
        env["VC_FORCE_CPU"] = env_value
    proc = subprocess.run([VENV_PYTHON, "-c", PROBE], env=env, capture_output=True, text=True, timeout=120)
    for line in proc.stdout.splitlines():
        if line.startswith(SENTINEL):
            return json.loads(line[len(SENTINEL):])
    raise AssertionError("probe printed no result. rc=%s stderr=%s" % (proc.returncode, proc.stderr[-800:]))


@unittest.skipUnless(os.path.exists(VENV_PYTHON), SKIP_REASON)
class DeviceManagerForceCpu(unittest.TestCase):
    def test_force_cpu_one_selects_cpu_for_both_ids(self):
        got = run_probe("1")
        self.assertEqual(got, {"d0": "cpu", "dm1": "cpu"})

    def test_env_unset_keeps_mps_for_both_ids(self):
        got = run_probe(None)
        self.assertEqual(got, {"d0": "mps", "dm1": "mps"})

    def test_env_zero_keeps_mps(self):
        got = run_probe("0")
        self.assertEqual(got, {"d0": "mps", "dm1": "mps"})

    def test_env_other_values_keep_mps(self):
        # Only the exact string "1" opts out; "true"/empty must not silently change behaviour.
        for value in ("", "true", "yes"):
            with self.subTest(value=value):
                self.assertEqual(run_probe(value), {"d0": "mps", "dm1": "mps"})


class StartServerPassesForceCpu(unittest.TestCase):
    def test_child_env_has_force_cpu(self):
        sys.path.insert(0, EASY_DIR)
        try:
            import vc_easy
        finally:
            sys.path.remove(EASY_DIR)
        captured = {}

        def fake_spawn(argv, cwd=None, env=None, pass_fds=()):
            captured["env"] = env
            return mock.Mock()

        sess = mock.Mock()
        sess.lock_fd = None
        cfg = {"PORT": 18888}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(vc_easy, "DATA_DIR", tmp), \
                mock.patch.object(vc_easy, "SERVER_LOG", os.path.join(tmp, "server.log")), \
                mock.patch.object(vc_easy, "spawn_logged", fake_spawn):
            vc_easy.start_server(cfg, sess)
        self.assertEqual(captured["env"].get("VC_FORCE_CPU"), "1")
        self.assertEqual(captured["env"].get("VC_HEADLESS"), "1")  # existing contract unchanged


if __name__ == "__main__":
    unittest.main()
