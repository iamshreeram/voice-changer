#!/usr/bin/env python3
"""Tests for easy/get_models_standalone.sh --extra-voices (stdlib unittest, python >= 3.8).

Nothing here touches the real internet, the real easy/drop-in or easy/data:
  * an in-process HTTP server on 127.0.0.1 serves small fake bodies; the URL hooks
    (VC_URL_HUBERT/RMVPE/MODEL/ICON and VC_URL_ARIJIT/TAMIL_PTH/TAMIL_INDEX) point at it;
  * the script is COPIED into a temp dir and its fixed SHA-256 pins are rewritten to the pins of the fake bodies;
  * "repo layout" = copy of the script + empty provision.py + data/ + a stub .venv/bin/python that records calls;
  * proxy variables are stripped, VC_NO_PAUSE=1, stdin is /dev/null, every subprocess has a 60 s timeout,
    and everything runs under the macOS /bin/bash (3.2).
Run:  python3 -m unittest discover -s easy -p test_get_models_standalone.py -v
"""
import hashlib
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT_SRC = os.path.join(HERE, "get_models_standalone.sh")
BASH = "/bin/bash"
TIMEOUT = 60

CORE = ["hubert_base.pt", "rmvpe_20231006.onnx", "tsukuyomi_v2_40k_e100_simple.onnx", "tsukuyomi-chan.png"]
EXTRA = [
    "extra-voices/arijit-singh/ArjitSingh.zip",
    "extra-voices/tamil-female/tamil_female_v2.pth",
    "extra-voices/tamil-female/tamil_female_v2_added_IVF256_Flat_nprobe_1_tamil_female_v2_v2.index",
]
# route key -> (relative name, URL env hook, production SHA-256 pin or None for the PNG)
ITEMS = {
    "hubert": (CORE[0], "VC_URL_HUBERT", "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96"),
    "rmvpe": (CORE[1], "VC_URL_RMVPE", "84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219"),
    "model": (CORE[2], "VC_URL_MODEL", "99d294dd30b1fcb2881285af9e9fcf0f5fab19187703ffdd746d5fb7b725fcf6"),
    "icon": (CORE[3], "VC_URL_ICON", None),
    "arijit": (EXTRA[0], "VC_URL_ARIJIT", "f899b06e2fd4d19eabfe329e271690b37f19af79435abd275e272615e3c59a35"),
    "tpth": (EXTRA[1], "VC_URL_TAMIL_PTH", "a63eeca169a2602f1f1e3ffb59e10cfddf85e108560bb5641dc8e661b1ab9213"),
    "tindex": (EXTRA[2], "VC_URL_TAMIL_INDEX", "17b94fcdafdaa8df0e08636b0882fde0a64038aade5160225fd9f4f6d6c6743d"),
}
BODIES = {k: (b"\x89PNG\r\n\x1a\n" + b"icon" * 20) if k == "icon" else (k.encode() * 300) for k in ITEMS}
KEY_OF = {v[0]: k for k, v in ITEMS.items()}
FAKE_SHA = {k: hashlib.sha256(b).hexdigest() for k, b in BODIES.items()}
STUB = """#!/bin/sh
echo "ARGS: $*" >> "$STUB_LOG"
echo "DROP: $VC_DROP_IN_DIR" >> "$STUB_LOG"
for f in hubert_base.pt rmvpe_20231006.onnx tsukuyomi_v2_40k_e100_simple.onnx tsukuyomi-chan.png; do
  [ -s "$VC_DROP_IN_DIR/$f" ] || { echo "MISSING $f" >> "$STUB_LOG"; exit 9; }
done
exit "${STUB_RC:-0}"
"""


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        srv = self.server
        key = self.path.strip("/")
        srv.requests.append((key, self.headers.get("Range")))
        route = srv.routes.get(key, {"kind": "404"})
        kind = route["kind"]
        body = route.get("body", BODIES.get(key, b""))
        if kind == "404":
            self.send_response(404)
            self.end_headers()
            return
        if kind == "trunc_once" and srv.hits(key) == 1:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: len(body) // 2])
            return
        if kind == "stall":
            self.send_response(200)
            self.send_header("Content-Length", "100000000")
            self.end_headers()
            self.wfile.flush()
            srv.stop.wait(40)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def hits(self, key):
        return len([r for r in self.requests if r[0] == key])


class ExtraVoicesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vcx-")
        self.srv = _Server(("127.0.0.1", 0), _Handler)
        self.srv.requests = []
        self.srv.stop = threading.Event()
        self.srv.routes = {k: {"kind": "ok"} for k in ITEMS}
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        self.srv.stop.set()
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---------------------------------------------------------------- fixtures
    def patched_script(self, dirpath):
        """Copy of the script with the production pins replaced by the pins of the fake bodies."""
        with open(SCRIPT_SRC) as fh:
            text = fh.read()
        for key, (_name, _hook, pin) in ITEMS.items():
            if pin:
                text = text.replace(pin, FAKE_SHA[key])
        os.makedirs(dirpath, exist_ok=True)
        dest = os.path.join(dirpath, "get_models_standalone.sh")
        with open(dest, "w") as fh:
            fh.write(text)
        os.chmod(dest, 0o755)
        return dest

    def plain(self, name="plain"):
        """Download-only layout: just the script copy (no provision.py => custom folder mode)."""
        return self.patched_script(os.path.join(self.tmp, name))

    def repo(self, name="re po", venv=True):
        """Repo layout. Returns (script, easy_dir, stub_log)."""
        easy = os.path.join(self.tmp, name, "easy")
        script = self.patched_script(easy)
        open(os.path.join(easy, "provision.py"), "w").close()
        os.makedirs(os.path.join(easy, "data"))
        log = os.path.join(self.tmp, "stub.log")
        if venv:
            vdir = os.path.join(easy, ".venv", "bin")
            os.makedirs(vdir)
            py = os.path.join(vdir, "python")
            with open(py, "w") as fh:
                fh.write(STUB)
            os.chmod(py, 0o755)
        return script, easy, log

    def env(self, extra=None, hooks=True):
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        env.update({"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "VC_NO_PAUSE": "1"})
        if hooks:
            for key, (_n, hook, _p) in ITEMS.items():
                env[hook] = "http://127.0.0.1:%d/%s" % (self.port, key)
        env.update(extra or {})
        return env

    def run_script(self, script, args, env=None, cwd=None, timeout=TIMEOUT):
        t0 = time.time()
        p = subprocess.run([BASH, script] + list(args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=env or self.env(), cwd=cwd or self.tmp, timeout=timeout,
                           universal_newlines=True)
        p.elapsed = time.time() - t0
        return p

    def gets(self, *keys):
        return [r for r in self.srv.requests if not keys or r[0] in keys]

    def write(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)

    def put_core(self, dest):
        for name in CORE:
            self.write(os.path.join(dest, name), BODIES[KEY_OF[name]])

    def put_extras(self, base, nested=True, skip=()):
        for name in EXTRA:
            if name in skip:
                continue
            rel = name if nested else os.path.basename(name)
            self.write(os.path.join(base, rel), BODIES[KEY_OF[name]])

    def assert_file(self, path, key):
        self.assertTrue(os.path.isfile(path), "missing: " + path)
        self.assertEqual(sha_file(path), FAKE_SHA[key], "wrong content: " + path)

    def assert_all_extras(self, dest):
        for name in EXTRA:
            self.assert_file(os.path.join(dest, name), KEY_OF[name])

    def assert_no_leftovers(self, dest):
        for root, dirs, files in os.walk(dest):
            for n in dirs + files:
                self.assertFalse(n.endswith(".part") or n.startswith(".xtmp"), "leftover: " + os.path.join(root, n))

    def stub_calls(self, log):
        if not os.path.exists(log):
            return []
        with open(log) as fh:
            return [ln.rstrip("\n") for ln in fh if ln.startswith("ARGS:")]

    # ---------------------------------------------------------------- tests
    def test_t01_syntax_pins_and_bash_version(self):
        print("\n[bash] " + subprocess.run([BASH, "--version"], stdout=subprocess.PIPE, universal_newlines=True).stdout.splitlines()[0])
        r = subprocess.run([BASH, "-n", SCRIPT_SRC], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        self.assertEqual(r.returncode, 0, r.stdout)
        with open(SCRIPT_SRC) as fh:
            text = fh.read()
        for key, (_n, hook, pin) in ITEMS.items():
            self.assertIn("${%s:-" % hook, text, "missing default-able hook " + hook)
            if pin:
                self.assertEqual(text.count(pin), 1, "pin for %s must appear exactly once" % key)
                self.assertRegex(pin, r"^[0-9a-f]{64}$")

    def test_t02_no_flag_core_only_even_with_hooks_set(self):
        script = self.plain()
        dest = os.path.join(self.tmp, "dl")
        r = self.run_script(script, [dest])
        self.assertEqual(r.returncode, 0, r.stdout)
        for name in CORE:
            self.assertTrue(os.path.isfile(os.path.join(dest, name)), name)
        self.assertFalse(os.path.exists(os.path.join(dest, "extra-voices")))
        self.assertEqual(self.gets("arijit", "tpth", "tindex"), [])
        self.assertIn("All 4 files are verified", r.stdout)
        self.assertNotIn("Extra voices", r.stdout)

    def test_t03_flag_downloads_all_seven_to_exact_paths(self):
        dest = os.path.join(self.tmp, "dl")
        r = self.run_script(self.plain(), ["--extra-voices", dest])
        self.assertEqual(r.returncode, 0, r.stdout)
        for name in CORE:
            self.assertTrue(os.path.isfile(os.path.join(dest, name)), name)
        self.assert_all_extras(dest)
        self.assertIn("Extra voices verified: 3/3", r.stdout)
        for key in ("arijit", "tpth", "tindex"):  # three hooks hit three distinct routes, once each
            self.assertEqual(self.srv.hits(key), 1, key)
        self.assert_no_leftovers(dest)

    def test_t04_wrong_content_extra_is_removed_others_kept(self):
        self.srv.routes["arijit"] = {"kind": "ok", "body": b"not the real zip"}
        dest = os.path.join(self.tmp, "dl")
        r = self.run_script(self.plain(), ["--extra-voices", dest])
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertFalse(os.path.exists(os.path.join(dest, EXTRA[0])))
        self.assert_file(os.path.join(dest, EXTRA[1]), "tpth")
        self.assert_file(os.path.join(dest, EXTRA[2]), "tindex")
        for name in CORE:
            self.assertTrue(os.path.isfile(os.path.join(dest, name)), name)
        self.assertIn("EXTRA FAILED:", r.stdout)
        self.assertIn("ArjitSingh.zip", r.stdout)
        self.assertIn("Extra voices verified: 2/3", r.stdout)
        self.assert_no_leftovers(dest)

    def test_t05_404_extra_later_extras_still_processed(self):
        self.srv.routes["arijit"] = {"kind": "404"}
        dest = os.path.join(self.tmp, "dl")
        r = self.run_script(self.plain(), ["--extra-voices", dest])
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertFalse(os.path.exists(os.path.join(dest, EXTRA[0])))
        self.assert_file(os.path.join(dest, EXTRA[1]), "tpth")
        self.assert_file(os.path.join(dest, EXTRA[2]), "tindex")
        self.assertIn("EXTRA FAILED:", r.stdout)
        self.assert_no_leftovers(dest)

    def test_t06_rerun_with_everything_present_makes_zero_requests(self):
        dest = os.path.join(self.tmp, "dl")
        script = self.plain()
        self.assertEqual(self.run_script(script, ["--extra-voices", dest]).returncode, 0)
        before = len(self.srv.requests)
        r = self.run_script(script, ["--extra-voices", dest])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(len(self.srv.requests), before)
        self.assertIn("Extra voices verified: 3/3", r.stdout)

    def test_t07_core_failure_with_flag_means_no_extra_traffic_and_no_placement(self):
        self.srv.routes["hubert"] = {"kind": "404"}
        script, easy, log = self.repo()
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log}))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertEqual(self.gets("arijit", "tpth", "tindex"), [])
        self.assertEqual(self.stub_calls(log), [])
        self.assertTrue(self.gets("hubert"), "the core download must have been attempted")
        self.assertNotIn("unknown option", r.stdout)
        self.assertIn("Some files failed", r.stdout)

    def test_t08_placement_runs_and_exit_codes_follow_the_extras(self):
        cases = [  # (stub rc, failing extra?, expected exit)
            (10, False, 0), (10, True, 1), (0, True, 1), (0, False, 0)]
        for rc, fail, want in cases:
            with self.subTest(rc=rc, fail=fail):
                self.srv.requests.clear()
                self.srv.routes["arijit"] = {"kind": "404"} if fail else {"kind": "ok"}
                script, easy, log = self.repo(name="re po %s%s" % (rc, fail))
                if os.path.exists(log):
                    os.remove(log)
                r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log, "STUB_RC": str(rc)}))
                self.assertEqual(r.returncode, want, r.stdout)
                calls = self.stub_calls(log)
                self.assertEqual(len(calls), 1, calls)
                self.assertEqual(calls[0], "ARGS: %s --offline" % os.path.join(easy, "provision.py"))
                with open(log) as fh:
                    self.assertIn("DROP: " + os.path.join(easy, "drop-in"), fh.read())
                self.assertNotIn("Placing failed", r.stdout)
                self.assertIn("Done. The voice changer now has", r.stdout)
                self.assertFalse(os.path.exists(os.path.join(easy, "drop-in", ".place.log")))
                if fail:
                    self.assertIn("EXTRA FAILED:", r.stdout)

    def test_t09_stub_rc7_is_fatal(self):
        script, easy, log = self.repo()
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log, "STUB_RC": "7"}))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("Placing failed (exit 7)", r.stdout)

    def test_t10_from_flat_folder_places_everything_without_network(self):
        src = os.path.join(self.tmp, "usb stick")
        self.put_core(src)
        self.put_extras(src, nested=False)
        script, easy, log = self.repo(venv=False)
        r = self.run_script(script, ["--extra-voices", "--from", src])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assert_all_extras(os.path.join(easy, "drop-in"))
        self.assertEqual(self.srv.requests, [])
        self.assertIn("Extra voices verified: 3/3", r.stdout)
        self.assertIn("--extra-voices --from", r.stdout)  # handoff hint is shown
        self.assert_no_leftovers(os.path.join(easy, "drop-in"))

    def test_t11_from_nested_layout_produced_by_a_download(self):
        dl = os.path.join(self.tmp, "dl")
        self.assertEqual(self.run_script(self.plain(), ["--extra-voices", dl]).returncode, 0)
        script, easy, log = self.repo(venv=False)
        r = self.run_script(script, ["--extra-voices", "--from", dl])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assert_all_extras(os.path.join(easy, "drop-in"))

    def test_t12_from_corrupt_nested_duplicate_falls_back_to_valid_flat(self):
        src = os.path.join(self.tmp, "src")
        self.put_core(src)
        self.put_extras(src, nested=False)
        self.write(os.path.join(src, EXTRA[0]), b"corrupt duplicate")
        script, easy, log = self.repo(venv=False)
        r = self.run_script(script, ["--extra-voices", "--from", src])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assert_file(os.path.join(easy, "drop-in", EXTRA[0]), "arijit")
        with open(os.path.join(src, EXTRA[0]), "rb") as fh:  # source never modified
            self.assertEqual(fh.read(), b"corrupt duplicate")

    def test_t12b_from_only_corrupt_copy_is_rejected_and_source_untouched(self):
        src = os.path.join(self.tmp, "src")
        self.put_core(src)
        self.put_extras(src, nested=True, skip=(EXTRA[0],))
        self.write(os.path.join(src, EXTRA[0]), b"corrupt only")
        script, easy, log = self.repo(venv=False)
        r = self.run_script(script, ["--extra-voices", "--from", src])
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertFalse(os.path.exists(os.path.join(easy, "drop-in", EXTRA[0])))
        self.assertIn("EXTRA FAILED:", r.stdout)
        with open(os.path.join(src, EXTRA[0]), "rb") as fh:
            self.assertEqual(fh.read(), b"corrupt only")
        self.assert_no_leftovers(os.path.join(easy, "drop-in"))

    def test_t13a_final_path_is_a_directory_obstruction_untouched(self):
        script, easy, log = self.repo()
        obst = os.path.join(easy, "drop-in", EXTRA[0])
        self.write(os.path.join(obst, "keep.txt"), b"keep")
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log}))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertTrue(os.path.isdir(obst))
        self.assertEqual(sorted(os.listdir(obst)), ["keep.txt"])
        with open(os.path.join(obst, "keep.txt"), "rb") as fh:
            self.assertEqual(fh.read(), b"keep")
        self.assertEqual(self.gets("arijit"), [], "an obstructed extra must not be downloaded")
        self.assertRegex(r.stdout, r"EXTRA FAILED:.*ArjitSingh\.zip")
        self.assertEqual(len(self.stub_calls(log)), 1)
        self.assert_file(os.path.join(easy, "drop-in", EXTRA[1]), "tpth")

    def test_t13b_parent_is_a_regular_file(self):
        script, easy, log = self.repo()
        blocker = os.path.join(easy, "drop-in", "extra-voices", "tamil-female")
        self.write(blocker, b"i am a file")
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log}))
        self.assertEqual(r.returncode, 1, r.stdout)
        with open(blocker, "rb") as fh:
            self.assertEqual(fh.read(), b"i am a file")
        self.assert_file(os.path.join(easy, "drop-in", EXTRA[0]), "arijit")
        self.assertEqual(len(self.stub_calls(log)), 1)
        self.assertEqual(r.stdout.count("EXTRA FAILED:"), 2)
        self.assertEqual(self.gets("tpth", "tindex"), [], "obstructed extras must not be downloaded")
        self.assertIn("tamil_female_v2.pth", r.stdout)

    def test_t14_stalled_extra_times_out_and_placement_still_runs(self):
        self.srv.routes["arijit"] = {"kind": "stall"}
        script, easy, log = self.repo()
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log, "VC_EXTRA_SPEED_TIME": "3"}))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertLess(r.elapsed, 45, "took %.1fs" % r.elapsed)
        self.assertEqual(self.srv.hits("arijit"), 2, "the stalled route must be tried twice before giving up")
        self.assertGreater(r.elapsed, 5, "both attempts must have waited for the stall timeout")
        for n in (1, 2):  # each attempt must have ended in curl's low-speed timeout (28), not another error
            self.assertIn("download problem (curl exit 28, attempt %d/2)" % n, r.stdout)
        self.assertRegex(r.stdout, r"EXTRA FAILED:.*ArjitSingh\.zip")
        self.assertEqual(len(self.stub_calls(log)), 1)
        self.assertFalse(os.path.exists(os.path.join(easy, "drop-in", EXTRA[0])))
        self.assert_no_leftovers(os.path.join(easy, "drop-in"))

    def test_t15_truncated_existing_extra_is_replaced(self):
        dest = os.path.join(self.tmp, "dl")
        self.write(os.path.join(dest, EXTRA[0]), b"short")
        r = self.run_script(self.plain(), ["--extra-voices", dest])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assert_file(os.path.join(dest, EXTRA[0]), "arijit")
        self.assertEqual(self.srv.hits("arijit"), 1)

    def test_t16_help_and_unknown_option(self):
        script = self.plain()
        for args in (["--help"], ["--extra-voices", "--help"], ["--help", "--extra-voices"], ["-h"]):
            r = self.run_script(script, args)
            self.assertEqual(r.returncode, 0, (args, r.stdout))
            self.assertIn("--extra-voices", r.stdout)
        r = self.run_script(script, ["--no-such-flag"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("unknown option", r.stdout)

    def test_t17_spaces_in_destination(self):
        dest = os.path.join(self.tmp, "my voices", "stage here")
        r = self.run_script(self.plain(), ["--extra-voices", dest])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assert_all_extras(dest)

    def test_t18_preexisting_part_symlink_cannot_clobber_a_core_file(self):
        self.srv.routes["arijit"] = {"kind": "ok", "body": b"wrong bytes, must not reach any file"}
        script, easy, log = self.repo()
        d = os.path.join(easy, "drop-in", "extra-voices", "arijit-singh")
        os.makedirs(d)
        link = os.path.join(d, "ArjitSingh.zip.part")
        os.symlink("../../hubert_base.pt", link)
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log}))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assert_file(os.path.join(easy, "drop-in", "hubert_base.pt"), "hubert")
        self.assertEqual(len(self.stub_calls(log)), 1)
        self.assertTrue(os.path.islink(link))
        self.assertEqual(os.readlink(link), "../../hubert_base.pt")
        self.assertEqual(self.srv.hits("arijit"), 2, "both attempts must reach the server (not rejected early)")
        for n in (1, 2):  # the wrong bytes were fetched into private staging and rejected by the SHA-256 check
            self.assertIn("downloaded file failed the check (attempt %d/2)" % n, r.stdout)
        self.assertRegex(r.stdout, r"EXTRA FAILED:.*ArjitSingh\.zip")
        self.assert_file(os.path.join(easy, "drop-in", EXTRA[1]), "tpth")
        self.assert_file(os.path.join(easy, "drop-in", EXTRA[2]), "tindex")

    def test_t19_truncated_first_response_second_attempt_starts_from_zero(self):
        self.srv.routes["arijit"] = {"kind": "trunc_once"}
        dest = os.path.join(self.tmp, "dl")
        r = self.run_script(self.plain(), ["--extra-voices", dest])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assert_file(os.path.join(dest, EXTRA[0]), "arijit")
        reqs = self.gets("arijit")
        self.assertEqual(len(reqs), 2, reqs)
        self.assertIsNone(reqs[1][1], "second attempt must not send a Range header")

    def test_t20_final_symlink_is_not_written_through(self):
        decoy = os.path.join(self.tmp, "decoy.bin")
        self.write(decoy, b"decoy")
        dest = os.path.join(self.tmp, "dl")
        os.makedirs(os.path.join(dest, "extra-voices", "arijit-singh"))
        link = os.path.join(dest, EXTRA[0])
        os.symlink(decoy, link)
        r = self.run_script(self.plain(), ["--extra-voices", dest])
        self.assertEqual(r.returncode, 1, r.stdout)
        with open(decoy, "rb") as fh:
            self.assertEqual(fh.read(), b"decoy")
        self.assertTrue(os.path.islink(link))
        self.assertEqual(os.readlink(link), decoy)
        self.assertEqual(self.gets("arijit"), [], "a symlinked final must not be downloaded")
        self.assertRegex(r.stdout, r"EXTRA FAILED:.*ArjitSingh\.zip")
        self.assert_file(os.path.join(dest, EXTRA[1]), "tpth")

    def test_t21_from_aliasing_the_staging_dir_never_modifies_the_source(self):
        script, easy, log = self.repo()
        drop = os.path.join(easy, "drop-in")
        self.put_core(drop)
        self.put_extras(drop, nested=True, skip=(EXTRA[0],))
        corrupt = os.path.join(drop, EXTRA[0])
        self.write(corrupt, b"corrupt original")
        alias = os.path.join(self.tmp, "alias-of-drop-in")
        os.symlink(drop, alias)
        r = self.run_script(script, ["--extra-voices", "--from", alias], env=self.env({"STUB_LOG": log}))
        self.assertEqual(r.returncode, 1, r.stdout)
        with open(corrupt, "rb") as fh:
            self.assertEqual(fh.read(), b"corrupt original")
        self.assertEqual(len(self.stub_calls(log)), 1)
        self.assertIn("Extra voices verified: 2/3", r.stdout)
        self.assertIn("EXTRA FAILED:", r.stdout)

    def test_t22a_symlinked_extra_voices_dir_is_rejected(self):
        ext = os.path.join(self.tmp, "outside")
        self.write(os.path.join(ext, "arijit-singh", "ArjitSingh.zip"), b"external wrong-hash file")
        script, easy, log = self.repo()
        os.makedirs(os.path.join(easy, "drop-in"))
        os.symlink(ext, os.path.join(easy, "drop-in", "extra-voices"))
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log}))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertEqual(self.gets("arijit", "tpth", "tindex"), [])
        self.assertEqual(sorted(os.listdir(ext)), ["arijit-singh"])
        self.assertEqual(os.listdir(os.path.join(ext, "arijit-singh")), ["ArjitSingh.zip"])
        with open(os.path.join(ext, "arijit-singh", "ArjitSingh.zip"), "rb") as fh:
            self.assertEqual(fh.read(), b"external wrong-hash file")
        self.assertEqual(r.stdout.count("EXTRA FAILED:"), 3)
        self.assertEqual(len(self.stub_calls(log)), 1)

    def test_t22b_symlinked_voice_subdir_is_rejected_others_still_fetched(self):
        ext = os.path.join(self.tmp, "outside2")
        self.write(os.path.join(ext, "tamil_female_v2.pth"), b"external wrong-hash file")
        script, easy, log = self.repo()
        base = os.path.join(easy, "drop-in", "extra-voices")
        os.makedirs(base)
        os.symlink(ext, os.path.join(base, "tamil-female"))
        r = self.run_script(script, ["--extra-voices"], env=self.env({"STUB_LOG": log}))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertEqual(self.gets("tpth", "tindex"), [])
        self.assertEqual(os.listdir(ext), ["tamil_female_v2.pth"])
        with open(os.path.join(ext, "tamil_female_v2.pth"), "rb") as fh:
            self.assertEqual(fh.read(), b"external wrong-hash file")
        self.assert_file(os.path.join(base, "arijit-singh", "ArjitSingh.zip"), "arijit")
        self.assertEqual(r.stdout.count("EXTRA FAILED:"), 2)
        self.assertEqual(len(self.stub_calls(log)), 1)

    # ---------------------------------------------------------------- real-pty helpers (T26 / T26b)
    def pty_spawn(self, argv, env, cwd):
        """Start argv on a real pty (stdin/stdout/stderr are a tty). The child leads its own session and group."""
        pid, fd = pty.fork()
        if pid == 0:  # child side: exec or _exit, never return into unittest
            try:
                os.chdir(cwd)
                os.execve(argv[0], argv, env)
            finally:
                os._exit(127)
        self.addCleanup(self.pty_reap, pid, fd)
        return pid, fd

    @staticmethod
    def pty_kill(pid):
        """SIGKILL the whole process group (child and anything it spawned), then reap the child."""
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass

    def pty_reap(self, pid, fd):
        self.pty_kill(pid)
        try:
            os.close(fd)
        except OSError:
            pass

    @staticmethod
    def pty_pump(fd, pid, seconds):
        """Drain the pty for up to `seconds` (an unread pty would block the child). Returns (output, wait status or None)."""
        out, status, eof, grace = [], None, False, None
        end = time.time() + seconds
        while time.time() < end:
            if status is None:
                done, st = os.waitpid(pid, os.WNOHANG)
                if done == pid:
                    status, grace = st, time.time() + 1.0  # 1 s to drain whatever the child wrote before exiting
            if status is not None and (eof or time.time() >= grace):
                break
            if eof:
                time.sleep(0.05)
                continue
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                try:
                    data = os.read(fd, 65536)
                except OSError:  # EIO once the child side of the pty has closed
                    data = b""
                if data:
                    out.append(data)
                else:
                    eof = True
        return b"".join(out).decode("utf-8", "replace"), status

    # ---------------------------------------------------------------- real-pty tests
    def test_T26_no_install_extra_voices_in_pty_never_pauses(self):
        script, easy, log = self.repo()
        env = self.env({"STUB_LOG": log})
        env.pop("VC_NO_PAUSE", None)  # set only by the explicit `env VC_NO_PAUSE=1` prefix below
        self.assertNotIn("VC_NO_PAUSE", env)
        argv = ["/usr/bin/env", "VC_NO_PAUSE=1", BASH, "get_models_standalone.sh", "--no-install", "--extra-voices"]
        pid, fd = self.pty_spawn(argv, env, easy)
        out, status = self.pty_pump(fd, pid, 20)
        if status is None:
            self.pty_kill(pid)
            self.fail("still running after 20 s (waiting for input?); output tail:\n" + out[-800:])
        self.assertTrue(os.WIFEXITED(status), out[-800:])
        self.assertEqual(os.WEXITSTATUS(status), 0, out[-1500:])
        self.assertNotIn("Press Enter", out)
        with self.assertRaises(ProcessLookupError, msg="process group still alive after exit"):
            os.killpg(pid, 0)
        drop = os.path.join(easy, "drop-in")
        for name in CORE:
            self.assertTrue(os.path.isfile(os.path.join(drop, name)), name)
        self.assert_all_extras(drop)
        self.assertIn("Extra voices verified: 3/3", out)
        self.assertIn("Not placed yet", out)
        self.assertNotIn("Placing the files", out)
        self.assertFalse(os.path.exists(log), "provision stub was invoked (placement must not run with --no-install)")

    def test_T26b_same_pty_run_without_no_pause_waits(self):
        script, easy, log = self.repo()
        env = self.env({"STUB_LOG": log})
        env.pop("VC_NO_PAUSE", None)
        self.assertNotIn("VC_NO_PAUSE", env)
        argv = ["/usr/bin/env", BASH, "get_models_standalone.sh", "--no-install", "--extra-voices"]
        pid, fd = self.pty_spawn(argv, env, easy)
        out, status = self.pty_pump(fd, pid, 6)
        if status is not None:
            self.fail("child exited within 6 s without VC_NO_PAUSE; output tail:\n" + out[-800:])
        self.assertIn("Press Enter to close this window", out)
        drop = os.path.join(easy, "drop-in")
        for name in CORE:
            self.assertTrue(os.path.isfile(os.path.join(drop, name)), name)
        self.assert_all_extras(drop)
        self.assertFalse(os.path.exists(log), "provision stub was invoked")
        self.pty_kill(pid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
