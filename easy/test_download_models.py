#!/usr/bin/env python3
"""Tests for easy/download_models.command (stdlib unittest only, python3 >= 3.8).

Nothing here touches the real internet, the real easy/drop-in/ or easy/data.
Every test:
  * serves the four model files from an in-process HTTP server on 127.0.0.1
    (ephemeral port) and points the script at it through the VC_URL_* overrides;
  * sets VC_DROP_IN_DIR to a temp dir, VC_SKIP_VALIDATE=1 (except the SHA-256 pin
    tests 20-25, which run with it UNSET against a copy of the script with the pins rewritten), VC_NO_PAUSE=1,
    runs with stdin from /dev/null, and strips proxy variables
    (NO_PROXY=127.0.0.1,localhost);
  * copies the script into a temp dir and runs that copy;
  * uses a 60 s timeout on every subprocess.

The script's size probe sends `Range: bytes=0-0` (one ranged GET per file) and
falls back to HEAD. Tests that count downloads therefore separate full GETs from
probes (see FakeServer.full_gets / probes).

Run:
  python3 -m unittest discover -s easy -p test_download_models.py -v
"""
import hashlib
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT_SRC = os.path.join(HERE, "download_models.command")
TIMEOUT = 60

NAMES = [
    "hubert_base.pt",
    "rmvpe_20231006.onnx",
    "tsukuyomi_v2_40k_e100_simple.onnx",
    "tsukuyomi-chan.png",
]
URL_ENV = [
    "VC_URL_HUBERT",
    "VC_URL_RMVPE",
    "VC_URL_MODEL",
    "VC_URL_ICON",
]
PNG_SIG = bytes.fromhex("89504e470d0a1a0a")
BIG = 1200000  # 1.2 MB random bytes per model file
PROBE_RANGE = "bytes=0-0"  # exactly what the script's size probe sends
PROXY_VARS = (
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
    "ALL_PROXY", "all_proxy", "no_proxy", "NO_PROXY",
)


def _make_bodies():
    bodies = {}
    for name in NAMES[:3]:
        bodies[name] = os.urandom(BIG)
    bodies[NAMES[3]] = PNG_SIG + os.urandom(4096)  # valid PNG signature, >= 100 bytes
    return bodies


BODIES = _make_bodies()
SHA = {name: hashlib.sha256(body).hexdigest() for name, body in BODIES.items()}


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def resume_offset(rng):
    """Offset N of a `Range: bytes=N-...` header; 0 for none, probes or junk."""
    if not rng or rng == PROBE_RANGE or not rng.startswith("bytes="):
        return 0
    try:
        return int(rng[len("bytes="):].split("-", 1)[0])
    except ValueError:
        return 0


class _Handler(BaseHTTPRequestHandler):
    """Route kinds: body (Range-capable), norange (ignores Range), chunked
    (HTTP/1.1, chunked, no Content-Length), 404, 407.
    Route options: lower (lowercase header names), claim_extra (Content-Range
    total is body length + claim_extra, i.e. a lying size probe)."""
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):  # keep test output quiet
        pass

    def do_GET(self):
        self._handle(send_body=True)

    def do_HEAD(self):
        self._handle(send_body=False)

    def send_response(self, code, message=None):
        # Record every status the fake sends (the 416 round trips are asserted from this log).
        srv = self.server
        with srv.lock:
            srv.statuses.append((self.path, self.headers.get("Range"), code))
        super().send_response(code, message)

    def _handle(self, send_body):
        srv = self.server
        rng = self.headers.get("Range")
        with srv.lock:
            srv.requests.append((self.path, rng, self.command))
        route = srv.routes.get(self.path)
        try:
            kind = route["kind"] if route else "404"
            if kind == "404":
                self._respond(404, b"<html>Not Found</html>", route, [], send_body)
            elif kind == "407":
                self._respond(407, b"<html>Proxy Authentication Required</html>", route,
                              [("Proxy-Authenticate", 'Basic realm="proxy"')], send_body)
            elif kind == "chunked":
                self._chunked(route, send_body)
            else:  # "body" and "norange"
                self._body(route, rng, send_body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away (e.g. the script was interrupted)

    def _hdrs(self, route, extra, length=None):
        out = list(extra)
        if length is not None:
            out.append(("Content-Length", str(length)))
        if route is not None and route.get("lower"):
            out = [(key.lower(), value) for key, value in out]
        return out

    def _respond(self, status, body, route, extra, send_body):
        self.send_response(status)
        for key, value in self._hdrs(route, extra, len(body)):
            self.send_header(key, value)
        self.end_headers()
        if send_body and body:
            self.wfile.write(body)

    def _chunked(self, route, send_body):
        self.protocol_version = "HTTP/1.1"
        self.send_response(200)
        for key, value in self._hdrs(route, [("Transfer-Encoding", "chunked"),
                                             ("Connection", "close")]):
            self.send_header(key, value)
        self.end_headers()
        if not send_body:
            return
        body = route["body"]
        for off in range(0, len(body), 65536):
            piece = body[off:off + 65536]
            self.wfile.write(b"%x\r\n" % len(piece) + piece + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _body(self, route, rng, send_body):
        body = route["body"]
        total = len(body)
        claim = total + route.get("claim_extra", 0)
        start, end, status = 0, total - 1, 200
        ranged = (route["kind"] == "body" and self.command == "GET"
                  and bool(rng) and rng.startswith("bytes="))
        if ranged:
            first, _, last = rng[len("bytes="):].partition("-")
            start = int(first) if first else 0
            if last:
                end = min(int(last), total - 1)
            if start >= total:
                # bare_416: no Content-Range; the optional body is sent on GET (curl --fail still prints " 416")
                extra416 = [] if route.get("bare_416") else [("Content-Range", "bytes */%d" % total)]
                self._respond(416, route.get("body_416") or b"", route, extra416, send_body)
                return
            status = 206
        payload = body[start:end + 1]
        extra = [("Accept-Ranges", "bytes")] if route["kind"] == "body" else []
        if status == 206:
            extra.append(("Content-Range", "bytes %d-%d/%d"
                          % (start, start + len(payload) - 1, claim)))
        self.send_response(status)
        for key, value in self._hdrs(route, extra, len(payload)):
            self.send_header(key, value)
        self.end_headers()
        if not send_body:
            return
        chunk = route.get("chunk") or max(len(payload), 1)
        delay = route.get("delay", 0)
        for off in range(0, len(payload), chunk):
            self.wfile.write(payload[off:off + chunk])
            self.wfile.flush()
            if delay:
                time.sleep(delay)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FakeServer(object):
    def __init__(self):
        self.httpd = _Server(("127.0.0.1", 0), _Handler)
        self.httpd.lock = threading.Lock()
        self.httpd.requests = []   # list of (path, Range header or None, method)
        self.httpd.routes = {}     # "/name" -> route dict
        self.httpd.statuses = []   # list of (path, Range header or None, status code) for every response
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever)
        self.thread.daemon = True
        self.thread.start()

    def route(self, name, kind, body=None, chunk=None, delay=0, lower=False, claim_extra=0,
              bare_416=False, body_416=None):
        entry = {"kind": kind, "body": body, "chunk": chunk, "delay": delay,
                 "lower": lower, "claim_extra": claim_extra, "bare_416": bare_416, "body_416": body_416}
        self.httpd.routes["/" + name] = entry

    def clear_requests(self):
        with self.httpd.lock:
            del self.httpd.requests[:]

    def requests(self):
        with self.httpd.lock:
            return list(self.httpd.requests)

    def statuses(self):
        with self.httpd.lock:
            return list(self.httpd.statuses)

    def gets_for(self, name):
        return [rng for path, rng, method in self.requests()
                if method == "GET" and path == "/" + name]

    def full_gets(self):
        """GETs that are real downloads (everything except the size probe)."""
        return [(path, rng) for path, rng, method in self.requests()
                if method == "GET" and rng != PROBE_RANGE]

    def probes(self):
        """The size probe requests: one ranged GET per file."""
        return [(path, rng) for path, rng, method in self.requests()
                if method == "GET" and rng == PROBE_RANGE]

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


def free_closed_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class DownloadModelsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vcdl-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.curl_home = os.path.join(self.tmp, "curlhome")
        self.tmpdir = os.path.join(self.tmp, "tmpdir")
        os.makedirs(self.curl_home)
        os.makedirs(self.tmpdir)
        self.script = self._copy_script(os.path.join(self.tmp, "scripts"))
        self.drop = os.path.join(self.tmp, "drop-in")
        self._procs = []
        self.addCleanup(self._reap_procs)
        self.srv = FakeServer()
        self.addCleanup(self.srv.stop)
        for name in NAMES:
            self.srv.route(name, "body", BODIES[name])
        # The script's curl stderr file comes from `mktemp -t vcdl`. On macOS that
        # ignores TMPDIR, so find the real directory and snapshot what exists now.
        self.sys_temp = self._sys_temp_dir()
        self.vcdl_before = self._vcdl_files()

    # ---- helpers -------------------------------------------------------

    def _copy_script(self, directory):
        os.makedirs(directory)
        dest = os.path.join(directory, "download_models.command")
        shutil.copy2(SCRIPT_SRC, dest)  # keeps the executable bit
        return dest

    def _reap_procs(self):
        for proc in self._procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                proc.wait()

    def _env(self, drop, port, skip_validate=True):
        env = {}
        for key, value in os.environ.items():
            if key.startswith("VC_") or key in PROXY_VARS:
                continue
            env[key] = value
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        env["CURL_HOME"] = self.curl_home
        env["TMPDIR"] = self.tmpdir
        if skip_validate:
            env["VC_SKIP_VALIDATE"] = "1"  # test-only flag: skips the SHA-256 pin checks
        env["VC_NO_PAUSE"] = "1"
        env["VC_DROP_IN_DIR"] = drop
        for name, env_key in zip(NAMES, URL_ENV):
            env[env_key] = "http://127.0.0.1:%d/%s" % (port, name)
        return env

    def _popen(self, drop=None, script=None, port=None, skip_validate=True):
        proc = subprocess.Popen(
            [script or self.script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=self._env(drop or self.drop, port or self.srv.port, skip_validate),
            cwd=self.tmp,
            start_new_session=True,  # own process group, like a terminal job
        )
        self._procs.append(proc)
        return proc

    def run_script(self, drop=None, script=None, port=None, skip_validate=True):
        proc = self._popen(drop, script, port, skip_validate)
        try:
            out, _ = proc.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            self.fail("download_models.command did not finish within %ds" % TIMEOUT)
        return proc.returncode, out.decode("utf-8", "replace")

    def final_path(self, name, drop=None):
        return os.path.join(drop or self.drop, name)

    def assert_final(self, name, drop=None):
        path = self.final_path(name, drop)
        self.assertTrue(os.path.isfile(path), "missing final file %s" % name)
        self.assertEqual(sha256_of(path), SHA[name], "sha256 mismatch for %s" % name)

    def assert_absent(self, name, drop=None):
        path = self.final_path(name, drop)
        self.assertFalse(os.path.exists(path), "unexpected file left: %s" % path)
        self.assertFalse(os.path.exists(path + ".part"), "unexpected .part left for %s" % name)

    def assert_no_part_files(self, drop=None):
        parts = [f for f in os.listdir(drop or self.drop) if f.endswith(".part")]
        self.assertEqual(parts, [], "stray .part files")

    def _sys_temp_dir(self):
        env = self._env(self.drop, self.srv.port)
        path = subprocess.check_output(["mktemp", "-t", "vcdl"], env=env,
                                       timeout=TIMEOUT).decode("utf-8").strip()
        os.remove(path)
        return os.path.dirname(path)

    def _vcdl_files(self):
        return set(f for f in os.listdir(self.sys_temp) if f.startswith("vcdl"))

    def assert_no_err_temp(self):
        new = self._vcdl_files() - self.vcdl_before
        self.assertEqual(sorted(new), [], "stray curl stderr temp files left by the script")

    def write_bytes(self, path, data):
        if not os.path.isdir(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))
        with open(path, "wb") as fh:
            fh.write(data)

    def curl_lines_for_port(self, port):
        ps = subprocess.run(["ps", "-o", "pid,ppid,command"],
                            stdout=subprocess.PIPE, universal_newlines=True, timeout=TIMEOUT)
        needle = "127.0.0.1:%d" % port
        return [line for line in ps.stdout.splitlines() if "curl" in line and needle in line]

    def interrupt_after_first_bytes(self):
        """Slow download, SIGINT to the whole process group after first bytes land."""
        for name in NAMES:
            self.srv.route(name, "body", BODIES[name], chunk=16384, delay=0.05)
        part = self.final_path(NAMES[0]) + ".part"
        proc = self._popen()
        deadline = time.time() + 30
        while not (os.path.exists(part) and os.path.getsize(part) >= 32768):
            if time.time() > deadline or proc.poll() is not None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                self.fail("no partial bytes arrived before the interrupt")
            time.sleep(0.05)
        os.killpg(proc.pid, signal.SIGINT)  # what Ctrl-C does to the foreground group
        try:
            out, _ = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            self.fail("script did not exit after SIGINT")
        return proc.returncode, out.decode("utf-8", "replace")

    # ---- tests ---------------------------------------------------------

    def test_00_bash_syntax_is_valid(self):
        result = subprocess.run(["bash", "-n", SCRIPT_SRC], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=TIMEOUT)
        self.assertEqual(result.returncode, 0, result.stdout.decode("utf-8", "replace"))

    @unittest.skipUnless(shutil.which("shellcheck"), "shellcheck is not installed")
    def test_00b_shellcheck_clean(self):
        result = subprocess.run(["shellcheck", SCRIPT_SRC], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=TIMEOUT)
        self.assertEqual(result.returncode, 0, result.stdout.decode("utf-8", "replace"))

    def test_01_happy_path_all_four_downloaded(self):
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        for name in NAMES:
            self.assert_final(name)
        self.assert_no_part_files()
        self.assertEqual(out.count("ok ("), 4, out)
        # Full downloads: exactly one non-probe GET per file.
        # Size probe: exactly one `Range: bytes=0-0` GET per file on top of that.
        self.assertEqual(sorted(p.lstrip("/") for p, _ in self.srv.full_gets()), sorted(NAMES))
        self.assertEqual(sorted(p.lstrip("/") for p, _ in self.srv.probes()), sorted(NAMES))
        self.assert_no_err_temp()

    def test_02_rerun_with_all_present_skips_and_sends_no_requests(self):
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        self.srv.clear_requests()
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("skipping"), 4, out)
        # Zero requests of any kind (GET, HEAD, probe) on a re-run with everything present.
        self.assertEqual(self.srv.requests(), [], "server received requests on a re-run")
        for name in NAMES:
            self.assert_final(name)

    def test_03_paths_with_spaces(self):
        drop = os.path.join(self.tmp, "vc dl test", "drop in")
        script = self._copy_script(os.path.join(self.tmp, "script dir with space"))
        rc, out = self.run_script(drop=drop, script=script)
        self.assertEqual(rc, 0, out)
        for name in NAMES:
            self.assert_final(name, drop=drop)
        self.assert_no_part_files(drop=drop)

    def test_04_http_404_for_one_file(self):
        self.srv.route(NAMES[0], "404")
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        for name in NAMES[1:]:
            self.assert_final(name)
        self.assert_absent(NAMES[0])
        self.assertIn(NAMES[0], out)
        self.assertIn("FAILED", out)
        self.assertIn("404", out)
        self.assertIn("could not be downloaded", out)
        self.assert_no_err_temp()

    def test_05_http_407_proxy_hint(self):
        self.srv.route(NAMES[0], "407")
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("407", out)
        self.assertIn("The network/proxy blocked this download", out)
        self.assert_absent(NAMES[0])
        for name in NAMES[1:]:
            self.assert_final(name)

    def test_06_truncated_existing_final_file_is_redownloaded(self):
        self.write_bytes(self.final_path(NAMES[0]), b"0123456789")  # 10 bytes
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        self.assertIn("existing file looks incomplete/corrupt, downloading again", out)
        for name in NAMES:
            self.assert_final(name)

    def test_07_wrong_content_too_small_is_rejected_and_removed(self):
        self.srv.route(NAMES[0], "body", b"x" * 50)
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("too small", out)
        self.assert_absent(NAMES[0])
        for name in NAMES[1:]:
            self.assert_final(name)

    def test_08_png_without_signature_is_rejected(self):
        self.srv.route(NAMES[3], "body", b"GIF89a" + os.urandom(300))  # >= 100 bytes, wrong magic
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("not valid", out)
        self.assert_absent(NAMES[3])
        for name in NAMES[:3]:
            self.assert_final(name)

    def test_09_resume_from_partial_part(self):
        head = BODIES[NAMES[0]][:512000]
        self.write_bytes(self.final_path(NAMES[0]) + ".part", head)
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        for name in NAMES:
            self.assert_final(name)
        self.assertIn("bytes=512000-", self.srv.gets_for(NAMES[0]))

    def test_10_stale_part_larger_than_whole_file(self):
        part = self.final_path(NAMES[0]) + ".part"
        self.write_bytes(part, BODIES[NAMES[0]] + b"JUNK" * 250)  # 1000 bytes too long
        rc, out = self.run_script()
        final = self.final_path(NAMES[0])
        # Recovery is required (a clean failure is no longer acceptable for this scenario): the script must
        # notice the oversized .part, restart the download from the start, and end with the real file.
        self.assertEqual(rc, 0, "stale oversized .part must be recovered, not fail:\n" + out)
        self.assertTrue("stale partial file" in out or "size mismatch" in out,
                        "no restart message for the oversized .part:\n" + out)
        self.assertEqual(sha256_of(final), SHA[NAMES[0]],
                         "BUG: stale oversize .part was not replaced by the real file")
        self.assert_resume_416_then_restart(NAMES[0], len(BODIES[NAMES[0]]) + 1000)
        for name in NAMES[1:]:
            self.assert_final(name)

    def test_10b_bare_416_without_content_range_restarts(self):
        # A 416 with a body and no Content-Range. curl exits 0 on it (no --fail error), so the script's own
        # size check restarts the file ("size mismatch") instead of the 416 branch. Either restart is correct;
        # the 416 round trip and the restart GET are asserted below, so the server really did answer 416.
        self.srv.route(NAMES[0], "body", BODIES[NAMES[0]], bare_416=True,
                       body_416=b"<html>Range Not Satisfiable</html>")
        self.write_bytes(self.final_path(NAMES[0]) + ".part", BODIES[NAMES[0]] + b"JUNK" * 250)
        rc, out = self.run_script()
        self.assertEqual(rc, 0, "bare 416 on a stale .part must be recovered, not fail:\n" + out)
        self.assertTrue("stale partial file" in out or "size mismatch" in out,
                        "no restart message for the bare 416:\n" + out)
        self.assertEqual(sha256_of(self.final_path(NAMES[0])), SHA[NAMES[0]],
                         "BUG: bare-416 restart did not produce the exact file")
        self.assert_resume_416_then_restart(NAMES[0], len(BODIES[NAMES[0]]) + 1000)
        for name in NAMES[1:]:
            self.assert_final(name)

    def assert_resume_416_then_restart(self, name, stale_len):
        """Precondition: the resume request for the oversized .part was answered 416. Then the script restarted
        with a plain GET (no Range) for the same file."""
        statuses = self.srv.statuses()
        resume = [st for st in statuses if st[0] == "/" + name and st[1] == "bytes=%d-" % stale_len]
        self.assertTrue(resume, "precondition: no resume request at offset %d was sent: %r" % (stale_len, statuses))
        self.assertIn(416, [code for _, _, code in resume], "the resume request was not answered 416: %r" % resume)
        self.assertIn(("/" + name, None), self.srv.full_gets(), "no full restart GET (no Range) after the 416")

    def test_11_server_unreachable_fails_fast_and_cleanly(self):
        port = free_closed_port()
        started = time.time()
        rc, out = self.run_script(port=port)
        elapsed = time.time() - started
        self.assertEqual(rc, 1, out)
        self.assertLess(elapsed, 60, "took %.1fs" % elapsed)
        self.assertIn("could not be downloaded", out)
        self.assertEqual(os.listdir(self.drop), [], "stray files after unreachable server")
        self.assert_no_err_temp()

    def test_12_dest_dir_cannot_be_created(self):
        rc, out = self.run_script(drop="/dev/null/x")
        self.assertEqual(rc, 1, out)
        self.assertIn("ERROR", out)
        self.assertIn("Cannot create", out)

    def test_13_interrupt_then_resume_to_completion(self):
        rc, out = self.interrupt_after_first_bytes()
        part = self.final_path(NAMES[0]) + ".part"
        self.assertNotEqual(rc, 0, out)
        self.assertTrue(os.path.exists(part), "no .part after interrupt")
        self.assertGreater(os.path.getsize(part), 0)
        self.assertFalse(os.path.exists(self.final_path(NAMES[0])), "final file after interrupt")
        self.assertEqual(self.curl_lines_for_port(self.srv.port), [],
                         "curl child still running after the script exited")

        for name in NAMES:
            self.srv.route(name, "body", BODIES[name])  # full speed for the re-run
        self.srv.clear_requests()
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        for name in NAMES:
            self.assert_final(name)
        resumed = [r for r in self.srv.gets_for(NAMES[0]) if resume_offset(r) > 0]
        self.assertTrue(resumed, "re-run did not resume from the .part")

    def test_14_interrupt_leaves_no_curl_stderr_temp_file(self):
        rc, _ = self.interrupt_after_first_bytes()
        self.assertNotEqual(rc, 0)
        self.assert_no_err_temp()

    # ---- session 6c: owner changes (range-less server, chunked, lying probe, casing)

    def test_15_server_ignores_range_part_is_not_appended_to(self):
        # No Range support at all: always 200 + full body, even for a resume request.
        for name in NAMES:
            self.srv.route(name, "norange", BODIES[name])
        self.write_bytes(self.final_path(NAMES[0]) + ".part", BODIES[NAMES[0]][:512000])
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        for name in NAMES:
            self.assert_final(name)  # byte-identical: the full body was not appended to the old part
        self.assert_no_part_files()
        self.assertIn("bytes=512000-", self.srv.gets_for(NAMES[0]), "script did not try to resume")
        # Appending the full body to the old .part would only be caught by the size probe
        # afterwards (and then re-downloaded), so the sha256 alone cannot prove "no append".
        self.assertNotIn("size mismatch", out, "BUG: full body appended to the old .part\n" + out)

    def test_16_chunked_http11_without_length_still_succeeds(self):
        # No Content-Length, no Content-Range, no HEAD length: size is unknown, no mismatch check.
        for name in NAMES:
            self.srv.route(name, "chunked", BODIES[name])
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        for name in NAMES:
            self.assert_final(name)
        self.assert_no_part_files()

    def test_17_size_probe_disagrees_after_redownload_is_reported(self):
        # The probe claims 500 bytes more than the real body, even after a fresh download.
        self.srv.route(NAMES[0], "body", BODIES[NAMES[0]], claim_extra=500)
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("server reports", out)
        self.assert_absent(NAMES[0])
        for name in NAMES[1:]:
            self.assert_final(name)

    def test_18_header_casing_lowercase_honest_total_succeeds(self):
        for name in NAMES:
            self.srv.route(name, "body", BODIES[name], lower=True)
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        for name in NAMES:
            self.assert_final(name)

    def test_19_header_casing_lowercase_lying_total_is_detected(self):
        # Only detected if the probe reads the lowercase `content-range` header.
        self.srv.route(NAMES[0], "body", BODIES[NAMES[0]], lower=True, claim_extra=500)
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("server reports", out)
        self.assert_absent(NAMES[0])
        for name in NAMES[1:]:
            self.assert_final(name)


    # ---- SHA-256 pins (VC_SKIP_VALIDATE UNSET; a copy of the script with its SHAS block rewritten) ----

    def good_pins(self):
        # The fixture bodies' real hashes; the PNG icon has no pin (index 3), exactly as in the script.
        return [SHA[NAMES[0]], SHA[NAMES[1]], SHA[NAMES[2]], ""]

    def pinned_script(self, pins):
        """Copy download_models.command, replacing only its SHAS=( ... ) block with `pins`."""
        directory = tempfile.mkdtemp(prefix="pins-", dir=self.tmp)
        dest = os.path.join(directory, "download_models.command")
        with open(SCRIPT_SRC, "r", encoding="utf-8") as fh:
            text = fh.read()
        block = "SHAS=(\n" + "".join('  "%s"\n' % pin for pin in pins) + ")"
        new_text, count = re.subn(r'SHAS=\(\n(?:  "[^"\n]*"\n)+\)', lambda _m: block, text, count=1)
        self.assertEqual(count, 1, "SHAS block not found in download_models.command")
        for pin in pins:
            self.assertIn('"%s"' % pin, new_text, "pin not written into the script copy")
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(new_text)
        os.chmod(dest, 0o755)
        return dest

    def test_20_matching_pins_install_all_four_with_exact_bytes(self):
        script = self.pinned_script(self.good_pins())
        rc, out = self.run_script(script=script, skip_validate=False)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("checksum mismatch", out)
        self.assertEqual(out.count("ok ("), 4, out)
        for name in NAMES:
            self.assert_final(name)  # sha256 of the installed bytes equals the fixture hash
        self.assert_no_part_files()

    def test_21_wrong_pin_for_hubert_rejects_only_that_file(self):
        pins = self.good_pins()
        pins[0] = "0" * 64  # well-formed but wrong
        rc, out = self.run_script(script=self.pinned_script(pins), skip_validate=False)
        self.assertEqual(rc, 1, out)
        self.assertIn("checksum mismatch for %s" % NAMES[0], out)  # the message names the file
        self.assertIn("does not match its SHA-256 checksum; the partial file was deleted", out)
        self.assertIn("1 file(s) could not be downloaded", out)
        self.assertIn(NAMES[0], [p.lstrip("/") for p, _ in self.srv.full_gets()],
                      "precondition: hubert was downloaded before the pin check")
        self.assert_absent(NAMES[0])  # neither the target nor the .part is left behind
        for name in NAMES[1:]:
            self.assert_final(name)  # the other files are handled as before
        self.assert_no_part_files()

    def test_22_missing_pin_for_non_png_fails_before_promotion(self):
        for index in (0, 1, 2):
            with self.subTest(name=NAMES[index]):
                drop = os.path.join(self.tmp, "drop-nopin-%d" % index)
                pins = self.good_pins()
                pins[index] = ""
                rc, out = self.run_script(drop=drop, script=self.pinned_script(pins), skip_validate=False)
                self.assertEqual(rc, 1, out)
                self.assertIn("no SHA-256 pin for %s; refusing to use it" % NAMES[index], out)
                # The other three files (including the unpinned PNG, which is allowed) still install.
                self.assertEqual(out.count("ok ("), 3, out)
                self.assert_absent(NAMES[index], drop=drop)  # never promoted, .part deleted
                for other in NAMES:
                    if other != NAMES[index]:
                        self.assert_final(other, drop=drop)
                self.assert_no_part_files(drop=drop)

    def test_23_empty_pin_for_png_is_allowed_and_installed(self):
        pins = self.good_pins()
        pins[3] = ""  # explicit: the icon has no pin on purpose
        rc, out = self.run_script(script=self.pinned_script(pins), skip_validate=False)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("no SHA-256 pin", out)
        self.assertIn("ok (", out)
        for name in NAMES:
            self.assert_final(name)

    def test_24_existing_file_with_wrong_hash_is_reported_and_never_deleted(self):
        target = self.final_path(NAMES[0])
        wrong = os.urandom(BIG)  # right size and kind (>= MINBYTES), wrong content
        self.assertNotEqual(hashlib.sha256(wrong).hexdigest(), SHA[NAMES[0]])
        self.write_bytes(target, wrong)
        rc, out = self.run_script(script=self.pinned_script(self.good_pins()), skip_validate=False)
        self.assertEqual(rc, 1, out)
        self.assertIn("%s: the existing file does not match its SHA-256 checksum. Delete %s and run this script again"
                      % (NAMES[0], target), out)
        self.assertTrue(os.path.isfile(target), "the script deleted the existing file")
        with open(target, "rb") as fh:
            self.assertEqual(fh.read(), wrong, "the existing file's bytes changed")
        self.assertFalse(os.path.exists(target + ".part"), "a .part was created for a file that was not fetched")
        self.assertNotIn(NAMES[0], [p.lstrip("/") for p, _ in self.srv.full_gets()],
                         "the wrong-hash file was downloaded again without being deleted first")
        for name in NAMES[1:]:
            self.assert_final(name)

    def test_25_skip_validate_flag_ignores_a_wrong_pin(self):
        pins = self.good_pins()
        pins[1] = "f" * 64  # wrong pin for rmvpe
        script = self.pinned_script(pins)
        drop_checked = os.path.join(self.tmp, "drop-checked")
        rc, out = self.run_script(drop=drop_checked, script=script, skip_validate=False)
        self.assertEqual(rc, 1, "precondition: with checks on, the wrong pin must fail: " + out)
        self.assertIn("checksum mismatch for %s" % NAMES[1], out)
        # Test-only flag: VC_SKIP_VALIDATE=1 skips the pin check, so the same wrong pin is ignored.
        drop_skipped = os.path.join(self.tmp, "drop-skipped")
        rc, out = self.run_script(drop=drop_skipped, script=script)  # default: VC_SKIP_VALIDATE=1
        self.assertEqual(rc, 0, out)
        self.assertNotIn("checksum mismatch", out)
        for name in NAMES:
            self.assert_final(name, drop=drop_skipped)


if __name__ == "__main__":
    unittest.main()
