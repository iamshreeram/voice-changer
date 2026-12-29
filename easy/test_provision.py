"""Tests for easy/provision.py: offline ingestion of easy/drop-in, named failures, the download deadline and
the redirect cap. Only local sockets are used; nothing reaches the internet and no model is loaded.

Run: python3 -m unittest discover -s easy -p "test_provision.py" -v
"""
import contextlib
import hashlib
import http.server
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import provision  # noqa: E402
from provision import Cancelled, DownloadTimeout, ProvisionError  # noqa: E402
import selfcheck  # noqa: E402

MODEL_URL = "https://huggingface.co/x/y/Tsukuyomi-chan_o.onnx"
ICON_URL = "https://huggingface.co/x/y/icon.png"


def fake_validate(kind, path):
    """Stands in for the real loaders (torch / onnxruntime / PNG): corrupt test files start with BAD."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data.startswith(b"BAD"):
        raise ValueError("corrupt test file")
    if kind == "json":
        json.loads(data.decode("utf-8"))
    if kind == "png" and not data.startswith(provision.PNG_SIGNATURE):
        raise ValueError("not a PNG")


def fake_build_slot_params(staging_root, entry, model_name, icon_name):
    """Stands in for the server-side params.json writer (it imports torch)."""
    slot_dir = os.path.join(staging_root, str(provision.SLOT_INDEX))
    os.makedirs(slot_dir, exist_ok=True)
    with open(os.path.join(slot_dir, "params.json"), "w", encoding="utf-8") as handle:
        json.dump({"sampleId": entry["id"], "modelFile": model_name, "iconFile": icon_name}, handle)


def catalog_bytes():
    entry = {"id": provision.SAMPLE_ID, "modelUrl": MODEL_URL, "icon": ICON_URL}
    return json.dumps({"samples": [entry]}).encode("utf-8")


class ProvisionCase(unittest.TestCase):
    """Points provision at a temporary data and drop-in directory with fake loaders."""

    def setUp(self):
        root = tempfile.mkdtemp(prefix="provision-test-")
        self.addCleanup(shutil.rmtree, root, True)
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)  # run() changes into the data directory
        self.data = os.path.join(root, "data")
        self.drop = os.path.join(root, "drop-in")
        os.makedirs(self.drop)
        patches = [
            mock.patch.object(provision, "DATA_DIR", self.data),
            mock.patch.object(provision, "DROP_IN_DIR", self.drop),
            mock.patch.object(provision, "MANIFEST_PATH", os.path.join(self.data, "manifest.json")),
            mock.patch.object(provision, "validate", fake_validate),
            mock.patch.object(provision, "PINNED", dict(FIXTURE_PINS)),
            mock.patch.object(provision, "build_slot_params", fake_build_slot_params),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def drop_file(self, name, content):
        with open(os.path.join(self.drop, name), "wb") as handle:
            handle.write(content)

    def drop_all_valid(self):
        for url in provision.CATALOG_URLS:
            self.drop_file(os.path.basename(url), catalog_bytes())
        self.drop_file(os.path.basename(provision.HUBERT_URL), b"VALID hubert")
        self.drop_file("rmvpe.onnx", b"VALID rmvpe")  # the accepted alias of rmvpe_20231006.onnx
        self.drop_file("Tsukuyomi-chan_o.onnx", b"VALID model")
        self.drop_file("icon.png", provision.PNG_SIGNATURE + b"icon")

    def installed(self, relpath):
        return os.path.join(self.data, relpath)


class OfflineProvisionTests(ProvisionCase):
    def setUp(self):
        super().setUp()
        # --offline must never reach the network: any call here fails the test.
        self.network = mock.Mock(side_effect=AssertionError("network used in --offline mode"))
        for target in (mock.patch.object(provision.requests, "get", self.network),
                       mock.patch.object(provision, "fetch_to_part", self.network)):
            target.start()
            self.addCleanup(target.stop)

    def run_quiet(self, offline=True):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return provision.run(offline=offline)

    def test_fresh_offline_ingest_exits_10_then_clean_rerun_exits_0(self):
        self.drop_all_valid()
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        self.assertEqual(self.run_quiet(), provision.EXIT_OK)
        with open(self.installed("pretrain/hubert_base.pt"), "rb") as handle:
            self.assertEqual(handle.read(), b"VALID hubert")
        self.assertTrue(os.path.isfile(self.installed("model_dir/0/params.json")))
        self.network.assert_not_called()

    def test_corrupt_drop_in_is_named_left_untouched_and_not_installed(self):
        self.drop_all_valid()
        self.drop_file("hubert_base.pt", b"BAD hubert")
        with self.assertRaises(ProvisionError) as ctx:
            self.run_quiet()
        message = str(ctx.exception)
        self.assertIn("hubert_base.pt", message)
        self.assertIn("left untouched", message)
        self.assertFalse(os.path.exists(self.installed("pretrain/hubert_base.pt")))
        self.assertTrue(os.path.exists(os.path.join(self.drop, "hubert_base.pt")))  # drop-in never deleted
        self.assertTrue(os.path.isfile(self.installed("model_dir/0/params.json")))  # the rest still ingested
        self.network.assert_not_called()

    def test_missing_drop_ins_are_named_and_nothing_is_downloaded(self):
        with self.assertRaises(ProvisionError) as ctx:
            self.run_quiet()
        message = str(ctx.exception)
        for name in ("hubert_base.pt", "rmvpe_20231006.onnx", "samples_0004_o.json"):
            self.assertIn(name, message)
        self.assertIn("Download these file(s)", message)
        self.network.assert_not_called()

    def test_offline_slot_names_only_the_missing_model(self):
        self.drop_all_valid()
        os.remove(os.path.join(self.drop, "Tsukuyomi-chan_o.onnx"))
        with self.assertRaises(ProvisionError) as ctx:
            self.run_quiet()
        message = str(ctx.exception)
        self.assertIn("no local file for: Tsukuyomi-chan_o.onnx", message)
        self.assertNotIn("hubert_base.pt", message)
        self.assertTrue(os.path.isfile(self.installed("pretrain/hubert_base.pt")))
        self.network.assert_not_called()

    def test_offline_corrupt_installed_icon_without_drop_in_is_named(self):
        self.drop_all_valid()
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        os.remove(os.path.join(self.drop, "icon.png"))
        with open(self.installed("model_dir/0/icon.png"), "wb") as handle:
            handle.write(b"BAD icon, different size")
        with self.assertRaises(ProvisionError) as ctx:
            self.run_quiet()
        self.assertIn("no local file for: icon.png", str(ctx.exception))
        self.network.assert_not_called()

    def test_main_returns_failure_code_and_names_the_file(self):
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            code = provision.main(["--offline"])
        self.assertEqual(code, provision.EXIT_FAIL)
        self.assertIn("hubert_base.pt", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.network.assert_not_called()


class StallServer(object):
    """Accepts connections; mode 'stall' never answers, mode 'trickle' sends headers and then 1 byte / 0.2 s."""

    def __init__(self, mode):
        self.mode = mode
        self.stop_event = threading.Event()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.listener.settimeout(0.2)
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def url(self):
        return "http://127.0.0.1:%d/file.bin" % self.port

    def _accept(self):
        while not self.stop_event.is_set():
            try:
                conn, _addr = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            conn.recv(65536)
            if self.mode == "trickle":
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n")
                while not self.stop_event.is_set():
                    conn.sendall(b"x")
                    self.stop_event.wait(0.2)
            else:
                self.stop_event.wait()
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self.stop_event.set()
        self.listener.close()


class HopHandler(http.server.BaseHTTPRequestHandler):
    """/hop/N redirects to /hop/N+1 until N reaches server.hops, then serves 4 bytes."""

    def do_GET(self):
        number = int(self.path.rsplit("/", 1)[1])
        if number < self.server.hops:
            self.send_response(302)
            self.send_header("Location", "/hop/%d" % (number + 1))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", "4")
        self.end_headers()
        self.wfile.write(b"DATA")

    def log_message(self, *args):
        pass


class DeadlineTests(ProvisionCase):
    def setUp(self):
        super().setUp()
        # Local test servers must not be routed through a proxy.
        for patcher in (mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost",
                                                     "no_proxy": "127.0.0.1,localhost"}),):
            patcher.start()
            self.addCleanup(patcher.stop)

    def serve(self, mode):
        server = StallServer(mode)
        self.addCleanup(server.close)
        return server

    def test_stalled_headers_hit_the_deadline(self):
        server = self.serve("stall")
        dest = self.installed("pretrain/stalled.bin")
        started = time.monotonic()
        with self.assertRaises(DownloadTimeout) as ctx:
            provision.fetch_to_part(server.url(), dest, 1.5)
        self.assertLess(time.monotonic() - started, 6.0)
        self.assertIn("timed out", str(ctx.exception))
        self.assertIn("drop-in", str(ctx.exception))
        self.assertFalse(os.path.exists(dest))

    def test_trickling_body_is_cut_off_at_the_deadline(self):
        server = self.serve("trickle")
        dest = self.installed("pretrain/trickle.bin")
        started = time.monotonic()
        with self.assertRaises(DownloadTimeout):
            provision.fetch_to_part(server.url(), dest, 1.5)
        self.assertLess(time.monotonic() - started, 6.0)

    def test_publish_shares_one_budget_across_retries(self):
        server = self.serve("stall")
        started = time.monotonic()
        with self.assertRaises(ProvisionError) as ctx:
            provision.publish(server.url(), "pretrain/retry.bin", "torch", {}, 1.0)
        elapsed = time.monotonic() - started
        # two attempts with a fresh budget each would take about 2 s; one shared budget takes about 1 s
        self.assertLess(elapsed, 1.9, "the retry got a fresh deadline (elapsed %.2f s)" % elapsed)
        self.assertIn("timed out", str(ctx.exception))

    def test_five_redirects_are_followed(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HopHandler)
        server.hops = 5
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        dest = self.installed("pretrain/hops5.bin")
        part = provision.fetch_to_part("http://127.0.0.1:%d/hop/0" % server.server_address[1], dest, 10)
        with open(part, "rb") as handle:
            self.assertEqual(handle.read(), b"DATA")

    def test_sixth_redirect_is_refused(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HopHandler)
        server.hops = 6
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        dest = self.installed("pretrain/hops6.bin")
        with self.assertRaises(ProvisionError) as ctx:
            provision.fetch_to_part("http://127.0.0.1:%d/hop/0" % server.server_address[1], dest, 10)
        self.assertIn("redirects", str(ctx.exception))
        self.assertNotIn("timed out", str(ctx.exception))


# ---------------------------------------------------------------- pinned checksums (S1) and wall-clock deadline (P1)


def pin_for(content):
    return (len(content), hashlib.sha256(content).hexdigest())


# Pins for the fixture bytes the fake loaders accept. ProvisionCase patches provision.PINNED with these.
FIXTURE_PINS = {
    "hubert_base.pt": pin_for(b"VALID hubert"),
    "rmvpe_20231006.onnx": pin_for(b"VALID rmvpe"),
    "Tsukuyomi-chan_o.onnx": pin_for(b"VALID model"),
}


class ScriptedServer(object):
    """A raw TCP server on 127.0.0.1. script(conn, stop) runs once per connection."""

    def __init__(self, script):
        self.script = script
        self.stop_event = threading.Event()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.listener.settimeout(0.2)
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def url(self, name="file.bin"):
        return "http://127.0.0.1:%d/%s" % (self.port, name)

    def _accept(self):
        while not self.stop_event.is_set():
            try:
                conn, _addr = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            conn.recv(65536)
            self.script(conn, self.stop_event)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self.stop_event.set()
        self.listener.close()


def trickle_headers(conn, stop):
    """A status line, then one header line every 0.2 s and never a blank line: the headers never complete."""
    conn.sendall(b"HTTP/1.1 200 OK\r\n")
    while not stop.is_set():
        conn.sendall(b"X-Pad: x\r\n")
        stop.wait(0.2)


def stall_after_headers(conn, stop):
    """Headers complete at once; the body stops after 10 of the promised 100000 bytes."""
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n" + b"x" * 10)
    stop.wait()


SLOW_BODY = b"VALID slow body 0123456789abcdefghijklmn"  # 40 bytes


def slow_finish(conn, stop):
    """Headers at once, then the body in 4-byte pieces 0.1 s apart: about 1 s in total."""
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(SLOW_BODY))
    for start in range(0, len(SLOW_BODY), 4):
        conn.sendall(SLOW_BODY[start:start + 4])
        stop.wait(0.1)


class WallClockDeadlineTests(ProvisionCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def serve(self, script):
        server = ScriptedServer(script)
        self.addCleanup(server.close)
        return server

    def assert_cut_off(self, script, name, elapsed_limit):
        server = self.serve(script)
        dest = self.installed("pretrain/" + name)
        started = time.monotonic()
        with self.assertRaises(DownloadTimeout) as ctx:
            provision.fetch_to_part(server.url(name), dest, 1.5)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, elapsed_limit, "the transfer outlived its deadline (%.2f s)" % elapsed)
        self.assertIn("timed out", str(ctx.exception))
        self.assertFalse(os.path.exists(dest))
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_trickling_headers_cannot_keep_the_request_alive(self):
        self.assert_cut_off(trickle_headers, "trickle-headers.bin", 3.5)

    def test_body_stall_after_fast_headers_is_cut_at_the_deadline(self):
        self.assert_cut_off(stall_after_headers, "stall-body.bin", 3.5)

    def test_slow_download_inside_the_deadline_is_published(self):
        server = self.serve(slow_finish)
        with mock.patch.dict(provision.PINNED, {"slow.bin": pin_for(SLOW_BODY)}):
            provision.publish(server.url("slow.bin"), "pretrain/slow.bin", "torch", {}, 5.0)
        with open(self.installed("pretrain/slow.bin"), "rb") as handle:
            self.assertEqual(handle.read(), SLOW_BODY)
        self.assertFalse(os.path.exists(self.installed("pretrain/slow.bin.part")))

    def test_late_worker_cannot_write_or_publish(self):
        dest = self.installed("pretrain/late.bin")
        go = threading.Event()
        finished = threading.Event()
        seen = {}

        def late_downloader(url, writer, budget, holder):
            try:
                writer.open()
                writer.write(b"EARLY")
                go.wait(10)  # the supervisor gives up at its 0.2 s deadline before this returns
                try:
                    writer.write(b"LATE")
                    seen["late_write"] = "written"
                except Cancelled:
                    seen["late_write"] = "refused"
                seen["finish"] = writer.finish()
            finally:
                finished.set()

        with self.assertRaises(DownloadTimeout):
            provision.fetch_to_part("http://127.0.0.1:9/late.bin", dest, 0.2, downloader=late_downloader)
        go.set()
        self.assertTrue(finished.wait(10))
        self.assertEqual(seen.get("late_write"), "refused")
        self.assertIs(seen.get("finish"), False)
        self.assertFalse(os.path.exists(dest))
        self.assertFalse(os.path.exists(dest + ".part"))


class PinTests(ProvisionCase):
    """The pin is checked before any loader runs. The loader stand-in (validate) is a Mock here."""

    def setUp(self):
        super().setUp()
        self.loader = mock.Mock()
        patcher = mock.patch.object(provision, "validate", self.loader)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, relpath, content):
        path = self.installed(relpath)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(content)
        return path

    def test_absent_pin_never_invokes_the_loader(self):
        path = self.write("pretrain/hubert_base.pt", b"VALID hubert")
        with mock.patch.dict(provision.PINNED, {}, clear=True):
            with self.assertRaises(provision.PinError) as ctx:
                provision.checked_validate("torch", path, "hubert_base.pt")
        self.assertIn("no pinned SHA-256", str(ctx.exception))
        self.loader.assert_not_called()

    def test_flipped_byte_of_the_same_size_never_invokes_the_loader(self):
        path = self.write("pretrain/hubert_base.pt", b"VALID Hubert")  # same size, one byte changed
        with self.assertRaises(provision.PinError) as ctx:
            provision.checked_validate("torch", path, "hubert_base.pt")
        message = str(ctx.exception)
        self.assertIn("hubert_base.pt", message)
        self.assertIn(FIXTURE_PINS["hubert_base.pt"][1][:12], message)
        self.assertIn(provision.sha256_of(path)[:12], message)
        self.assertIn("delete it and download again", message)
        self.loader.assert_not_called()

    def test_wrong_size_never_invokes_the_loader(self):
        path = self.write("pretrain/hubert_base.pt", b"VALID hubert and more")
        with self.assertRaises(provision.PinError) as ctx:
            provision.checked_validate("torch", path, "hubert_base.pt")
        self.assertIn("bytes", str(ctx.exception))
        self.loader.assert_not_called()

    def test_correct_bytes_invoke_the_loader(self):
        path = self.write("pretrain/hubert_base.pt", b"VALID hubert")
        provision.checked_validate("torch", path, "hubert_base.pt")
        self.loader.assert_called_once_with("torch", path)

    def test_warm_install_with_altered_bytes_is_never_loaded(self):
        self.drop_all_valid()
        self.assertEqual(provision.run(offline=True), provision.EXIT_CHANGED)
        hubert = self.installed("pretrain/hubert_base.pt")
        with open(hubert, "r+b") as handle:
            handle.seek(6)
            handle.write(b"H")  # "VALID hubert" -> "VALID Hubert": same size
        recorded_mtime = provision.load_manifest()["pretrain/hubert_base.pt"]["mtime"]
        os.utime(hubert, (recorded_mtime, recorded_mtime))  # the warm check sees size and mtime unchanged
        os.remove(os.path.join(self.drop, "hubert_base.pt"))  # no drop-in to fall back on
        self.loader.reset_mock()
        with self.assertRaises(ProvisionError) as ctx:
            provision.run(offline=True)
        self.assertIn("hubert_base.pt", str(ctx.exception))
        loaded = [call[0][1] for call in self.loader.call_args_list]
        self.assertNotIn(hubert, loaded)

    def test_bad_drop_in_is_never_copied_or_loaded(self):
        self.drop_all_valid()
        self.drop_file("hubert_base.pt", b"VALID Hubert")  # same size as the pinned file, one byte changed
        drop_hubert = os.path.join(self.drop, "hubert_base.pt")
        with mock.patch.object(provision.shutil, "copyfile", wraps=shutil.copyfile) as copyfile:
            with self.assertRaises(ProvisionError) as ctx:
                provision.run(offline=True)
        copied_sources = [call[0][0] for call in copyfile.call_args_list]
        self.assertNotIn(drop_hubert, copied_sources)
        loaded = [call[0][1] for call in self.loader.call_args_list]
        self.assertNotIn(self.installed("pretrain/hubert_base.pt"), loaded)
        self.assertFalse(os.path.exists(self.installed("pretrain/hubert_base.pt")))
        self.assertFalse(os.path.exists(self.installed("pretrain/hubert_base.pt.part")))
        self.assertIn("checksum", str(ctx.exception))
        self.assertTrue(os.path.exists(drop_hubert))  # a drop-in that fails its pin is never deleted


class SelfcheckPinGateTests(ProvisionCase):
    def test_selfcheck_refuses_hubert_before_torch_is_touched(self):
        path = self.installed("pretrain/hubert_base.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"VALID hubert")
        torch_stub = mock.Mock(name="torch")
        with mock.patch.object(selfcheck, "DATA_DIR", self.data), \
                mock.patch.dict(provision.PINNED, {}, clear=True), \
                mock.patch.dict(sys.modules, {"torch": torch_stub}):
            with self.assertRaises(ProvisionError) as ctx:
                selfcheck.check_hubert()
        self.assertIn("no pinned SHA-256", str(ctx.exception))
        self.assertEqual(torch_stub.mock_calls, [])


def delayed_headers_then_stall(conn, stop):
    """Headers arrive 1.0 s late, then the body stops after 10 of the promised 100000 bytes."""
    stop.wait(1.0)
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n" + b"x" * 10)
    stop.wait()


def never_send_headers(conn, stop):
    """Reads the request and then never answers."""
    stop.wait()


class DeadlineNeverBlocksTests(ProvisionCase):
    """The deadline path returns on time even when the response is still being read by the worker."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def serve(self, script):
        server = ScriptedServer(script)
        self.addCleanup(server.close)
        return server

    def test_delayed_headers_then_stalled_body_returns_at_the_deadline(self):
        server = self.serve(delayed_headers_then_stall)
        dest = self.installed("pretrain/delayed.bin")
        started = time.monotonic()
        with self.assertRaises(DownloadTimeout):
            provision.fetch_to_part(server.url("delayed.bin"), dest, 1.5)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 2.1, "the deadline path waited for cleanup (%.2f s)" % elapsed)
        self.assertFalse(os.path.exists(dest))
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_no_headers_at_all_returns_within_half_a_second_of_the_deadline(self):
        server = self.serve(never_send_headers)
        dest = self.installed("pretrain/silent.bin")
        started = time.monotonic()
        with self.assertRaises(DownloadTimeout):
            provision.fetch_to_part(server.url("silent.bin"), dest, 1.5)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 2.0, "no-header wait outlived the deadline (%.2f s)" % elapsed)
        self.assertFalse(os.path.exists(dest))
        self.assertFalse(os.path.exists(dest + ".part"))


def rich_build_slot_params(staging_root, entry, model_name, icon_name):
    """Like the real params.json writer: includes the fields that pick the model file and the loader."""
    slot_dir = os.path.join(staging_root, str(provision.SLOT_INDEX))
    os.makedirs(slot_dir, exist_ok=True)
    fields = {
        "sampleId": entry["id"],
        "modelFile": model_name,
        "iconFile": icon_name,
        "voiceChangerType": "RVC",
        "modelType": "onnxRVC",
        "samplingRate": 40000,
        "f0": True,
    }
    with open(os.path.join(slot_dir, "params.json"), "w", encoding="utf-8") as handle:
        json.dump(fields, handle, indent=4)


class SidecarTests(ProvisionCase):
    """Slot 0's params.json is regenerated from the catalog entry and the pinned model on every run."""

    def setUp(self):
        super().setUp()
        self.loader = mock.Mock()
        self.network = mock.Mock(side_effect=AssertionError("network used in --offline mode"))
        for target in (mock.patch.object(provision, "validate", self.loader),
                       mock.patch.object(provision, "build_slot_params", rich_build_slot_params),
                       mock.patch.object(provision.requests, "get", self.network),
                       mock.patch.object(provision, "fetch_to_part", self.network)):
            target.start()
            self.addCleanup(target.stop)

    def params_path(self):
        return self.installed(os.path.join("model_dir", "0", "params.json"))

    def slot_file(self, name):
        return self.installed(os.path.join("model_dir", "0", name))

    def read_json(self, path):
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def write_json(self, path, data):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def run_quiet(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return provision.run(offline=True)

    def loaded_paths(self):
        return [str(call[0][1]) for call in self.loader.call_args_list]

    def install(self):
        self.drop_all_valid()
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        self.loader.reset_mock()
        return self.read_json(self.params_path())

    def test_a_sidecar_naming_another_model_is_regenerated_and_never_loaded(self):
        expected = self.install()
        other = self.slot_file("other.onnx")
        with open(other, "wb") as handle:
            handle.write(b"VALID other")
        self.write_json(self.params_path(), dict(expected, modelFile="other.onnx"))
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        self.assertEqual(self.read_json(self.params_path()), expected)
        self.assertFalse(os.path.exists(other))
        self.assertFalse(any("other.onnx" in path for path in self.loaded_paths()))

    def test_b_sidecar_with_another_loader_type_is_regenerated(self):
        expected = self.install()
        self.write_json(self.params_path(), dict(expected, modelType="pyTorchRVC", samplingRate=48000))
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        self.assertEqual(self.read_json(self.params_path()), expected)
        self.assertEqual(self.read_json(self.params_path())["modelType"], "onnxRVC")

    def test_c_sidecar_path_escaping_the_slot_is_regenerated_and_never_loaded(self):
        expected = self.install()
        outside = os.path.abspath(os.path.join(self.data, "..", "evil.onnx"))
        with open(outside, "wb") as handle:
            handle.write(b"VALID evil")
        for escaping in ("../../evil.onnx", outside):
            self.write_json(self.params_path(), dict(expected, modelFile=escaping))
            self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED, escaping)
            self.assertEqual(self.read_json(self.params_path()), expected)
            self.assertFalse(any("evil" in path for path in self.loaded_paths()))
        self.assertTrue(os.path.exists(outside))  # nothing outside slot 0 is touched

    def test_d_extra_model_files_in_the_slot_are_removed_and_never_loaded(self):
        self.install()
        rogues = ["rogue.onnx", "rogue.pth", "rogue.pt", "rogue.safetensors"]
        for name in rogues:
            with open(self.slot_file(name), "wb") as handle:
                handle.write(b"VALID rogue")
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        for name in rogues:
            self.assertFalse(os.path.exists(self.slot_file(name)), name)
        self.assertFalse(any("rogue" in path for path in self.loaded_paths()))
        self.assertTrue(os.path.exists(self.slot_file("Tsukuyomi-chan_o.onnx")))

    def test_e_correct_sidecar_is_left_untouched_and_exits_0(self):
        self.install()
        os.utime(self.params_path(), (1000000000, 1000000000))
        self.assertEqual(self.run_quiet(), provision.EXIT_OK)
        self.assertEqual(os.stat(self.params_path()).st_mtime, 1000000000)

    def test_f_missing_sidecar_is_generated_and_exits_10(self):
        expected = self.install()
        os.remove(self.params_path())
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        self.assertEqual(self.read_json(self.params_path()), expected)

    def test_g_unparseable_sidecar_is_regenerated(self):
        expected = self.install()
        with open(self.params_path(), "w", encoding="utf-8") as handle:
            handle.write("{not json")
        self.assertEqual(self.run_quiet(), provision.EXIT_CHANGED)
        self.assertEqual(self.read_json(self.params_path()), expected)


# ---------------------------------------------------------------- STEP 13a (F1): catalog-chosen slot-0 names

FIXTURE_MODEL_NAME = "Tsukuyomi-chan_o.onnx"  # the fixture pin's name, i.e. the only slot-model pin in these tests
REAL_BUILD_SLOT_PARAMS = provision.build_slot_params  # captured before any test patches build_slot_params


class CatalogNameTests(ProvisionCase):
    """A catalog pair that could collide with, shadow or escape slot 0 is refused before anything is staged or removed."""

    def setUp(self):
        super().setUp()
        self.loader = mock.Mock(name="validate")
        self.builder = mock.Mock(name="build_slot_params", side_effect=AssertionError("built before the names were checked"))
        self.network = mock.Mock(side_effect=AssertionError("network used"))
        for target in (mock.patch.object(provision, "validate", self.loader),
                       mock.patch.object(provision, "build_slot_params", self.builder),
                       mock.patch.object(provision, "fetch_to_part", self.network)):
            target.start()
            self.addCleanup(target.stop)

    def refused(self, model_url=MODEL_URL, icon=ICON_URL):
        entry = {"id": provision.SAMPLE_ID, "modelUrl": model_url, "icon": icon}
        with mock.patch.object(provision, "load_sample_entry", return_value=entry):
            with self.assertRaises(ProvisionError) as ctx:
                provision.ensure_slot0({}, 60.0, True)
        self.loader.assert_not_called()
        self.builder.assert_not_called()
        self.network.assert_not_called()
        self.assertFalse(os.path.exists(self.installed("model_dir")))  # nothing staged, nothing removed
        return str(ctx.exception)

    def test_icon_with_the_model_file_name_is_refused(self):
        message = self.refused(icon="https://huggingface.co/x/y/Tsukuyomi-chan_o.onnx")
        self.assertIn("icon", message)

    def test_names_that_differ_only_in_case_are_refused(self):
        with self.assertRaises(ProvisionError):
            provision.check_slot0_names(FIXTURE_MODEL_NAME, "TSUKUYOMI-CHAN_O.onnx")
        self.refused(icon="https://huggingface.co/x/y/TSUKUYOMI-CHAN_O.onnx")

    def test_icon_with_a_model_extension_is_refused(self):
        self.refused(icon="https://huggingface.co/x/y/other.pth")  # would be deleted as an unexpected model

    def test_traversal_absolute_hidden_reserved_and_temporary_icon_names_are_refused(self):
        bad_icons = [
            "https://huggingface.co/x/y/../icon.png",
            "../icon.png",
            "/tmp/icon.png",
            "https://huggingface.co/x/y/params.json",
            "https://huggingface.co/x/y/.hidden.png",
            "https://huggingface.co/x/y/",
            "https://huggingface.co/x/y/icon.png.part",
            "https://huggingface.co/x/y/icon\\..\\x.png",
            "https://huggingface.co/x/y/icon.png?download=1",
        ]
        for icon in bad_icons:
            with self.subTest(icon=icon):
                self.refused(icon=icon)

    def test_model_names_that_are_not_the_pinned_sample_are_refused(self):
        bad_models = [
            "https://huggingface.co/x/y/../Tsukuyomi-chan_o.onnx",
            "https://huggingface.co/x/y/rmvpe_20231006.onnx",  # a pinned pretrain asset, not the sample
            "https://huggingface.co/x/y/other.onnx",
            "https://huggingface.co/x/y/Tsukuyomi-chan_o.pth",
            "/tmp/Tsukuyomi-chan_o.onnx",
        ]
        for url in bad_models:
            with self.subTest(url=url):
                self.refused(model_url=url)

    def test_plain_names_are_accepted(self):
        self.assertEqual(provision.catalog_file_name("https://huggingface.co/x/y/icon.png", "icon"), "icon.png")
        provision.check_slot0_names(FIXTURE_MODEL_NAME, "icon.png")  # does not raise


class SlotLoaderRecheckTests(ProvisionCase):
    """The real params writer runs; the pin is checked again right before the ONNX loader, which is a stand-in here."""

    def setUp(self):
        super().setUp()
        if provision.SERVER_DIR not in sys.path:
            sys.path.insert(0, provision.SERVER_DIR)
        import data.ModelSlot as model_slot_module  # the server's real slot writer (no torch needed)
        self.model_slot_module = model_slot_module
        self.loader = mock.Mock(name="_setInfoByONNX", side_effect=lambda path, slot: slot)
        generator = types.ModuleType("voice_changer.RVC.RVCModelSlotGenerator")
        generator.RVCModelSlotGenerator = mock.Mock(name="RVCModelSlotGenerator")
        generator.RVCModelSlotGenerator._setInfoByONNX = self.loader
        entry = {"id": provision.SAMPLE_ID, "modelUrl": MODEL_URL, "icon": ICON_URL}
        self.network = mock.Mock(side_effect=AssertionError("network used"))
        for target in (mock.patch.dict(sys.modules, {"voice_changer.RVC.RVCModelSlotGenerator": generator}),
                       mock.patch.object(provision, "build_slot_params", REAL_BUILD_SLOT_PARAMS),
                       mock.patch.object(provision, "load_sample_entry", return_value=entry),
                       mock.patch.object(provision, "fetch_to_part", self.network)):
            target.start()
            self.addCleanup(target.stop)
        self.drop_file(FIXTURE_MODEL_NAME, b"VALID model")
        self.drop_file("icon.png", provision.PNG_SIGNATURE + b"icon")
        self.staged_model = os.path.join(self.data, "model_dir", ".staging-slot0", "0", FIXTURE_MODEL_NAME)

    def test_model_replaced_between_the_staging_check_and_the_loader_is_never_loaded(self):
        staged_model = self.staged_model

        class SwappingSlot(self.model_slot_module.RVCModelSlot):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)  # the window between the staging check and the loader
                with open(staged_model, "r+b") as handle:
                    handle.write(b"VALID Model")  # same size, one byte changed: only the hash can tell

        with mock.patch.object(self.model_slot_module, "RVCModelSlot", SwappingSlot):
            with self.assertRaises(ProvisionError) as ctx:
                provision.ensure_slot0({}, 60.0, True)
        self.assertIn("SHA-256", str(ctx.exception))
        self.loader.assert_not_called()
        self.assertFalse(os.path.exists(self.installed(os.path.join("model_dir", "0", FIXTURE_MODEL_NAME))))

    def test_unchanged_model_passes_the_recheck_and_the_loader_runs_once(self):
        provision.ensure_slot0({}, 60.0, True)
        self.loader.assert_called_once()
        self.assertEqual(self.loader.call_args[0][0], self.staged_model)
        self.assertTrue(os.path.isfile(self.installed(os.path.join("model_dir", "0", FIXTURE_MODEL_NAME))))
        with open(self.installed(os.path.join("model_dir", "0", "params.json")), "r", encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["sampleId"], provision.SAMPLE_ID)


# ---------------------------------------------------------------- F3: approved download routes (https, approved host, every hop)
# Loopback servers count accepted connections, so a refused URL that was still contacted fails the test.


class RouteHandler(http.server.BaseHTTPRequestHandler):
    """Serves server.routes: path -> (status, Location or None, body)."""

    def do_GET(self):
        self.server.requests_seen.append(self.path)
        status, location, body = self.server.routes.get(self.path, (404, None, b""))
        self.send_response(status)
        if location is not None:
            self.send_header("Location", location)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class CountingServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, routes=None):
        self.routes = dict(routes or {})
        self.requests_seen = []
        self.connections = 0
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), RouteHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def process_request(self, request, client_address):
        with self.lock:
            self.connections += 1  # every accepted connection, including ones that never send a request
        super().process_request(request, client_address)

    def url(self, path="/file.json"):
        return "http://127.0.0.1:%d%s" % (self.server_address[1], path)

    def port(self):
        return self.server_address[1]

    def close(self):
        self.shutdown()
        self.server_close()


class RouteCase(ProvisionCase):
    """The production rules, plus 127.0.0.1 as an approved host and http as an allowed scheme, for loopback servers.

    Both are patched here only; there is no environment switch.
    """

    def setUp(self):
        super().setUp()
        patches = [
            mock.patch.object(provision, "APPROVED_HOSTS", frozenset(provision.APPROVED_HOSTS | {"127.0.0.1"})),
            mock.patch.object(provision, "ALLOWED_SCHEMES", ("https", "http")),
            mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def server(self, routes=None):
        server = CountingServer(routes)
        self.addCleanup(server.close)
        return server

    def slot_entry(self, model_url, icon=ICON_URL):
        return {"id": provision.SAMPLE_ID, "modelUrl": model_url, "icon": icon}


class ApprovedRouteTests(RouteCase):
    def test_a_off_list_catalog_url_is_refused_before_any_request(self):
        off = self.server({"/Tsukuyomi-chan_o.onnx": (200, None, b"VALID model")})
        entry = self.slot_entry("https://localhost:%d/Tsukuyomi-chan_o.onnx" % off.port())
        self.drop_file("icon.png", provision.PNG_SIGNATURE + b"icon")
        with mock.patch.object(provision, "load_sample_entry", return_value=entry), \
                mock.patch.object(provision, "fetch_to_part", side_effect=AssertionError("request sent")) as fetch:
            with self.assertRaises(provision.UrlRefused) as ctx:
                provision.ensure_slot0({}, 10.0, False)
        self.assertIn("'localhost'", str(ctx.exception))
        fetch.assert_not_called()
        self.assertEqual(off.connections, 0)
        self.assertFalse(os.path.exists(self.installed("model_dir")))  # nothing staged, removed or published

    def test_a2_off_list_non_catalog_url_is_refused_before_any_request(self):
        off = self.server({"/x.json": (200, None, b'{"ok": 1}')})
        url = "https://localhost:%d/x.json" % off.port()
        with self.assertRaises(provision.UrlRefused) as ctx:
            provision.ensure_single("pretrain/off.json", url, "json", {}, 10.0, False)
        self.assertIn("'localhost'", str(ctx.exception))
        self.assertEqual(off.connections, 0)
        self.assertFalse(os.path.exists(self.installed("pretrain/off.json.part")))

    def test_b_plain_http_is_refused_before_any_request(self):
        off = self.server({"/plain.json": (200, None, b'{"ok": 1}')})
        with mock.patch.object(provision, "ALLOWED_SCHEMES", ("https",)):  # the production rule
            with self.assertRaises(provision.UrlRefused) as ctx:
                provision.ensure_single("pretrain/plain.json", off.url("/plain.json"), "json", {}, 10.0, False)
            entry = self.slot_entry(off.url("/Tsukuyomi-chan_o.onnx"))
            with mock.patch.object(provision, "load_sample_entry", return_value=entry):
                with self.assertRaises(provision.UrlRefused):
                    provision.ensure_slot0({}, 10.0, False)
        self.assertIn("'http'", str(ctx.exception))
        self.assertEqual(off.connections, 0)
        self.assertFalse(os.path.exists(self.installed("pretrain/plain.json")))
        self.assertFalse(os.path.exists(self.installed("pretrain/plain.json.part")))

    def test_c_redirect_to_an_off_list_host_is_never_requested(self):
        off = self.server({"/x.json": (200, None, b'{"ok": 1}')})
        locations = [
            "http://localhost:%d/x.json" % off.port(),
            "//evil.example/x.json",
            "https://huggingface.co.evil.com/x.json",
            "https://evilhuggingface.co/x.json",
            "https://huggingface.co@evil.com/x.json",
        ]
        for location in locations:
            with self.subTest(location=location):
                on = self.server({"/start.json": (302, location, b"")})
                assets = {}
                with self.assertRaises(provision.UrlRefused):
                    provision.ensure_single("pretrain/moved.json", on.url("/start.json"), "json", assets, 10.0, False)
                self.assertEqual(on.requests_seen, ["/start.json"])  # the approved first hop was requested once
                self.assertEqual(assets, {})  # nothing published or recorded
                self.assertFalse(os.path.exists(self.installed("pretrain/moved.json")))
                self.assertFalse(os.path.exists(self.installed("pretrain/moved.json.part")))
        self.assertEqual(off.connections, 0)  # the off-list server never received a connection
        self.assertEqual(off.requests_seen, [])

    def test_c2_redirect_to_a_non_http_scheme_is_refused(self):
        on = self.server({"/start.json": (302, "file:///etc/hosts", b"")})
        with self.assertRaises(provision.UrlRefused) as ctx:
            provision.ensure_single("pretrain/file.json", on.url("/start.json"), "json", {}, 10.0, False)
        self.assertIn("'file'", str(ctx.exception))
        self.assertEqual(on.requests_seen, ["/start.json"])
        self.assertFalse(os.path.exists(self.installed("pretrain/file.json.part")))

    def test_c3_redirected_model_is_refused_and_slot0_stays_unchanged(self):
        off = self.server({"/Tsukuyomi-chan_o.onnx": (200, None, b"VALID model")})
        on = self.server({"/Tsukuyomi-chan_o.onnx": (302, "http://localhost:%d/Tsukuyomi-chan_o.onnx" % off.port(), b"")})
        self.drop_file("icon.png", provision.PNG_SIGNATURE + b"icon")  # the icon never needs the network here
        entry = self.slot_entry(on.url("/Tsukuyomi-chan_o.onnx"))
        with mock.patch.object(provision, "load_sample_entry", return_value=entry):
            with self.assertRaises(provision.UrlRefused) as ctx:
                provision.ensure_slot0({}, 10.0, False)
        self.assertIn("'localhost'", str(ctx.exception))
        self.assertEqual(off.connections, 0)
        self.assertFalse(os.path.exists(self.installed("model_dir/0/Tsukuyomi-chan_o.onnx")))
        self.assertFalse(os.path.exists(self.installed("model_dir/.staging-slot0")))

    def test_d_redirect_loop_stops_after_five_hops_with_a_clear_error(self):
        loop = self.server({"/loop": (302, "/loop", b"")})
        dest = self.installed("pretrain/loop.bin")
        with self.assertRaises(ProvisionError) as ctx:
            provision.fetch_to_part(loop.url("/loop"), dest, 10, url_policy=provision.require_approved_url)
        self.assertIn("more than 5 redirects", str(ctx.exception))
        self.assertNotIn("timed out", str(ctx.exception))
        self.assertEqual(len(loop.requests_seen), provision.MAX_REDIRECTS + 1)  # five hops followed, the sixth refused
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_e_relative_redirect_to_an_approved_host_is_followed(self):
        on = self.server({
            "/dir/start.json": (302, "data.json", b""),  # resolves to /dir/data.json on the same approved host
            "/dir/data.json": (200, None, b'{"ok": 1}'),
        })
        assets = {}
        provision.ensure_single("pretrain/rel.json", on.url("/dir/start.json"), "json", assets, 10.0, False)
        self.assertEqual(on.requests_seen, ["/dir/start.json", "/dir/data.json"])
        with open(self.installed("pretrain/rel.json"), "rb") as handle:
            self.assertEqual(handle.read(), b'{"ok": 1}')
        self.assertEqual(assets["pretrain/rel.json"]["url"], on.url("/dir/start.json"))

    def test_g_normal_download_from_an_approved_host_is_published_and_recorded(self):
        on = self.server({"/ok.json": (200, None, b'{"ok": 1}')})
        assets = {}
        self.assertTrue(provision.ensure_single("pretrain/ok.json", on.url("/ok.json"), "json", assets, 10.0, False))
        self.assertEqual(on.requests_seen, ["/ok.json"])
        with open(self.installed("pretrain/ok.json"), "rb") as handle:
            self.assertEqual(handle.read(), b'{"ok": 1}')
        self.assertFalse(os.path.exists(self.installed("pretrain/ok.json.part")))
        self.assertEqual(assets["pretrain/ok.json"]["url"], on.url("/ok.json"))


class HostRuleTests(unittest.TestCase):
    """require_approved_url with the production constants. No sockets are opened."""

    REFUSED = [
        "http://huggingface.co/x",
        "ftp://huggingface.co/x",
        "file:///etc/hosts",
        "data:text/plain,x",
        "javascript:alert(1)",
        "//huggingface.co/x",
        "huggingface.co/x",
        "/relative.json",
        "https://127.0.0.1:8080/x",
        "https://localhost/x",
        "https://evil.com/huggingface.co",
        "https://evil.com#.huggingface.co",
        "https://huggingface.co.evil.com/x",
        "https://huggingface.co.evil.com:443/x",
        "https://evilhuggingface.co/x",
        "https://xhf.co/x",
        "https://evilhf.co/x",
        "https://hf.co.evil.com/x",
        "https://huggingface.co@evil.com/x",
        "https://huggingface.co:443@evil.com/x",
        "https://huggingface.co%2eevil.com/x",
        "https://huggingface.co./x",
        "https://.huggingface.co/x",
        "https://.hf.co/x",
        "https:///x",
        "https://huggingface.co:notaport/x",
        "https://[::1/x",
    ]
    ACCEPTED = [
        "https://huggingface.co/x",
        "https://HUGGINGFACE.co/x",
        "https://huggingface.co:443/x",
        "https://hf.co/x",
        "https://cdn-lfs.huggingface.co/x",
        "https://cdn-lfs.hf.co/x",
        "https://cas-bridge.xethub.hf.co/x",
    ]

    def test_lookalike_userinfo_scheme_and_malformed_urls_are_refused(self):
        for url in self.REFUSED:
            with self.subTest(url=url):
                with self.assertRaises(provision.UrlRefused):
                    provision.require_approved_url(url)

    def test_the_refusal_names_the_host(self):
        with self.assertRaises(provision.UrlRefused) as ctx:
            provision.require_approved_url("https://evilhuggingface.co/x")
        self.assertIn("'evilhuggingface.co'", str(ctx.exception))

    def test_approved_hosts_and_suffixes_are_accepted(self):
        for url in self.ACCEPTED:
            with self.subTest(url=url):
                provision.require_approved_url(url)

    def test_every_built_in_download_url_is_approved(self):
        for url in list(provision.CATALOG_URLS) + [provision.HUBERT_URL, provision.RMVPE_URL, MODEL_URL, ICON_URL]:
            with self.subTest(url=url):
                provision.require_approved_url(url)


# ---------------------------------------------------------------- R7-2: malformed URLs and transport disagreement
# The transport is patched in every test below. A call to it with a URL that should have been refused fails the test.

MALFORMED_URLS = [
    "https://evil.com\\@huggingface.co/x",  # backslash: some parsers read evil.com as the host
    "https://huggingface.co\\.evil.com/x",  # backslash right after the approved name
    "https://huggingface.co/a\\..\\b",  # backslash in the path
    "https://evil.com#@huggingface.co/x",  # fragment trick: the host is evil.com
    "https://huggingface.co:443@evil.com/x",  # user information after a port
    "https://huggingface.co\\@evil.com/x",  # backslash before user information
    "https://huggingface.co%2eevil.com/x",  # percent-encoded dot in the host
    "https://huggingface.co\t.evil.com/x",  # tab
    "https://huggingface.co\n.evil.com/x",  # newline
    "https://huggingface.co .evil.com/x",  # space
    "https://huggingface.co\x7f.evil.com/x",  # DEL
    "https://huggingface\u3002co/x",  # ideographic full stop as a label separator
    "https://huggingface.c\u00f6/x",  # non-ASCII lookalike of the top-level domain
    "https://hugg\u0456ngface.co/x",  # Cyrillic i in place of Latin i
    "https://huggingface.co./x",  # trailing dot
    "https://huggingface.co.:443/x",  # trailing dot before a port
    "https://.huggingface.co/x",  # leading dot
    "https://cdn..hf.co/x",  # empty label
    "https://huggingface.co:8443/x",  # a port other than 443 on https
]


def loopback_only_get(server, seen):
    """A requests.get stand-in: records every URL asked for, and fails on any URL that is not on the given server."""
    real_get = provision.requests.get
    prefix = "http://127.0.0.1:%d/" % server.port()

    def get(url, **kwargs):
        seen.append(url)
        if not url.startswith(prefix):
            raise AssertionError("the transport was asked for %r" % url)
        return real_get(url, **kwargs)

    return get


class MalformedUrlTests(ProvisionCase):
    def test_every_malformed_url_is_refused_and_the_transport_is_never_called(self):
        dest = self.installed("pretrain/bad.json")
        for url in MALFORMED_URLS:
            with self.subTest(url=url):
                with mock.patch.object(provision.requests, "get", side_effect=AssertionError("transport called")) as get:
                    with self.assertRaises(provision.UrlRefused):
                        provision.require_approved_url(url)
                    with self.assertRaises(provision.UrlRefused):
                        provision.fetch_to_part(url, dest, 10, url_policy=provision.require_approved_url)
                    get.assert_not_called()
                self.assertFalse(os.path.exists(dest + ".part"))
                self.assertFalse(os.path.exists(dest))

    def test_publish_refuses_them_before_anything_is_staged_or_recorded(self):
        for url in MALFORMED_URLS:
            with self.subTest(url=url):
                assets = {}
                with mock.patch.object(provision.requests, "get", side_effect=AssertionError("transport called")) as get:
                    with self.assertRaises(provision.UrlRefused):
                        provision.ensure_single("pretrain/bad.json", url, "json", assets, 10.0, False)
                    get.assert_not_called()
                self.assertEqual(assets, {})
                self.assertFalse(os.path.exists(self.installed("pretrain/bad.json.part")))
                self.assertFalse(os.path.exists(self.installed("pretrain/bad.json")))

    def test_a_well_formed_approved_url_still_passes_the_text_and_transport_checks(self):
        provision.require_approved_url("https://huggingface.co:443/x/y/file.json")  # no transport is involved


class MalformedRedirectTests(RouteCase):
    LOCATIONS = [
        "https://evil.com\\@huggingface.co/x.json",
        "https://huggingface.co\\.evil.com/x.json",
        "https://evil.com#@huggingface.co/x.json",
        "https://huggingface.co:443@evil.com/x.json",
        "https://huggingface.co%2eevil.com/x.json",
        "https://huggingface.co./x.json",
        "https://.huggingface.co/x.json",
    ]

    def test_a_malformed_redirect_target_is_never_requested(self):
        for location in self.LOCATIONS:
            with self.subTest(location=location):
                on = self.server({"/start.json": (302, location, b"")})
                seen = []
                assets = {}
                with mock.patch.object(provision.requests, "get", side_effect=loopback_only_get(on, seen)):
                    with self.assertRaises(provision.UrlRefused):
                        provision.ensure_single("pretrain/moved.json", on.url("/start.json"), "json", assets, 10.0, False)
                self.assertEqual(seen, [on.url("/start.json")])  # only the approved first hop was sent
                self.assertEqual(on.requests_seen, ["/start.json"])
                self.assertEqual(assets, {})
                self.assertFalse(os.path.exists(self.installed("pretrain/moved.json.part")))
                self.assertFalse(os.path.exists(self.installed("pretrain/moved.json")))


class TransportDisagreementTests(RouteCase):
    """The transport would connect to a different host than the one that was validated: refused before send."""

    def test_a_prepared_host_that_differs_from_the_validated_host_is_refused_before_send(self):
        url = "https://huggingface.co/x/y/file.json"
        provision.require_approved_url(url)  # the real parser agrees, so the URL is fine

        def disagreeing_parse(_url):
            return types.SimpleNamespace(host="evil.example", scheme="https")

        dest = self.installed("pretrain/dis.json")
        assets = {}
        with mock.patch.object(provision.urllib3.util, "parse_url", side_effect=disagreeing_parse), \
                mock.patch.object(provision.requests, "get", side_effect=AssertionError("transport called")) as get:
            with self.assertRaises(provision.UrlRefused) as ctx:
                provision.require_approved_url(url)
            self.assertIn("'evil.example'", str(ctx.exception))
            with self.assertRaises(provision.UrlRefused):
                provision.fetch_to_part(url, dest, 10, url_policy=provision.require_approved_url)
            with self.assertRaises(provision.UrlRefused):
                provision.ensure_single("pretrain/dis.json", url, "json", assets, 10.0, False)
            get.assert_not_called()
        self.assertEqual(assets, {})
        self.assertFalse(os.path.exists(dest + ".part"))
        self.assertFalse(os.path.exists(dest))

    def test_a_disagreement_on_a_redirect_hop_stops_before_that_hop_is_sent(self):
        real_parse = provision.urllib3.util.parse_url

        def disagreeing_on_second_hop(url, *args, **kwargs):
            if "/second.json" in url:
                return types.SimpleNamespace(host="evil.example", scheme="http")
            return real_parse(url, *args, **kwargs)

        on = self.server({
            "/first.json": (302, "/second.json", b""),
            "/second.json": (200, None, b'{"ok": 1}'),
        })
        seen = []
        assets = {}
        dest = self.installed("pretrain/hop.json")
        with mock.patch.object(provision.urllib3.util, "parse_url", side_effect=disagreeing_on_second_hop), \
                mock.patch.object(provision.requests, "get", side_effect=loopback_only_get(on, seen)):
            with self.assertRaises(provision.UrlRefused) as ctx:
                provision.ensure_single("pretrain/hop.json", on.url("/first.json"), "json", assets, 10.0, False)
        self.assertIn("'evil.example'", str(ctx.exception))
        self.assertEqual(seen, [on.url("/first.json")])  # the second hop was never sent
        self.assertEqual(on.requests_seen, ["/first.json"])
        self.assertEqual(assets, {})
        self.assertFalse(os.path.exists(dest + ".part"))
        self.assertFalse(os.path.exists(dest))


if __name__ == "__main__":
    unittest.main()
