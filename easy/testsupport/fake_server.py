#!/usr/bin/env python3
"""Stdlib stand-in for server/MMVCServerSIO.py, used ONLY by the supervisor integration tests.

It copies the argv and environment contract of the real headless server:
  argv: [--headless 1] -p PORT --host HOST
  env:  VC_READY_FILE (written after the socket listens, with {token,pid,port})

Behaviour is switched through FAKE_* environment variables, and FAKE_CONTROL (a JSON file)
overrides them on every request, so a running test can change the mic/output state.

  FAKE_READY       normal | wrong_token | wrong_pid | wrong_port | never | die_early
  FAKE_STREAMS     open | never                 (streamsOpen in serverAudioStats)
  FAKE_MIC         speech | silent              (inRms)
  FAKE_OUT         speech | silent | short | malformed | http500 | slow | echo | scaled_echo |
                   inverted_echo | bad_base64   (/test reply and outRms)
                   speech = a fixed two-tone signal (not an echo of the input); echo = exact copy;
                   scaled_echo = x0.5; inverted_echo = -x; bad_base64 = a reply that is not base64
  FAKE_FROZEN      1 = streams report open but inFrames/outFrames never move (frozen counters)
  FAKE_SLOW_S      seconds to sleep per /test call when FAKE_OUT=slow
  FAKE_SLOW_CHUNKS comma list of serverReadChunkSize values that are slow (empty: every chunk size)
  FAKE_STREAMS_DELAY_S  seconds after serverAudioStated=1 before streamsOpen turns true (default 0.2)
  FAKE_PARENT_POLL_S    how often the parent watchdog checks getppid (default 1.0, like the real server)
  VC_PARENT_PID         the real server's orphan guard contract: when the parent is gone (getppid changes),
                        the fake logs a 'parent_gone' event and exits 0. Malformed values are ignored.
  FAKE_LAST_ERROR  text reported as serverAudioStats.lastError
  FAKE_SAMPLE_ID   sampleId of model slot 0 (default Tsukuyomi-chan_o)
  FAKE_READBACK    JSON object: values that /info reports instead of the posted ones
  FAKE_DEVICES     JSON file {"serverAudioInputDevices": [...], "serverAudioOutputDevices": [...]}
  FAKE_LOG         JSON-lines request log (method, path, form) appended per request
  FAKE_MARK        file touched at process start (proves the server was launched)
"""
import argparse
import base64
import json
import math
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

DEFAULT_SAMPLE_ID = "Tsukuyomi-chan_o"
LOCK = threading.Lock()
SETTINGS = {}
STARTED_AT = {"t": None}
STREAM_EVENT = {"logged": False}


def env(name, default=""):
    return os.environ.get(name, default)


def control():
    values = {
        "mic": env("FAKE_MIC", "speech"),
        "out": env("FAKE_OUT", "speech"),
        "frozen": env("FAKE_FROZEN", "") in ("1", "true", "yes"),
        "streams": env("FAKE_STREAMS", "open"),
        "last_error": env("FAKE_LAST_ERROR", ""),
        "slow_s": float(env("FAKE_SLOW_S", "0") or 0),
        "slow_chunks": [int(x) for x in env("FAKE_SLOW_CHUNKS", "").split(",") if x.strip()],
        "streams_delay_s": float(env("FAKE_STREAMS_DELAY_S", "0.2") or 0.2),
        "sample_id": env("FAKE_SAMPLE_ID", DEFAULT_SAMPLE_ID),
        "readback": json.loads(env("FAKE_READBACK", "") or "{}"),
    }
    path = env("FAKE_CONTROL")
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                values.update(json.load(handle))
        except ValueError:
            pass
    return values


def log_request(method, path, form, samples=None):
    target = env("FAKE_LOG")
    if not target:
        return
    record = {"t": time.time(), "method": method, "path": path, "form": form}
    if samples is not None:  # /test only: number of int16 samples in the request body (-1 if unreadable)
        record["samples"] = samples
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def sample_count(raw):
    try:
        return len(unpack(json.loads(raw.decode("utf-8"))["buffer"]))
    except Exception:
        return -1


def log_event(name):
    target = env("FAKE_LOG")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"t": time.time(), "event": name}) + "\n")


def typed(value):
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


def devices():
    path = env("FAKE_DEVICES")
    if not path:
        return {"serverAudioInputDevices": [], "serverAudioOutputDevices": []}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def info_payload():
    c = control()
    with LOCK:
        data = dict(SETTINGS)
        started = STARTED_AT["t"]
    now = time.time()
    elapsed = (now - started) if started else 0.0
    streams_open = started is not None and c["streams"] == "open" and elapsed >= c["streams_delay_s"]
    if streams_open and not STREAM_EVENT["logged"]:
        STREAM_EVENT["logged"] = True
        log_event("streams_open")  # first time /info reports streamsOpen=true (ordering tests read this)
    frames = int(elapsed * 16000) if streams_open and not c["frozen"] else 0
    data.update(devices())
    data["modelSlots"] = [{"sampleId": c["sample_id"]}]
    data["serverAudioStats"] = {
        "streamsOpen": streams_open,
        "inFrames": frames,
        "outFrames": frames,
        "inRms": 0.0 if c["mic"] == "silent" else 0.05,
        "outRms": 0.0 if c["out"] == "silent" else 0.05,
        "underruns": 0,
        "lateBlocks": 0,
        "lastError": c["last_error"] or None,
    }
    data.update(c["readback"])
    return data


def speech_reply(samples):
    """Success-mode conversion stand-in: a fixed two-tone signal of the same length (about 0.2 peak).

    It does not depend on the input, so its zero-lag correlation with speech stays far below 0.8, and its
    level (about 0.07 RMS) is well above the silence threshold even for quiet input.
    """
    out = []
    for n in range(len(samples)):
        value = 0.1 * math.sin(2.0 * math.pi * 220.0 * n / 48000.0) + 0.1 * math.sin(2.0 * math.pi * 330.0 * n / 48000.0)
        out.append(int(round(value * 32767)))
    return out


def pack(samples):
    return base64.b64encode(struct.pack("<%dh" % len(samples), *samples)).decode("ascii")


def unpack(buffer_b64):
    raw = base64.b64decode(buffer_b64)
    return list(struct.unpack("<%dh" % (len(raw) // 2), raw[: (len(raw) // 2) * 2]))


class Handler(BaseHTTPRequestHandler):
    server_version = "FakeMMVC/1.0"

    def log_message(self, fmt, *args):  # keep stdout quiet; the supervisor log is what the tests read
        return

    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_raw(self, status, text):
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def do_GET(self):
        log_request("GET", self.path, None)
        if self.path.split("?")[0] == "/info":
            self.send_json(200, info_payload())
        else:
            self.send_raw(404, "not found")

    def do_POST(self):
        raw = self.read_body()
        path = self.path.split("?")[0]
        if path == "/update_settings":
            form = {k: v[0] for k, v in parse_qs(raw.decode("utf-8")).items()}
            log_request("POST", path, form)
            key, val = form.get("key", ""), form.get("val", "")
            with LOCK:
                SETTINGS[key] = typed(val)
                if key == "serverAudioStated":
                    STARTED_AT["t"] = time.time() if val == "1" else None
            self.send_json(200, {"status": "OK"})
        elif path == "/test":
            log_request("POST", path, None, samples=sample_count(raw))
            self.handle_test(raw)
        else:
            log_request("POST", path, None)
            self.send_raw(404, "not found")

    def handle_test(self, raw):
        mode = control()["out"]
        try:
            payload = json.loads(raw.decode("utf-8"))
            samples = unpack(payload["buffer"])
        except (ValueError, KeyError):
            self.send_raw(400, "bad request")
            return
        if mode == "http500":
            self.send_raw(500, "Internal Server Error")
            return
        if mode == "malformed":
            self.send_raw(200, "this is not json")
            return
        if mode == "slow":
            chunk = SETTINGS.get("serverReadChunkSize")
            slow_chunks = control()["slow_chunks"]
            if not slow_chunks or chunk in slow_chunks:
                time.sleep(control()["slow_s"])
            mode = "speech"
        if mode == "bad_base64":
            self.send_json(200, {"timestamp": payload.get("timestamp"), "changedVoiceBase64": "@@ not base64 @@"})
            return
        if mode == "silent":
            out = [0] * len(samples)
        elif mode == "short":
            out = speech_reply(samples)[: len(samples) // 2]
        elif mode == "echo":
            out = list(samples)
        elif mode == "scaled_echo":
            out = [int(x * 0.5) for x in samples]
        elif mode == "inverted_echo":
            out = [max(-32768, min(32767, -x)) for x in samples]
        else:
            out = speech_reply(samples)
        self.send_json(200, {"timestamp": payload.get("timestamp"), "changedVoiceBase64": pack(out)})


def write_ready(port, server_pid):
    ready = env("VC_READY_FILE")
    if not ready:
        return
    token = os.path.basename(ready).split(".")[-1]
    mode = env("FAKE_READY", "normal")
    if mode == "never":
        return
    payload = {"token": token, "pid": server_pid, "port": port}
    if mode == "wrong_token":
        payload["token"] = "not-the-right-token"
    elif mode == "wrong_pid":
        payload["pid"] = server_pid + 100000
    elif mode == "wrong_port":
        payload["port"] = port + 1
    tmp = ready + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(tmp, ready)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", default="0")
    parser.add_argument("-p", type=int, default=18888)
    parser.add_argument("--host", default="127.0.0.1")
    args, _unknown = parser.parse_known_args(argv[1:])
    mark = env("FAKE_MARK")
    if mark:
        with open(mark, "a", encoding="utf-8") as handle:
            handle.write("%d\n" % os.getpid())
    if env("FAKE_READY") == "die_early":
        for number in range(1, 21):
            print("fake line %d" % number, flush=True)
        return 3
    print("fake server: listening on %s:%d (headless=%s)" % (args.host, args.p, args.headless), flush=True)
    httpd = ThreadingHTTPServer((args.host, args.p), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    parent = parse_parent_pid(env("VC_PARENT_PID"))
    if parent is not None:
        threading.Thread(target=watch_parent, args=(parent,), daemon=True).start()
    write_ready(args.p, os.getpid())
    while True:
        time.sleep(0.1)


def parse_parent_pid(text):
    """Same rule as the real server: a positive integer, anything else means no watchdog."""
    try:
        value = int((text or "").strip())
    except ValueError:
        return None
    return value if value > 0 else None


def hold_orphan():
    """Test switch (FAKE_CONTROL "hold_orphan": true): while set, the parent watchdog does not exit."""
    try:
        with open(env("FAKE_CONTROL"), "r", encoding="utf-8") as handle:
            return bool(json.load(handle).get("hold_orphan"))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def watch_parent(parent):
    """Mirror of the real server's watchdog: exit 0 once getppid() is no longer the supervisor."""
    interval = float(env("FAKE_PARENT_POLL_S", "1.0") or 1.0)
    while True:
        time.sleep(interval)
        if os.getppid() != parent and not hold_orphan():
            log_event("parent_gone")
            os._exit(0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
