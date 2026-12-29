#!/usr/bin/env python3
"""One-click macOS voice changer supervisor (easy/).

Stdlib only, Python >= 3.8. The pure helpers below need no hardware and are
unit-tested in easy/test_vc_easy.py:
    VCError, load_config, block_samples, pick_devices, pick_rate,
    classify_audio, check_probe_output, acquire_lock

Supervisor:  python3 easy/vc_easy.py run
"""
import base64
import fcntl
import http.client
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid

# ---------------------------------------------------------------------------
# Paths (absolute, derived from this file so spaces in the repo path are fine)
# ---------------------------------------------------------------------------
EASY_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(EASY_DIR)
SERVER_DIR = os.path.join(REPO_DIR, "server")
SERVER_SCRIPT = os.path.join(SERVER_DIR, "MMVCServerSIO.py")
DATA_DIR = os.path.join(EASY_DIR, "data")
VENV_PYTHON = os.path.join(EASY_DIR, ".venv", "bin", "python")
CONFIG_PATH = os.path.join(EASY_DIR, "config.env")
LOCK_PATH = os.path.join(EASY_DIR, ".lock")
SERVER_LOG = os.path.join(EASY_DIR, "server.log")
SETUP_SCRIPT = os.path.join(EASY_DIR, "setup.sh")
PROBE_SCRIPT = os.path.join(EASY_DIR, "probe_rate.py")
FIXTURE_SCRIPT = os.path.join(EASY_DIR, "make_fixture.py")
FIXTURE_PATH = os.path.join(DATA_DIR, "probe_speech.pcm")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Step-3 server CLI (the headless flag). Keep it in this one place.
SERVER_HEADLESS_ARGS = ["--headless", "1"]
SAMPLE_ID = "Tsukuyomi-chan_o"  # default sample voice, always slot 0
SLOT_INDEX = 0
DEFAULT_RATES = (48000, 44100)
PROBE_BLOCKS = 12
WARMUP_BLOCKS = 4
LEVEL_THRESHOLD = 0.003
READY_TIMEOUT_S = 120.0
GRACE_S = 5.0
RATE_PROBE_TIMEOUT_S = 30.0
FIXTURE_TIMEOUT_S = 120.0
PROBE_BLOCK_TIMEOUT_S = 60.0
HTTP_TIMEOUT_S = 10.0
UPDATE_TIMEOUT_S = 180.0  # modelSlotIndex loads the model inside the request
CAPTURE_START_TIMEOUT_S = 20.0
SPEAK_WINDOW_S = 10.0
POLL_S = 0.5
CLASSIFY_EVERY_S = 5.0
MONITOR_BUFFER = 20  # about 10 s of samples at POLL_S
BREW_INSTALL_CMD = ["brew", "install", "--cask", "blackhole-2ch"]
LOG_HINT = "Details: easy/server.log"

DEFAULTS = {
    "PORT": 18888,
    "CHUNK": 64,
    "PITCH": 0,
    "MIC_NAME": "",
    "OUT_NAME": "BlackHole 2ch",
}
RANGES = {"PORT": (1024, 65535), "CHUNK": (16, 512), "PITCH": (-24, 24)}

CONFIG_TEMPLATE = """# Voice changer settings (easy/config.env). Edit, save, then start the launcher again.
# Format: KEY=VALUE. Lines starting with # are comments.

# Local port for the voice changer server (1024-65535).
PORT=18888

# Audio block size in units of 128 samples (16-512). 64 is the tested default.
# Smaller = lower latency but more risk of dropouts.
CHUNK=64

# Pitch shift in semitones (-24 to 24). 0 keeps the sample voice's natural pitch.
PITCH=0

# Microphone name, matched as a substring. Leave empty to use the MacBook microphone.
MIC_NAME=

# Virtual output device the converted voice is sent to. Use the exact name
# 'BlackHole 2ch' (or a unique part of it).
OUT_NAME=BlackHole 2ch
"""

# Input devices never used as the microphone (virtual or loopback devices).
EXCLUDED_INPUT_WORDS = ("blackhole", "aggregate", "multi-output", "zoom", "teams", "parrot")

BLACKHOLE_MISSING_CODE = "blackhole_missing"
TOO_SLOW_CODE = "too_slow"
LATENCY_MIN_OK_FRACTION = 0.9  # DESIGN R3-6/R3-7: >= 90% of timed /test calls must beat one block
LATENCY_MIN_CALLS = 8  # timed calls needed after warm-up (same minimum as check_probe_output)
MAX_AUTO_CHUNK = 256  # automatic CHUNK doubling never goes above this (a configured CHUNK above it is kept)


class VCError(Exception):
    """User-facing error. The message is printed as-is, without a traceback."""

    def __init__(self, message, code=None):
        Exception.__init__(self, message)
        self.code = code


class StopRequested(BaseException):
    """Raised by the INT/TERM/HUP handler. BaseException so it is never swallowed by 'except Exception'."""

    def __init__(self, signum):
        BaseException.__init__(self, signum)
        self.signum = signum


# ---------------------------------------------------------------------------
# Pure helpers (no hardware, stdlib only)
# ---------------------------------------------------------------------------
def _parse_value(raw):
    value = raw.strip()
    if len(value) >= 2 and value[0] in "\"'":
        end = value.find(value[0], 1)
        if end != -1:
            return value[1:end]
    value = re.split(r"\s#", value, maxsplit=1)[0]
    if value.startswith("#"):
        value = ""
    return value.strip()


def _to_int(key, text, low, high):
    try:
        number = int(text)
    except (TypeError, ValueError):
        raise VCError("config.env: %s must be a whole number (got '%s')." % (key, text))
    if not low <= number <= high:
        raise VCError("config.env: %s must be between %d and %d (got %d)." % (key, low, high, number))
    return number


def load_config(path):
    """Return the 5 documented settings. Missing file -> defaults. Unknown keys are ignored."""
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, rest = line.partition("=")
            key = key.strip()
            if key in DEFAULTS:
                cfg[key] = _parse_value(rest)
    for key, (low, high) in RANGES.items():
        cfg[key] = _to_int(key, cfg[key], low, high)
    cfg["PITCH"] = int(cfg["PITCH"])
    cfg["MIC_NAME"] = str(cfg["MIC_NAME"])
    cfg["OUT_NAME"] = str(cfg["OUT_NAME"])
    return cfg


def block_samples(chunk, rate):
    """Samples per conversion block: CHUNK * 128 at 48 kHz scaled to the stream rate (64 -> 8192 / 7526)."""
    return int(chunk) * 128 * int(rate) // 48000


def _name(device):
    return str(device.get("name", ""))


def _is_excluded_input(name):
    low = name.lower()
    return any(word in low for word in EXCLUDED_INPUT_WORDS)


def _devices(info, key):
    if not isinstance(info, dict):
        return []
    return list(info.get(key) or [])


def _match_one(devices, hint, label):
    """Exact case-insensitive name first, else a unique substring. Ambiguous -> VCError. None if no match."""
    low = hint.strip().lower()
    exact = [d for d in devices if _name(d).lower() == low]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise VCError("%s '%s' matches more than one device. Set it to the full name." % (label, hint))
    partial = [d for d in devices if low in _name(d).lower()]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        names = ", ".join(_name(d) for d in partial)
        raise VCError("%s '%s' matches more than one device: %s. Set it to the exact name." % (label, hint, names))
    return None


def pick_devices(info, mic_name="", out_name="BlackHole 2ch"):
    """Choose the input (microphone) and output (BlackHole) devices from the server's /info lists."""
    out_hint = (out_name or DEFAULTS["OUT_NAME"]).strip()
    outputs = _devices(info, "serverAudioOutputDevices")
    out_dev = _match_one(outputs, out_hint, "OUT_NAME")
    if out_dev is None:
        if "blackhole" in out_hint.lower():
            raise VCError(
                "BlackHole 2ch is not installed or not visible to macOS. "
                "Install it with: brew install --cask blackhole-2ch "
                "(if it still does not appear, log out and back in, or restart).",
                code=BLACKHOLE_MISSING_CODE,
            )
        raise VCError("Could not find the output device '%s'. Check OUT_NAME in easy/config.env." % out_hint)

    inputs = _devices(info, "serverAudioInputDevices")
    usable = [d for d in inputs if not _is_excluded_input(_name(d))]
    if mic_name and mic_name.strip():
        in_dev = _match_one(usable, mic_name.strip(), "MIC_NAME")
        if in_dev is None:
            names = ", ".join(_name(d) for d in usable) or "none"
            raise VCError("No microphone matches MIC_NAME '%s'. Available: %s." % (mic_name, names))
    else:
        if not usable:
            raise VCError("No microphone was found. Connect a microphone, or set MIC_NAME in easy/config.env.")
        preferred = [d for d in usable if "macbook" in _name(d).lower() and "microphone" in _name(d).lower()]
        in_dev = preferred[0] if preferred else usable[0]

    return {
        "in_index": in_dev["index"],
        "out_index": out_dev["index"],
        "in_name": _name(in_dev),
        "out_name": _name(out_dev),
    }


def pick_rate(in_dev, out_dev, probe, rates=DEFAULT_RATES):
    """First rate for which probe(in_index, out_index, rate) is true. A raising probe counts as unsupported."""
    for rate in rates:
        try:
            ok = bool(probe(in_dev["index"], out_dev["index"], rate))
        except Exception:
            ok = False
        if ok:
            return rate
    tried = " or ".join("%d Hz" % r for r in rates)
    raise VCError(
        "This Mac cannot run '%s' (input) with '%s' (output) at %s. "
        "Open Audio MIDI Setup and check the sample rate of both devices."
        % (_name(in_dev), _name(out_dev), tried)
    )


def classify_audio(samples, threshold=LEVEL_THRESHOLD):
    """Classify a list of serverAudioStats snapshots into one state name.

    States: waiting, streams_closed, no_frames, streams_open_mic_silent,
    mic_present_output_silent, verified. Only 'verified' means conversion output was heard.
    """
    if not samples:
        return "waiting"
    last = samples[-1]
    if not last.get("streamsOpen"):
        return "streams_closed"
    if len(samples) < 2:
        return "waiting"
    first = samples[0]
    if last.get("inFrames", 0) <= first.get("inFrames", 0):
        return "no_frames"
    mic_level = max(float(s.get("inRms", 0.0) or 0.0) for s in samples)
    if mic_level <= threshold:
        return "streams_open_mic_silent"
    out_level = max(float(s.get("outRms", 0.0) or 0.0) for s in samples)
    out_moving = last.get("outFrames", 0) > first.get("outFrames", 0)
    if out_moving and out_level > threshold:
        return "verified"
    return "mic_present_output_silent"


PASSTHROUGH_MAX_CORR = 0.8  # DESIGN R3-7: converted output must correlate below this with the input


def passthrough_correlation(outputs, inputs):
    """Mean |zero-lag normalized correlation| between output and input blocks (common length per pair).

    Pairs where either side has (almost) no energy are skipped. Returns None when no pair is usable.
    """
    values = []
    for out, src in zip(outputs, inputs):
        count = min(len(out), len(src))
        if count == 0:
            continue
        dot = 0.0
        energy_out = 0.0
        energy_in = 0.0
        for index in range(count):
            a = float(out[index])
            b = float(src[index])
            dot += a * b
            energy_out += a * a
            energy_in += b * b
        if energy_out < 1.0 or energy_in < 1.0:
            continue
        values.append(abs(dot / math.sqrt(energy_out * energy_in)))
    if not values:
        return None
    return sum(values) / len(values)


def check_probe_output(blocks, expected_len, warmup=WARMUP_BLOCKS, threshold=LEVEL_THRESHOLD, inputs=None):
    """Validate the speech probe: enough blocks, correct sizes, non-silent output after warm-up.

    When `inputs` (the blocks that were sent) is given, the output must not be the input passed through:
    the zero-lag correlation has to stay below PASSTHROUGH_MAX_CORR (echo, scaled echo and sign flip all fail).
    """
    minimum = warmup + 8
    if len(blocks) < minimum:
        raise VCError("the probe sent %d blocks, at least %d are needed." % (len(blocks), minimum))
    tolerance = 0.10 * expected_len
    for index, block in enumerate(blocks):
        if abs(len(block) - expected_len) > tolerance:
            raise VCError(
                "block %d has %d samples, expected about %d." % (index, len(block), expected_len)
            )
    post = blocks[warmup:]
    total = 0.0
    count = 0
    for block in post:
        for sample in block:
            total += float(sample) * float(sample)
            count += 1
    rms = math.sqrt(total / count) / 32768.0 if count else 0.0
    if rms <= threshold:
        raise VCError("the converted audio is silent (level %.6f)." % rms)
    corr = None
    if inputs is not None:
        if len(inputs) != len(blocks):
            raise VCError("internal error: %d input blocks for %d output blocks." % (len(inputs), len(blocks)))
        corr = passthrough_correlation(post, inputs[warmup:])
        if corr is None:
            raise VCError("the converted audio could not be compared with the input.")
        if corr >= PASSTHROUGH_MAX_CORR:
            raise VCError(
                "the output is the input passed through (correlation %.2f); the voice is not being converted." % corr
            )
    return {"rms": rms, "n_blocks": len(post), "corr": corr}


def check_probe_latency(durations, block_seconds, warmup=WARMUP_BLOCKS, min_ok_fraction=LATENCY_MIN_OK_FRACTION):
    """Real-time gate (DESIGN R3-6/R3-7): wall time per /test call must beat one block for >= 90% of calls.

    durations: seconds per /test call in order (warm-up calls first). block_seconds = block_samples / rate.
    Raises VCError with code TOO_SLOW_CODE when the gate fails.
    """
    if block_seconds <= 0:
        raise VCError("internal error: the block duration must be positive.")
    post = list(durations)[warmup:]
    if len(post) < LATENCY_MIN_CALLS:
        raise VCError(
            "the latency check needs at least %d timed calls after warm-up, got %d." % (LATENCY_MIN_CALLS, len(post))
        )
    fast = sum(1 for seconds in post if seconds < block_seconds)
    if fast / float(len(post)) >= min_ok_fraction:
        return {"fast_fraction": fast / float(len(post))}
    rank = int(math.ceil(0.9 * len(post))) - 1
    p90 = sorted(post)[rank]
    raise VCError(
        "Conversion is too slow on this Mac for real time (p90 %d ms vs %d ms per block)."
        % (round(p90 * 1000), round(block_seconds * 1000)),
        code=TOO_SLOW_CODE,
    )


def next_chunk_after_slow(chunk):
    """CHUNK to retry with after a latency failure, or None when no retry is allowed (cap reached)."""
    doubled = int(chunk) * 2
    return doubled if doubled <= MAX_AUTO_CHUNK else None


def ready_message(out_name, device_name):
    """The line printed once the audio streams are open. It never claims converted voice is playing:
    that claim is reserved for VERIFIED (frames advancing and signal measured)."""
    text = (
        "Voice changer ready (audio streams are open). Speak now - I will confirm when converted voice "
        "is reaching '%s'." % device_name
    )
    if "blackhole" in str(out_name).lower():
        text += " Then pick it as the microphone in Zoom / QuickTime / Voice Memos."
    return text


class FileLock(object):
    """Holds an flock until release(). The lock file is never unlinked.

    release() only closes our descriptor and never calls LOCK_UN. The owned children (setup.sh and the
    server) inherit this open file description via pass_fds, and flock is shared by the whole description,
    so the lock stays held while any of them is alive, even after the supervisor itself is SIGKILLed.
    """

    def __init__(self, fd):
        self._fd = fd

    def fileno(self):
        return self._fd

    def release(self):
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)


def acquire_lock(path):
    """Exclusive, non-blocking lock. A second holder gets VCError."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise VCError(
            "Voice changer is already running (or still shutting down). Close the other voice changer window first.",
            code="locked",
        )
    return FileLock(fd)


# ---------------------------------------------------------------------------
# Owned child processes (one helper for setup children and the server)
# ---------------------------------------------------------------------------
_OWNED = []  # Popen objects started by spawn_owned that are not yet forgotten
_DEFERRED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def spawn_owned(argv, cwd=None, env=None, stdin=None, stdout=None, stderr=None, pass_fds=()):
    """Start a child in its own session/process group and register it for teardown.

    pass_fds is used only for the lock descriptor (setup.sh and the server), so the flock outlives the
    supervisor while those children run. Popen closes every other inherited descriptor by default, so probe,
    fixture and brew children never get the lock.
    """
    # INT/TERM/HUP are deferred across Popen and the registration, so a signal cannot land between the fork
    # and _OWNED.append (the child would then be missed by teardown). The deferred signals are delivered as soon
    # as the old mask is restored. The child gets the old mask back (preexec_fn), otherwise it would inherit the
    # blocked set and ignore the TERM that teardown sends it.
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, _DEFERRED_SIGNALS)
    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            pass_fds=tuple(pass_fds),
            preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_SETMASK, old_mask),
        )
        _OWNED.append(proc)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
    return proc


def _signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _forget(proc):
    try:
        _OWNED.remove(proc)
    except ValueError:
        pass


def stop_many(procs, grace=GRACE_S):
    """TERM every owned process group, wait up to `grace` seconds, KILL what is left, reap the leaders."""
    procs = list(procs)
    for proc in procs:
        _signal_group(proc.pid, signal.SIGTERM)
    deadline = time.time() + grace
    while True:
        for proc in procs:
            proc.poll()
        if not any(_group_alive(proc.pid) for proc in procs):
            break
        if time.time() >= deadline:
            break
        time.sleep(0.05)
    for proc in procs:
        if _group_alive(proc.pid):
            _signal_group(proc.pid, signal.SIGKILL)
    for proc in procs:
        proc.wait()
    settle_deadline = time.time() + 2.0
    while any(_group_alive(proc.pid) for proc in procs) and time.time() < settle_deadline:
        time.sleep(0.05)
    for proc in procs:
        _forget(proc)


def wait_owned(proc, timeout=None):
    """Wait for an owned child; returns its exit code, or None on timeout. Leftovers in its group are stopped."""
    deadline = None if timeout is None else time.time() + timeout
    try:
        while proc.poll() is None:
            if deadline is not None and time.time() >= deadline:
                return None
            time.sleep(0.1)
    finally:
        stop_many([proc])
    return proc.returncode


# ---------------------------------------------------------------------------
# Supervisor: logging, HTTP, setup, server, probes, capture
# ---------------------------------------------------------------------------
def say(message):
    print(message, flush=True)


def _signal_handler(signum, frame):
    if _SIGNAL_STATE["stopping"]:
        return
    _SIGNAL_STATE["stopping"] = True
    raise StopRequested(signum)


_SIGNAL_STATE = {"stopping": False}


def install_signal_handlers():
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _signal_handler)


def spawn_logged(argv, cwd=None, env=None, pass_fds=()):
    """Spawn an owned child whose stdout and stderr go to easy/server.log (appended)."""
    with open(SERVER_LOG, "ab") as log:
        return spawn_owned(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, pass_fds=pass_fds
        )


def print_log_tail(lines=15):
    try:
        with open(SERVER_LOG, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        say("(No server log yet.)")
        return
    say("--- last %d lines of easy/server.log ---" % lines)
    for line in text.splitlines()[-lines:]:
        say(line)


def note_unexpected(err):
    try:
        with open(SERVER_LOG, "a", encoding="utf-8") as handle:
            handle.write("\n[supervisor] unexpected error: %s\n%s" % (err, traceback.format_exc()))
    except OSError:
        pass


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never send 127.0.0.1 via a proxy


def http_request(base, method, path, form=None, body=None, timeout=HTTP_TIMEOUT_S):
    data = None
    headers = {}
    if form is not None:
        data = urllib.parse.urlencode(form).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as err:
        raise VCError("The voice changer server refused %s (HTTP %d)." % (path, err.code))
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as err:
        raise VCError("Could not talk to the voice changer server (%s): %s" % (path, err))


def get_info(base, timeout=HTTP_TIMEOUT_S):
    raw = http_request(base, "GET", "/info", timeout=timeout)
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise VCError("The voice changer server sent an unreadable status reply.")
    if not isinstance(data, dict):
        raise VCError("The voice changer server sent an unexpected status reply.")
    return data


def read_stats(base):
    stats = get_info(base).get("serverAudioStats")
    return stats if isinstance(stats, dict) else {}


def update_setting(base, key, val, timeout=UPDATE_TIMEOUT_S):
    http_request(base, "POST", "/update_settings", form={"key": key, "val": str(val)}, timeout=timeout)


def _same_value(got, want):
    if got is None:
        return False
    if isinstance(want, str):
        return str(got) == want
    try:
        return float(got) == float(want)
    except (TypeError, ValueError):
        return False


def check_settings(info, steps):
    """Read-back assertion: every setting we sent must show up in /info."""
    wrong = []
    for key, want in steps:
        got = info.get(key)
        if not _same_value(got, want):
            wrong.append("%s is %r, expected %r" % (key, got, want))
    if wrong:
        raise VCError("The server did not accept the settings: " + "; ".join(wrong) + ".")


def check_slot_sample(info):
    slots = info.get("modelSlots") or []
    slot = slots[SLOT_INDEX] if len(slots) > SLOT_INDEX and isinstance(slots[SLOT_INDEX], dict) else {}
    if slot.get("sampleId") != SAMPLE_ID:
        raise VCError(
            "Voice slot 0 is not the default sample voice (%s). Start the launcher again so the sample "
            "can be downloaded." % SAMPLE_ID
        )


def _read_json_file(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def check_port_free(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    try:
        sock.connect(("127.0.0.1", port))
        busy = True
    except OSError:
        busy = False
    finally:
        sock.close()
    if busy:
        raise VCError(
            "Port %d is already in use (another voice changer or program). Close it, or change PORT "
            "in easy/config.env." % port
        )


def run_setup(lock_fd):
    if not os.path.exists(SETUP_SCRIPT):
        raise VCError("easy/setup.sh is missing, so the voice changer cannot be prepared.")
    say("Checking the voice changer install (the first run takes a while)...")
    proc = spawn_owned(
        ["bash", SETUP_SCRIPT],
        cwd=EASY_DIR,
        env=os.environ.copy(),
        stdin=subprocess.DEVNULL,
        pass_fds=(lock_fd,),
    )
    code = wait_owned(proc)
    if code != 0:
        raise VCError("Setup did not finish (exit %s). Read the messages above, then start again." % code)


def ensure_config_file():
    if not os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "w", encoding="utf-8") as handle:
            handle.write(CONFIG_TEMPLATE)


class Session(object):
    def __init__(self):
        self.server = None
        self.token = None
        self.ready_path = None
        self.base = None
        self.capture_requested = False
        self.lock_fd = None


def start_server(cfg, sess):
    os.makedirs(DATA_DIR, exist_ok=True)
    sess.token = uuid.uuid4().hex
    sess.ready_path = os.path.join(DATA_DIR, "ready.%s" % sess.token)
    env = os.environ.copy()
    env["VC_HEADLESS"] = "1"
    env["VC_FORCE_CPU"] = "1"  # RVC torch on CPU: hubert hits ops MPS lacks (see server.log)
    env["VC_READY_FILE"] = sess.ready_path
    env["PYTHONPATH"] = SERVER_DIR
    env["VC_PARENT_PID"] = str(os.getpid())  # server stops itself if this supervisor dies
    argv = [VENV_PYTHON, SERVER_SCRIPT] + SERVER_HEADLESS_ARGS + ["-p", str(cfg["PORT"]), "--host", "127.0.0.1"]
    with open(SERVER_LOG, "ab") as log:
        log.write(("\n--- launch %s ---\n" % time.strftime("%Y-%m-%d %H:%M:%S")).encode("utf-8"))
        log.flush()
    sess.server = spawn_logged(argv, cwd=DATA_DIR, env=env, pass_fds=(sess.lock_fd,))


def wait_server_ready(cfg, sess):
    deadline = time.time() + READY_TIMEOUT_S
    while True:
        if sess.server.poll() is not None:
            print_log_tail()
            raise VCError("The voice changer server stopped while starting (exit %s)." % sess.server.returncode)
        data = _read_json_file(sess.ready_path)
        if (
            isinstance(data, dict)
            and data.get("token") == sess.token
            and data.get("pid") == sess.server.pid
            and data.get("port") == cfg["PORT"]
        ):
            return
        if time.time() > deadline:
            raise VCError("The voice changer server did not start within %d seconds." % int(READY_TIMEOUT_S))
        time.sleep(0.2)


def find_device(info, key, index):
    for device in _devices(info, key):
        if device.get("index") == index:
            return device
    raise VCError("A selected audio device disappeared. Unplug/replug it and start again.")


def offer_blackhole_install(message):
    if not sys.stdin.isatty():
        raise VCError(message)
    say(message)
    try:
        answer = input("Install BlackHole now with Homebrew? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    if answer not in ("y", "yes"):
        raise VCError("BlackHole 2ch is needed. Install it with: brew install --cask blackhole-2ch")
    try:
        code = subprocess.call(BREW_INSTALL_CMD)  # inherits the terminal so Homebrew can ask for the password
    except OSError:
        raise VCError("Homebrew (brew) was not found. Install Homebrew, then run: brew install --cask blackhole-2ch")
    if code == 0:
        raise VCError(
            "BlackHole 2ch was installed. macOS may need you to log out and back in (or restart) before it "
            "shows up. Then start the launcher again."
        )
    raise VCError("Homebrew could not install BlackHole (exit %s). Run: brew install --cask blackhole-2ch" % code)


def choose_devices(info, cfg):
    try:
        return pick_devices(info, cfg["MIC_NAME"], cfg["OUT_NAME"])
    except VCError as err:
        if err.code == BLACKHOLE_MISSING_CODE:
            offer_blackhole_install(str(err))
        raise


def probe_rate_ok(in_index, out_index, rate):
    proc = spawn_logged([VENV_PYTHON, PROBE_SCRIPT, str(in_index), str(out_index), str(rate)], cwd=EASY_DIR)
    return wait_owned(proc, timeout=RATE_PROBE_TIMEOUT_S) == 0


def apply_settings(base, cfg, picked, rate, chunk):
    steps = [
        ("modelSlotIndex", SLOT_INDEX),
        ("gpu", 0),
        ("f0Detector", "rmvpe_onnx"),
        ("tran", cfg["PITCH"]),
        ("serverReadChunkSize", chunk),
        ("serverAudioSampleRate", rate),
        ("inputSampleRate", rate),
        ("outputSampleRate", rate),
        ("serverInputDeviceId", picked["in_index"]),
        ("serverOutputDeviceId", picked["out_index"]),
    ]
    for key, val in steps:
        update_setting(base, key, val)
    info = get_info(base)
    check_settings(info, steps)
    check_slot_sample(info)


def make_fixture(rate, chunk):
    proc = spawn_logged([VENV_PYTHON, FIXTURE_SCRIPT, str(rate), FIXTURE_PATH, str(chunk)], cwd=EASY_DIR)
    if wait_owned(proc, timeout=FIXTURE_TIMEOUT_S) != 0:
        raise VCError("Could not prepare the test audio. Details: easy/server.log")


def decode_converted(reply):
    """Strictly decode one /test reply: base64 (validate=True) of little-endian int16 PCM."""
    if not isinstance(reply, dict) or "changedVoiceBase64" not in reply:
        raise VCError("the server did not return converted audio for a test block. Details: easy/server.log")
    text = reply["changedVoiceBase64"]
    if not isinstance(text, str):
        raise VCError("the converted audio is not a base64 string.")
    try:
        out = base64.b64decode(text, validate=True)
    except ValueError:
        raise VCError("the converted audio is not valid base64.")
    if len(out) % 2:
        raise VCError("the converted audio has an odd byte count.")
    return list(struct.unpack("<%dh" % (len(out) // 2), out))


def convert_block(base, samples):
    payload = {
        "timestamp": int(time.time() * 1000),
        "buffer": base64.b64encode(struct.pack("<%dh" % len(samples), *samples)).decode("ascii"),
    }
    raw = http_request(base, "POST", "/test", body=payload, timeout=PROBE_BLOCK_TIMEOUT_S)
    try:
        reply = json.loads(raw.decode("utf-8"))
    except ValueError:
        reply = None
    return decode_converted(reply)


def speech_probe(cfg, base, rate, chunk):
    """Send PROBE_BLOCKS speech blocks through /test.

    Correctness is checked first (failures never trigger a retry). Then the real-time gate: wall time per
    call, measured around the POST including decode, must beat one block for >= 90% of post-warm-up calls.
    """
    make_fixture(rate, chunk)
    with open(FIXTURE_PATH, "rb") as handle:
        raw = handle.read()
    usable = len(raw) // 2
    audio = struct.unpack("<%dh" % usable, raw[: usable * 2])
    size = block_samples(chunk, rate)
    if usable < PROBE_BLOCKS * size:
        raise VCError("the test audio is too short for the conversion check.")
    blocks = []
    inputs = []
    durations = []
    for index in range(PROBE_BLOCKS):
        started = time.monotonic()
        sent = audio[index * size:(index + 1) * size]
        inputs.append(list(sent))
        blocks.append(convert_block(base, sent))
        durations.append(time.monotonic() - started)
    try:
        check_probe_output(blocks, expected_len=size, warmup=WARMUP_BLOCKS, inputs=inputs)
    except VCError as err:
        raise VCError("Conversion check failed: %s Details: easy/server.log" % err)
    check_probe_latency(durations, size / float(rate), warmup=WARMUP_BLOCKS)


def _server_alive_or_fail(sess):
    if sess.server.poll() is not None:
        print_log_tail()
        raise VCError("The voice changer server stopped unexpectedly (exit %s)." % sess.server.returncode)


def wait_streams_open(sess, base, picked, rate):
    started = time.time()
    while True:
        _server_alive_or_fail(sess)
        stats = read_stats(base)
        if stats.get("streamsOpen"):
            return
        if time.time() - started > CAPTURE_START_TIMEOUT_S:
            reason = stats.get("lastError") or "no error reported"
            raise VCError(
                "Audio did not start: %s. Input '%s', output '%s', %d Hz. Details: easy/server.log"
                % (reason, picked["in_name"], picked["out_name"], rate)
            )
        time.sleep(POLL_S)


def report_state(state, stats, picked, mode):
    """Print one friendly line for a state. mode is 'window' (end of speak window) or 'monitor'."""
    if state == "verified":
        say("VERIFIED: converted voice is reaching '%s'." % picked["out_name"])
    elif state == "streams_closed":
        reason = stats.get("lastError") or "no error reported"
        raise VCError("The audio streams closed: %s. Details: easy/server.log" % reason)
    elif state == "no_frames":
        say("WARNING: audio streams are open but no audio is moving. Details: easy/server.log")
    elif state == "mic_present_output_silent":
        say("WARNING: the microphone is heard, but the converted output is silent. Details: easy/server.log")
    elif state == "streams_open_mic_silent":
        if mode == "window":
            say(
                "Running, but no microphone signal yet. Say something to verify. If nothing changes, check that "
                "Terminal is allowed under System Settings > Privacy & Security > Microphone."
            )
        else:
            say(
                "No microphone signal in the last 10 seconds. If you expected sound, check that Terminal is allowed "
                "under System Settings > Privacy & Security > Microphone."
            )
    else:
        say("Running. Say something to verify.")


def watch_capture(sess, base, picked):
    say("Speak now for 10 seconds to verify the voice changer.")
    window = []
    end = time.time() + SPEAK_WINDOW_S
    while time.time() < end:
        _server_alive_or_fail(sess)
        window.append(read_stats(base))
        time.sleep(POLL_S)
    state = classify_audio(window)
    report_state(state, window[-1] if window else {}, picked, "window")
    previous = state
    buffer = window[-MONITOR_BUFFER:]
    next_check = time.time() + CLASSIFY_EVERY_S
    while True:
        _server_alive_or_fail(sess)
        buffer.append(read_stats(base))
        buffer = buffer[-MONITOR_BUFFER:]
        if time.time() >= next_check:
            next_check = time.time() + CLASSIFY_EVERY_S
            state = classify_audio(buffer)
            if state != previous:
                report_state(state, buffer[-1], picked, "monitor")
                previous = state
        time.sleep(POLL_S)


def teardown(sess):
    """Best-effort stop: serverAudioStated=0 (2 s), owned groups TERM -> 5 s -> KILL -> reap, ready file removed."""
    if sess.capture_requested and sess.base:
        try:
            update_setting(sess.base, "serverAudioStated", 0, timeout=2.0)
        except Exception:
            pass
    stop_many(list(_OWNED), grace=GRACE_S)
    if sess.ready_path and os.path.exists(sess.ready_path):
        try:
            os.remove(sess.ready_path)
        except OSError:
            pass


def settle_and_probe(cfg, base, picked, rate):
    """Apply settings and run the speech probe. A latency failure retries the WHOLE sequence with CHUNK doubled
    (cap MAX_AUTO_CHUNK). Any other failure, and a configured CHUNK above the cap, is raised unchanged."""
    chunk = cfg["CHUNK"]
    while True:
        apply_settings(base, cfg, picked, rate, chunk)
        say("Checking that voice conversion works (this can take a moment)...")
        try:
            speech_probe(cfg, base, rate, chunk)
            return chunk
        except VCError as err:
            larger = next_chunk_after_slow(chunk) if err.code == TOO_SLOW_CODE else None
            if larger is None:
                raise
            say("This Mac needs a larger audio buffer; using CHUNK=%d (a little more delay)." % larger)
            chunk = larger


def run_session(cfg, sess):
    port = cfg["PORT"]
    check_port_free(port)
    run_setup(sess.lock_fd)
    start_server(cfg, sess)
    wait_server_ready(cfg, sess)
    base = "http://127.0.0.1:%d" % port
    sess.base = base
    info = get_info(base)
    picked = choose_devices(info, cfg)
    in_dev = find_device(info, "serverAudioInputDevices", picked["in_index"])
    out_dev = find_device(info, "serverAudioOutputDevices", picked["out_index"])
    rate = pick_rate(in_dev, out_dev, probe_rate_ok)
    settle_and_probe(cfg, base, picked, rate)
    sess.capture_requested = True
    update_setting(base, "serverAudioStated", 1)
    wait_streams_open(sess, base, picked, rate)
    say(ready_message(cfg["OUT_NAME"], picked["out_name"]))
    watch_capture(sess, base, picked)


def cmd_run():
    ensure_config_file()
    cfg = load_config(CONFIG_PATH)
    lock = acquire_lock(LOCK_PATH)
    sess = Session()
    sess.lock_fd = lock.fileno()  # handed to setup.sh and the server (pass_fds) so the lock outlives a SIGKILLed supervisor
    install_signal_handlers()
    try:
        run_session(cfg, sess)
    finally:
        teardown(sess)
        lock.release()
    return 0


def main(argv):
    if argv[1:] != ["run"]:
        say("Usage: python3 easy/vc_easy.py run")
        return 2
    try:
        return cmd_run()
    except StopRequested:
        say("Voice changer stopped.")
        return 0
    except KeyboardInterrupt:
        say("Voice changer stopped.")
        return 0
    except VCError as err:
        say(str(err))
        if err.code != "locked":
            say(LOG_HINT)
        return 1
    except Exception as err:  # never show a traceback to the user
        note_unexpected(err)
        say("Something unexpected went wrong: %s" % err)
        say(LOG_HINT)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
