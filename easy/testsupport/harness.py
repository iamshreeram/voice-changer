"""Shared helpers for the integration tests (easy/test_integration_*.py).

Stdlib only. Nothing here edits production code. Temp layouts live under /tmp, and the
real repo is only read (copied from), never written. Process groups are always
killed in addCleanup, so a failing assertion cannot leave servers behind.
"""
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

TESTSUPPORT_DIR = os.path.dirname(os.path.abspath(__file__))
EASY_DIR = os.path.dirname(TESTSUPPORT_DIR)
REPO_DIR = os.path.dirname(EASY_DIR)
SERVER_DIR = os.path.join(REPO_DIR, "server")
SERVER_SCRIPT = os.path.join(SERVER_DIR, "MMVCServerSIO.py")
REAL_VENV = os.path.join(EASY_DIR, ".venv")
VENV_PY = os.path.join(REAL_VENV, "bin", "python")
REAL_DATA = os.path.join(EASY_DIR, "data")
FAKE_SERVER_SRC = os.path.join(TESTSUPPORT_DIR, "fake_server.py")
MIC_NAME = "MacBook Pro Microphone"
SPEAKER_NAME = "MacBook Pro Speakers"
SAMPLE_ID = "Tsukuyomi-chan_o"

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy
_CAPTURE_CODE = r'''
import json
import sounddevice as sd
hostapis = sd.query_hostapis()
inputs, outputs = [], []
for position, dev in enumerate(sd.query_devices()):
    index = dev.get("index", position)
    base = {
        "index": index,
        "name": dev["name"],
        "hostAPI": hostapis[dev["hostapi"]]["name"],
        "maxInputChannels": dev["max_input_channels"],
        "maxOutputChannels": dev["max_output_channels"],
        "default_samplerate": dev["default_samplerate"],
        "available_samplerates": [],
    }
    if dev["max_input_channels"] > 0:
        inputs.append(dict(base, kind="audioinput"))
    if dev["max_output_channels"] > 0:
        outputs.append(dict(base, kind="audiooutput"))
print(json.dumps({"serverAudioInputDevices": inputs, "serverAudioOutputDevices": outputs}))
'''
_DEVICE_CACHE = {}


def venv_ready():
    return os.path.exists(VENV_PY)


def capture_devices():
    """The real local device lists in the server's /info shape, read with the venv's sounddevice."""
    if "info" not in _DEVICE_CACHE:
        result = subprocess.run([VENV_PY, "-c", _CAPTURE_CODE], capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError("device capture failed: %s" % result.stderr[-500:])
        _DEVICE_CACHE["info"] = json.loads(result.stdout.strip().splitlines()[-1])
    return _DEVICE_CACHE["info"]


def find_device(info, key, name):
    for dev in info[key]:
        if dev["name"] == name:
            return dev
    raise KeyError("%s has no device named %r" % (key, name))


def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


def http(port, method, path, form=None, timeout=5.0):
    """Return (status, body_bytes). Connection failures raise OSError."""
    data = None
    headers = {}
    if form is not None:
        data = urllib.parse.urlencode(form).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, headers=headers, method=method)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def get_info(port, timeout=5.0):
    status, body = http(port, "GET", "/info", timeout=timeout)
    return status, (json.loads(body.decode("utf-8")) if status == 200 else None)


def port_listening(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    try:
        sock.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def lsof_listeners(port):
    result = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN"], capture_output=True, text=True, timeout=20
    )
    return [line for line in result.stdout.splitlines()[1:] if line.strip()]


def wait_until(predicate, timeout, interval=0.1):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    return predicate()


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def pid_alive(pid):
    """True only for a live process we can signal. EPERM means another user's pid (reused), so it is not ours."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def command_of(pid):
    try:
        result = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def kill_marked(pid, marker):
    """SIGKILL pid's process group only if pid is alive AND its command line contains marker (our temp root).

    Stale pids read from ready/mark files can be reused by unrelated processes; those are never signalled.
    """
    if not pid_alive(pid) or marker not in command_of(pid):
        return
    try:
        kill_group(os.getpgid(pid))
    except ProcessLookupError:
        pass


def read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def lock_is_free(lock_path):
    """True if nobody holds the flock. Never unlinks the lock file."""
    if not os.path.exists(lock_path):
        return True
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def make_data_copy(dest, catalogs=True):
    """A temp copy of easy/data (the real data dir is never written). catalogs=False drops the sample catalogs."""
    os.makedirs(dest, exist_ok=True)
    for name in os.listdir(REAL_DATA):
        src = os.path.join(REAL_DATA, name)
        if name.startswith("samples_0004_") and not catalogs:
            continue
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dest, name))
        else:
            shutil.copy(src, os.path.join(dest, name))
    for name in ("pretrain", "model_dir", "tmp_dir", "upload_dir", "logs"):
        os.makedirs(os.path.join(dest, name), exist_ok=True)
    return dest


class RealServer(object):
    """The real server/MMVCServerSIO.py started with --headless 1 in a private cwd, in its own session."""

    def __init__(self, owner, cwd, port, log_path):
        self.cwd = cwd
        self.port = port
        self.log_path = log_path
        self.token = uuid.uuid4().hex
        self.ready_path = os.path.join(cwd, "ready.%s" % self.token)
        self.proc = None
        owner.addCleanup(self.cleanup)

    def start(self, extra_env=None):
        env = dict(os.environ)
        env.update({"VC_HEADLESS": "1", "VC_READY_FILE": self.ready_path, "PYTHONPATH": SERVER_DIR})
        env.update(extra_env or {})
        argv = [VENV_PY, SERVER_SCRIPT, "--headless", "1", "-p", str(self.port), "--host", "127.0.0.1"]
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(
                argv, cwd=self.cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        return self.proc

    def ready_data(self):
        return read_json(self.ready_path)

    def cleanup(self):
        if self.proc is not None and self.proc.poll() is None:
            kill_group(self.proc.pid)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if self.proc is not None and group_alive(self.proc.pid):
            kill_group(self.proc.pid)


class Run(object):
    """One supervisor (or wrapper) process. Its output goes to a file so polling never blocks."""

    def __init__(self, proc, out_path):
        self.proc = proc
        self.out_path = out_path

    def text(self):
        try:
            with open(self.out_path, "r", encoding="utf-8", errors="replace") as handle:
                return handle.read()
        except OSError:
            return ""

    def waitfor(self, needle, timeout):
        return wait_until(lambda: needle in self.text(), timeout, interval=0.2)

    def wait_for_or_exit(self, needle, timeout):
        """True once needle is printed; False as soon as the process exits without it, or at timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if needle in self.text():
                return True
            if self.proc.poll() is not None:
                return needle in self.text()
            time.sleep(0.2)
        return needle in self.text()

    def wait(self, timeout):
        """Exit code, or None if still running after timeout (the process is NOT killed here)."""
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def signal(self, sig):
        try:
            os.kill(self.proc.pid, sig)
        except ProcessLookupError:
            pass


class Layout(object):
    """A temp copy of the supervisor layout under '/tmp/vc layout XXXX' (the path has a space).

    easy/: copies of vc_easy.py, probe_rate.py, make_fixture.py; a COPIED config.env; a fake setup.sh;
           .venv symlinked to the real venv. server/: the fake server (as MMVCServerSIO.py) and test.wav.
    The fake server is the only server this layout can launch.
    """

    def __init__(self, owner, mic=MIC_NAME, out=SPEAKER_NAME, port=None, chunk=64, pitch=0, config_text=None):
        self.owner = owner
        self.root = tempfile.mkdtemp(prefix="vc layout ", dir="/tmp")
        self.easy = os.path.join(self.root, "easy")
        self.server = os.path.join(self.root, "server")
        self.bin = os.path.join(self.root, "bin")
        self.data = os.path.join(self.easy, "data")
        self.lock_path = os.path.join(self.easy, ".lock")
        self.port = port or free_port()
        self.runs = []
        self.setup_pid_file = os.path.join(self.root, "setup.pid")
        self.sleep_pid_file = os.path.join(self.root, "sleep.pid")
        self.fake_log = os.path.join(self.root, "fake_requests.jsonl")
        self.fake_mark = os.path.join(self.root, "fake_started")
        self.fake_control = os.path.join(self.root, "fake_control.json")
        self.brew_marker = os.path.join(self.root, "brew_called")
        self.devices_path = os.path.join(self.root, "devices.json")
        owner.addCleanup(self.cleanup)
        for path in (self.easy, self.server, self.bin):
            os.makedirs(path)
        for name in ("vc_easy.py", "probe_rate.py", "make_fixture.py"):
            shutil.copy(os.path.join(EASY_DIR, name), self.easy)
        os.symlink(REAL_VENV, os.path.join(self.easy, ".venv"))
        shutil.copy(os.path.join(SERVER_DIR, "test.wav"), self.server)
        shutil.copy(FAKE_SERVER_SRC, os.path.join(self.server, "MMVCServerSIO.py"))
        with open(self.devices_path, "w", encoding="utf-8") as handle:
            json.dump(capture_devices(), handle)
        self.write_config(
            config_text
            if config_text is not None
            else "PORT=%d\nMIC_NAME=%s\nOUT_NAME=%s\nCHUNK=%d\nPITCH=%d\n" % (self.port, mic, out, chunk, pitch)
        )
        self.write_brew_stub()
        self.write_setup(SETUP_OK)
        self.env = dict(os.environ)
        for key in ("VC_HEADLESS", "VC_READY_FILE"):
            self.env.pop(key, None)
        self.env["PATH"] = self.bin + os.pathsep + os.environ.get("PATH", "")
        self.env.update(
            {
                "FAKE_DEVICES": self.devices_path,
                "FAKE_LOG": self.fake_log,
                "FAKE_MARK": self.fake_mark,
                "FAKE_CONTROL": self.fake_control,
                "FAKE_SETUP_PID": self.setup_pid_file,
                "FAKE_SLEEP_PID": self.sleep_pid_file,
            }
        )

    def write_config(self, text):
        with open(os.path.join(self.easy, "config.env"), "w", encoding="utf-8") as handle:
            handle.write(text)

    def write_setup(self, body):
        path = os.path.join(self.easy, "setup.sh")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body)

    def write_brew_stub(self):
        # If the supervisor ever runs brew, this stub leaves a marker. It fails on purpose.
        path = os.path.join(self.bin, "brew")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\necho called >> '%s'\nexit 1\n" % self.brew_marker)
        os.chmod(path, 0o755)

    def fake(self, **values):
        """Set FAKE_* switches for the next launches (READY=normal, OUT=speech, ...)."""
        for key, val in values.items():
            self.env["FAKE_" + key.upper()] = str(val)

    def set_control(self, **values):
        """Switch mic/out states of an already running fake server (read on every request)."""
        current = read_json(self.fake_control) or {}
        current.update(values)
        tmp = self.fake_control + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(current, handle)
        os.replace(tmp, self.fake_control)

    def launch(self, env=None, code=None):
        out_path = os.path.join(self.root, "run%d.out" % len(self.runs))
        argv = [sys.executable, "-c", code] if code else [sys.executable, os.path.join(self.easy, "vc_easy.py"), "run"]
        run_env = dict(self.env)
        run_env.update(env or {})
        with open(out_path, "wb") as out:
            proc = subprocess.Popen(
                argv, cwd=self.root, env=run_env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        run = Run(proc, out_path)
        self.runs.append(run)
        return run

    def wrapper_code(self, **attrs):
        """Code for `python -c`: imports the copied vc_easy, applies module overrides, runs `run`."""
        lines = ["import sys", "sys.path.insert(0, %r)" % self.easy, "import vc_easy"]
        for key, val in attrs.items():
            lines.append("vc_easy.%s = %r" % (key, val))
        lines.append("sys.exit(vc_easy.main(['vc_easy.py', 'run']))")
        return "\n".join(lines)

    def fake_requests(self):
        try:
            with open(self.fake_log, "r", encoding="utf-8") as handle:
                return [json.loads(line) for line in handle if line.strip()]
        except OSError:
            return []

    def fake_start_count(self):
        """How many fake servers were launched in this layout (one line per start in the mark file)."""
        try:
            with open(self.fake_mark, "r", encoding="utf-8") as handle:
                return len([line for line in handle if line.strip()])
        except OSError:
            return 0

    def settings_order(self):
        """Every POST /update_settings as (key, val) in the order the supervisor sent them."""
        return [(r["form"]["key"], r["form"]["val"]) for r in self.fake_requests() if r.get("form")]

    def events(self, name):
        """Fake-server events (for example 'streams_open', 'parent_gone') with their timestamps."""
        return [r for r in self.fake_requests() if r.get("event") == name]

    def posted(self, key):
        """Values posted to /update_settings for `key`, in order."""
        return [r["form"]["val"] for r in self.fake_requests() if r.get("form") and r["form"].get("key") == key]

    def server_pids(self):
        pids = []
        try:
            with open(self.fake_mark, "r", encoding="utf-8") as handle:
                pids.extend(int(line) for line in handle if line.strip().isdigit())
        except OSError:
            pass
        if os.path.isdir(self.data):
            for name in os.listdir(self.data):
                if name.startswith("ready."):
                    data = read_json(os.path.join(self.data, name))
                    if isinstance(data, dict) and isinstance(data.get("pid"), int):
                        pids.append(data["pid"])
        return pids

    def cleanup(self):
        try:
            for run in self.runs:
                if run.proc.poll() is None:
                    kill_group(run.proc.pid)  # our own Popen, started with start_new_session
                    try:
                        run.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
            # Fake server / setup groups survive a SIGKILLed supervisor; the sleep child shares the setup group.
            for pid in self.server_pids() + read_pid_files(self.setup_pid_file):
                kill_marked(pid, self.root)
        finally:
            shutil.rmtree(self.root, ignore_errors=True)


def read_pid_files(*paths):
    pids = []
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                pids.append(int(handle.read().strip()))
        except (OSError, ValueError):
            pass
    return pids


SETUP_OK = "#!/bin/sh\necho 'fake setup: ok'\nexit 0\n"
SETUP_FAIL = "#!/bin/sh\necho 'fake setup: pip install failed' >&2\nexit 1\n"
SETUP_SLEEP = (
    "#!/bin/sh\n"
    "echo $$ > \"$FAKE_SETUP_PID\"\n"
    "sleep 300 &\n"
    "echo $! > \"$FAKE_SLEEP_PID\"\n"
    "wait\n"
)
