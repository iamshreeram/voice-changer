#!/bin/bash
#
# Voice Changer - root bootstrap for macOS on Apple Silicon.
#
# Usage:
#   bash setup.sh [--extra-voices] [--yes]
#   bash setup.sh --help
#
#   --extra-voices  also download the optional extra voice files (files only;
#                   the app does not load them yet)
#   --yes           allow "brew install uv" without asking, if uv is missing
#   -h, --help      show usage and exit
#
# What it does: checks macOS + Apple Silicon, finds python3 (>= 3.8) and uv,
# takes an exclusive lock on easy/.lock, runs easy/setup.sh (core setup), then
# optionally easy/get_models_standalone.sh --no-install --extra-voices, and
# finally prints how to start the voice changer.
# Each step runs under easy/.lock, which is held until the whole process group of
# that step is gone. Signals sent to this script are forwarded to the running step.
# It never runs sudo, never installs Homebrew, and only runs "brew install uv"
# with consent.
#
# Supported platform: macOS on Apple Silicon (Darwin / arm64) only.
# Written for the macOS system bash 3.2.
#
# Exit codes:
#   0      success
#   1      failure (platform, python, uv, or core setup failed)
#   2      usage error (unknown option)
#   3      core setup fine, but the optional extra voices failed (banner printed)
#   4      busy: another setup or the voice changer holds easy/.lock
#   128+N  cancelled by signal N
#
# TEST-ONLY overrides (not for normal use):
#   VC_EXTRA_PATH   replaces the default directories prepended to PATH
#   VC_HAL_DIR      replaces /Library/Audio/Plug-Ins/HAL (BlackHole driver check)
#   VC_KILL_GRACE   seconds before SIGKILL when cancelling (default 10)

# CDPATH must never affect cd in this script (see the repository root section).
unset CDPATH

usage() {
    cat <<'USAGE'
Usage: bash setup.sh [--extra-voices] [--yes]

  --extra-voices  also download the optional extra voice files (files only;
                  the app does not load them yet)
  --yes           allow "brew install uv" without asking, if uv is missing
  -h, --help      show this help and exit

Run it from anywhere; the repository is found from this script's own path.
Exit codes: 0 ok, 1 failure, 2 usage error, 3 extra voices failed (core OK),
            4 busy (lock held), 128+N cancelled by signal N.
USAGE
}

# Ctrl-C / TERM / HUP. While a lock helper runs, the signal is forwarded to it
# (it stops the whole step group). locked_run then returns the cancel status only
# after the helper has exited. With no helper running (e.g. at the consent prompt)
# the script exits at once. The first signal received sets the cancel status.
# Start handshake (signal-independent: file markers, no signal is used): the lock helper creates a READY
# file once its handlers and lock are in place, then waits for a GO file. The
# helper starts the step only after GO and only if no cancel was recorded and its
# parent is still this script (checked by pid). A signal that arrives before READY
# is recorded by the trap and forwarded to the helper once READY exists, so an
# early Ctrl-C stops the step before it starts, whatever the inherited dispositions.
CANCEL_CODE=""
PENDING_SIGNAL=""
HELPER_PID=""
HELPER_READY=0
FORWARDED=0
LOCK_RUN_ACTIVE=0

# Forwards the first cancel signal to the helper, once it is ready. Idempotent.
deliver_pending() {
    if [ "$HELPER_READY" -eq 1 ] && [ -n "$HELPER_PID" ] && [ -n "$PENDING_SIGNAL" ] && [ "$FORWARDED" -eq 0 ]; then
        FORWARDED=1
        kill -s "$PENDING_SIGNAL" "$HELPER_PID" 2>/dev/null
    fi
    return 0
}

on_cancel() {
    if [ -z "$CANCEL_CODE" ]; then
        CANCEL_CODE="$2"
        PENDING_SIGNAL="$1"
        if [ "$LOCK_RUN_ACTIVE" -ne 1 ]; then
            echo "cancelled"
            exit "$CANCEL_CODE"
        fi
        deliver_pending
    elif [ "$HELPER_READY" -eq 1 ] && [ -n "$HELPER_PID" ]; then
        kill -s "$1" "$HELPER_PID" 2>/dev/null
    fi
    return 0
}
trap 'on_cancel INT 130' INT
trap 'on_cancel TERM 143' TERM
trap 'on_cancel HUP 129' HUP

# Runs a command under the exclusive lock easy/.lock. The lock is held until the
# whole process group of the command is gone. Exit 75 means the lock is busy.
# The helper runs in the background so that a trapped signal sent to this script
# is handled while it runs; the wait loop returns only after the helper has exited.
locked_run() {
    HELPER_PID=""
    HELPER_READY=0
    FORWARDED=0
    LOCK_RUN_ACTIVE=1
    # Private folder (mode 700) for the READY and GO marker files. Removed below on every exit.
    # Absolute path: the tests run the script with a PATH that holds only the stubs (see C8).
    HS_DIR=$(/usr/bin/mktemp -d 2>/dev/null) || HS_DIR=""
    if [ -z "$HS_DIR" ]; then
        LOCK_RUN_ACTIVE=0
        echo "cannot create a private temp folder for the step handshake"
        return 1
    fi
    READY_FILE="$HS_DIR/ready"
    GO_FILE="$HS_DIR/go"
    "$PYBIN" -c '
import fcntl, os, signal, subprocess, sys, time

lock_path = sys.argv[1]
ready_path = sys.argv[2]
go_path = sys.argv[3]
wrapper_pid = int(sys.argv[4])
cmd = sys.argv[5:]
try:
    grace = float(os.environ.get("VC_KILL_GRACE", "10"))
except ValueError:
    grace = 10.0
state = {"sig": None, "t": None, "pgid": None}


def signal_group(sig):
    if state["pgid"] is None:
        return
    try:
        os.killpg(state["pgid"], sig)
    except ProcessLookupError:
        pass


def group_alive():
    if state["pgid"] is None:
        return False
    try:
        os.killpg(state["pgid"], 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def on_signal(signum, frame):
    if state["sig"] is None:
        state["sig"] = signum
        state["t"] = time.time()
    signal_group(signum)


for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, on_signal)

fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit(75)


def abort(code, msg):
    os.close(fd)
    if msg:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
    sys.exit(code)


def drop_handshake():
    # Remove the private handshake folder (READY, GO, then the folder). Errors are ignored.
    folder = os.path.dirname(ready_path)
    for path in (ready_path, go_path):
        try:
            os.remove(path)
        except OSError:
            pass
    try:
        os.rmdir(folder)
    except OSError:
        pass


def gate_problem():
    if state["sig"] is not None:
        return 128 + state["sig"], None
    if os.getppid() != wrapper_pid:
        drop_handshake()
        return 1, "the setup wrapper went away before the step was released; the step was not started"
    return None, None


# Start handshake: the lock and the handlers are in place, so announce READY. The step
# starts only after the GO file of the wrapper, and never after a cancel or a dead wrapper.
try:
    open(ready_path, "w").close()
except OSError as exc:
    abort(1, "cannot create the handshake marker: %s" % exc)
deadline = time.monotonic() + 60
while not os.path.exists(go_path):
    code, msg = gate_problem()
    if code is not None:
        abort(code, msg)
    if time.monotonic() >= deadline:
        drop_handshake()
        abort(1, "no start signal from the setup wrapper within 60 s; the step was not started")
    time.sleep(0.01)
code, msg = gate_problem()
if code is not None:
    abort(code, msg)
# GO passed the gates: the helper removes its handshake folder itself, then starts the step.
drop_handshake()
try:
    child = subprocess.Popen(cmd, start_new_session=True)
except OSError as exc:
    sys.stderr.write("cannot start %s: %s\n" % (cmd[0], exc))
    os.close(fd)
    sys.exit(127)
state["pgid"] = child.pid
if state["sig"] is not None:
    signal_group(state["sig"])

rc = None
leftover_since = None
term_at = None
next_warn = None
termed = False
killed = False
while True:
    if rc is None:
        rc = child.poll()
    alive = group_alive()
    if rc is not None and not alive:
        break
    now = time.time()
    if state["sig"] is not None:
        if not killed and now >= state["t"] + grace:
            signal_group(signal.SIGKILL)
            killed = True
            next_warn = now + 5
    elif rc is not None:
        if leftover_since is None:
            leftover_since = now
        if not termed and now - leftover_since >= 60:
            signal_group(signal.SIGTERM)
            termed = True
            term_at = now
        if termed and not killed and now - term_at >= grace:
            signal_group(signal.SIGKILL)
            killed = True
            next_warn = now + 5
    if killed and alive and now >= next_warn:
        sys.stderr.write("still waiting for processes of the setup step to exit; the lock stays held\n")
        sys.stderr.flush()
        next_warn = now + 5
    time.sleep(0.05)

if state["sig"] is not None:
    code = 128 + state["sig"]
elif rc < 0:
    code = 128 - rc
else:
    code = rc
os.close(fd)
sys.exit(code)
' "$REPO/easy/.lock" "$READY_FILE" "$GO_FILE" "$$" "$@" <&0 &
    HELPER_PID=$!
    # Until READY exists (or the helper has exited) only record signals: the trap runs
    # between the 20 ms sleeps. Nothing is forwarded before the helper's handlers exist.
    while kill -0 "$HELPER_PID" 2>/dev/null && [ ! -e "$READY_FILE" ]; do
        sleep 0.02
    done
    if [ -e "$READY_FILE" ]; then
        HELPER_READY=1
        deliver_pending
        : > "$GO_FILE"
    fi
    while kill -0 "$HELPER_PID" 2>/dev/null; do
        deliver_pending
        wait "$HELPER_PID" 2>/dev/null
    done
    # A trapped signal can end a wait early, so the status is read from this final wait.
    wait "$HELPER_PID" 2>/dev/null
    LOCK_RC=$?
    HELPER_PID=""
    LOCK_RUN_ACTIVE=0
    # The helper has normally removed the folder already after GO; rm -rf is silent when it is gone.
    rm -rf -- "$HS_DIR"
    if [ -n "$CANCEL_CODE" ]; then
        return "$CANCEL_CODE"
    fi
    return "$LOCK_RC"
}

# Sets UV_PATH and UV_VER. Returns 0 usable, 1 not found, 2 found but "--version" fails.
check_uv() {
    UV_PATH=$(command -v uv 2>/dev/null)
    if [ -z "$UV_PATH" ]; then
        return 1
    fi
    if UV_VER=$("$UV_PATH" --version 2>/dev/null); then
        return 0
    fi
    return 2
}

# ---------------------------------------------------------------- arguments
EXTRA_VOICES=0
ASSUME_YES=0
for ARG in "$@"; do
    case "$ARG" in
        -h|--help) usage; exit 0 ;;
        --extra-voices) EXTRA_VOICES=1 ;;
        --yes) ASSUME_YES=1 ;;
        *) echo "unknown option: $ARG"; usage; exit 2 ;;
    esac
done

# ---------------------------------------------------------------- repo root
# cd searches CDPATH unless it is unset, and then prints the path it found. Keep
# REPO clean: the cd output goes to /dev/null, and "--" protects odd folder names.
REPO=$(cd -- "$(dirname -- "$0")" >/dev/null 2>&1 && pwd -P)
if [ -z "$REPO" ] || [ ! -d "$REPO" ]; then
    echo "cannot find the repository folder"
    exit 1
fi
cd "$REPO" || { echo "cannot enter the repository folder: $REPO"; exit 1; }

# ---------------------------------------------------------------- platform
echo "==> Checking the platform"
OS_NAME=$(uname -s)
if [ "$OS_NAME" != "Darwin" ]; then
    echo "unsupported OS: $OS_NAME. Voice Changer setup supports macOS on Apple Silicon only."
    exit 1
fi
ARCH=$(uname -m)
if [ "$ARCH" != "arm64" ]; then
    echo "unsupported CPU: $ARCH. Voice Changer setup needs macOS on Apple Silicon (arm64)."
    exit 1
fi
OS_VER=$(sw_vers -productVersion 2>/dev/null) || OS_VER=""
if [ -z "$OS_VER" ]; then
    OS_VER=unknown
fi
echo "platform: macOS $OS_VER, $ARCH"

if [ ! -f "$REPO/easy/setup.sh" ]; then
    echo "easy/setup.sh is missing from this folder: the checkout is incomplete."
    echo "Get the full repository and run this script again."
    exit 1
fi

# ---------------------------------------------------------------- PATH
# Same prepended directories as easy/setup.sh. Empty components are dropped.
# HOME may be unset: default it to empty so the default PATH below is safe under set -u.
: "${HOME:=}"
VC_PREPEND_RAW="${VC_EXTRA_PATH-/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin}"
PREPEND=""
REST="$VC_PREPEND_RAW"
while [ -n "$REST" ]; do
    PART="${REST%%:*}"
    if [ "$REST" = "$PART" ]; then
        REST=""
    else
        REST="${REST#*:}"
    fi
    if [ -n "$PART" ]; then
        PREPEND="${PREPEND:+$PREPEND:}$PART"
    fi
done
if [ -n "$PREPEND" ]; then
    PATH="$PREPEND:$PATH"
fi
export PATH

# ---------------------------------------------------------------- python
echo "==> Checking python3 (3.8 or newer)"
PYBIN=$(command -v python3 2>/dev/null)
PY_OK=0
if [ -n "$PYBIN" ] && "$PYBIN" -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >/dev/null 2>&1; then
    PY_OK=1
fi
if [ "$PY_OK" -ne 1 ]; then
    if [ -n "$PYBIN" ]; then
        echo "python3 at $PYBIN is too old or cannot run. Voice Changer needs Python 3.8 or newer."
    else
        echo "python3 was not found. Voice Changer needs Python 3.8 or newer."
    fi
    if command -v brew >/dev/null 2>&1; then
        echo "Fix it with:"
        echo "    brew install python"
    else
        echo "Fix it in this order:"
        echo "    1. xcode-select --install"
        echo "    2. install Homebrew from https://brew.sh"
        echo "    3. brew install python"
    fi
    exit 1
fi
echo "python3: $PYBIN"

# ---------------------------------------------------------------- busy probe
echo "==> Checking that no other setup or voice changer is running"
locked_run /usr/bin/true
PROBE_RC=$?
if [ "$PROBE_RC" -eq 75 ]; then
    echo "the voice changer or another setup is running; close it first"
    exit 4
fi
if [ "$PROBE_RC" -ge 128 ]; then
    echo "cancelled (exit $PROBE_RC)"
    exit "$PROBE_RC"
fi
if [ "$PROBE_RC" -ne 0 ]; then
    echo "lock check failed (exit $PROBE_RC)"
    exit 1
fi

# ---------------------------------------------------------------- uv
echo "==> Checking uv"
check_uv
UV_RC=$?
if [ "$UV_RC" -eq 2 ]; then
    echo "uv at $UV_PATH does not run ('uv --version' failed). It may shadow a working uv:"
    echo "fix or remove it, then run this script again."
    exit 1
fi
if [ "$UV_RC" -ne 0 ]; then
    if ! command -v brew >/dev/null 2>&1; then
        echo "uv is not installed. Install Homebrew from https://brew.sh, then run:"
        echo "    brew install uv"
        exit 1
    fi
    CONSENT=0
    REPLY=""
    if [ "$ASSUME_YES" -eq 1 ]; then
        CONSENT=1
    elif [ -t 0 ] && [ -t 1 ]; then
        printf '%s' 'Install uv with Homebrew now ("brew install uv")? [y/N] '
        read -r REPLY
        case "$REPLY" in
            y|Y|yes|Yes|YES) CONSENT=1 ;;
        esac
    fi
    if [ "$CONSENT" -ne 1 ]; then
        echo "uv is not installed. Run this yourself, then run this script again:"
        echo "    brew install uv"
        exit 1
    fi
    echo "==> brew install uv"
    if ! brew install uv; then
        echo "brew install uv failed."
        exit 1
    fi
    check_uv
    UV_RC=$?
    if [ "$UV_RC" -ne 0 ]; then
        echo "uv is still not usable after brew install uv (path: ${UV_PATH:-none})."
        exit 1
    fi
fi
printf 'uv: %s (%s)\n' "$UV_PATH" "$UV_VER"

# ---------------------------------------------------------------- stage 1: core setup
echo "==> Core setup: easy/setup.sh (this can take a while)"
locked_run "$BASH" easy/setup.sh
RC=$?
if [ "$RC" -eq 75 ]; then
    echo "the voice changer or another setup is running; close it first"
    exit 4
fi
if [ "$RC" -ge 128 ]; then
    echo "cancelled (exit $RC)"
    exit "$RC"
fi
if [ "$RC" -ne 0 ]; then
    echo "easy/setup.sh failed (exit $RC). Check the logs in easy/logs/, fix the problem,"
    echo "then run this script again."
    exit 1
fi

# ---------------------------------------------------------------- stage 2: extra voices
EXTRAS_STATE=none
if [ "$EXTRA_VOICES" -eq 1 ]; then
    echo "==> Optional extra voices (files only)"
    locked_run /usr/bin/env VC_NO_PAUSE=1 "$BASH" easy/get_models_standalone.sh --no-install --extra-voices
    RC=$?
    if [ "$RC" -eq 75 ]; then
        echo "the voice changer or another setup is running; close it first"
        exit 4
    fi
    if [ "$RC" -ge 128 ]; then
        echo "cancelled (exit $RC)"
        exit "$RC"
    fi
    if [ "$RC" -ne 0 ]; then
        EXTRAS_STATE=failed
        echo "extra voices failed (exit $RC). The core setup is fine."
    else
        EXTRAS_STATE=ok
    fi
fi

# ---------------------------------------------------------------- BlackHole hint
HAL_DIR="${VC_HAL_DIR-/Library/Audio/Plug-Ins/HAL}"
if [ ! -d "$HAL_DIR/BlackHole2ch.driver" ]; then
    echo "WARNING: the BlackHole 2ch driver was not found in $HAL_DIR."
    echo "  Install it with:  brew install --cask blackhole-2ch"
    echo "  This asks for an admin password and may need a log out and log in."
    echo "  (This check is only a hint: a driver on disk does not prove CoreAudio sees it.)"
fi

# ---------------------------------------------------------------- banner (always last)
print_banner() {
    REPO_Q=$(printf '%q' "$REPO")
    PY_Q=$(printf '%q' "$PYBIN")
    echo ""
    echo "=============================================================="
    echo "Voice Changer is ready"
    echo "=============================================================="
    echo "Start it from Terminal:"
    printf '    cd %s\n' "$REPO_Q"
    printf '    %s\n' "bash easy/VoiceChanger.command"
    echo "  (or double-click easy/VoiceChanger.command in Finder)"
    echo ""
    echo "Alternatives:"
    printf '    %s\n' "python3 easy/vc_easy.py run"
    echo "  Use this line if python3 is not on the PATH of your shell:"
    printf '    %s easy/vc_easy.py run\n' "$PY_Q"
    echo ""
    echo "Before you use it:"
    echo "  - In other apps (Zoom, QuickTime, ...) choose the microphone \"BlackHole 2ch\"."
    echo "  - Allow Terminal under System Settings > Privacy & Security > Microphone."
    echo "  - After a FRESH BlackHole install, log out and log in again."
    echo "  - easy/config.env is created on the first start. Edit it after that, then restart."
    echo "  - For a local test without BlackHole, set OUT_NAME in easy/config.env to your headphones."
    echo "  - Stop with Ctrl-C. Logs: easy/server.log and easy/logs/."
    echo ""
    echo "Re-running setup is a sequential re-check, not a guaranteed repair."
    echo "To rebuild a damaged environment, run exactly:"
    printf '    %s\n' "rm -rf easy/.venv easy/.setup_done && bash setup.sh"
    if [ "$EXTRAS_STATE" = "ok" ]; then
        echo ""
        echo "Extra voices were downloaded. They are files only: the app does not load them yet."
    fi
    if [ "$EXTRAS_STATE" = "failed" ]; then
        echo ""
        echo "Extra voices FAILED. The core setup is fine. Retry with:"
        printf '    %s\n' "bash easy/get_models_standalone.sh --no-install --extra-voices"
    fi
}
print_banner

if [ "$EXTRAS_STATE" = "failed" ]; then
    exit 3
fi
exit 0
