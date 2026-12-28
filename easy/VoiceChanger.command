#!/bin/bash
# Voice Changer - double-click launcher (macOS, Apple Silicon).
# Finder starts this with a minimal environment, so set PATH first. All paths below are
# absolute and quoted, so the folder may contain spaces. The supervisor does all the work.

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:$PATH"

DIR="$(cd "$(dirname "$0")" && pwd)"
SUPERVISOR="$DIR/vc_easy.py"
SERVER_LOG="$DIR/server.log"

# Keep the Terminal window open until the user has read the message.
wait_for_enter() {
    printf '\nPress Enter to close this window... '
    read -r _ || true
}

# A candidate is usable if it is Python 3.8+ and really runs. A Command Line Tools stub
# at /usr/bin/python3 fails the second check instead of silently opening an install dialog.
python_ok() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1 &&
        "$1" -c pass >/dev/null 2>&1
}

find_python() {
    local cand
    for cand in /opt/homebrew/bin/python3 "$(command -v python3 2>/dev/null)" /usr/bin/python3; do
        if [ -n "$cand" ] && [ -x "$cand" ] && python_ok "$cand"; then
            printf '%s' "$cand"
            return 0
        fi
    done
    return 1
}

echo "Voice Changer - first run installs ~2 GB and can take several minutes"
echo ""

if [ ! -f "$SUPERVISOR" ]; then
    echo "The voice changer files are incomplete: $SUPERVISOR is missing."
    echo "Get the full project again, then double-click this file."
    wait_for_enter
    exit 1
fi

if ! PY="$(find_python)"; then
    echo "Python 3.8 or newer was not found on this Mac."
    echo "Install it with Homebrew:  brew install python"
    echo "Then double-click this file again."
    wait_for_enter
    exit 1
fi

# Not exec: the exit code is needed to decide whether to keep the window open.
"$PY" "$SUPERVISOR" run
STATUS=$?

if [ "$STATUS" -ne 0 ]; then
    echo ""
    echo "Voice changer stopped with an error. Details: $SERVER_LOG"
    wait_for_enter
fi
exit "$STATUS"
