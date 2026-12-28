#!/bin/bash
# easy/setup.sh -- build and verify the voice-changer server environment (macOS, Apple Silicon, Python 3.10).
#
# Idempotent. Usage:  bash easy/setup.sh      (never needs sudo)
#
# Cold run (no matching stamp):
#   (a) create easy/.venv with uv (Python 3.10) if missing
#   (b) install pinned build tools, then requirements-mac.txt, then the fairseq chain (ordered, see below)
#   (c) provision model assets: easy/provision.py (downloads only what is missing or corrupt)
#   (d) self-check: easy/selfcheck.py (imports + model loads through the server's own loaders)
#   (e) write easy/.setup_done, keyed on sha256(requirements-mac.txt + recipe version + python version)
# Warm run (stamp matches): only (c) runs, as a cheap verification. If it had to repair something,
# (d) and the stamp are redone. A warm run of an intact environment finishes in a few seconds.
#
# Every failure removes the stamp, prints the failing step and its log, and exits nonzero.
# Heavy output goes to easy/logs/*.log; only the tail is printed.
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

# Bump RECIPE_VERSION whenever the install steps below change.
RECIPE_VERSION="v1-fairseq-0.12.2-gh-tarball-no-cpp-ext"
PYTHON_VERSION="3.10"
# fairseq 0.12.2 from the upstream tag. The PyPI sdist ships no fairseq/clib/libbase, so it cannot build.
FAIRSEQ_URL="https://github.com/facebookresearch/fairseq/archive/refs/tags/v0.12.2.tar.gz"
FAIRSEQ_SHA256="b5bb076f8b0d5b06a897b11627da278816752b2202650c34becd8f4240f86961"

EASY_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$EASY_DIR/.." && pwd)"
SERVER_DIR="$REPO_DIR/server"
VENV_DIR="$EASY_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"
REQ_FILE="$EASY_DIR/requirements-mac.txt"
PROVISION_PY="$EASY_DIR/provision.py"
SELFCHECK_PY="$EASY_DIR/selfcheck.py"
STAMP_FILE="$EASY_DIR/.setup_done"
LOG_DIR="$EASY_DIR/logs"

PROVISION_CODE=0

say() {
    printf '[setup] %s\n' "$*"
}

die() {
    rm -f "$STAMP_FILE"
    printf '[setup] ERROR: %s\n' "$*" >&2
    exit 1
}

on_unexpected_error() {
    local status=$?
    rm -f "$STAMP_FILE"
    printf '[setup] ERROR: unexpected failure (exit %s). Logs are in %s\n' "$status" "$LOG_DIR" >&2
    exit "$status"
}
trap on_unexpected_error ERR

# Run one installer step with its output in a log file. On failure show the log tail.
run_logged() {
    local log_file="$1"
    local description="$2"
    shift 2
    say "$description"
    if ! "$@" > "$log_file" 2>&1; then
        printf '[setup] step failed: %s. Last lines of %s:\n' "$description" "$log_file" >&2
        tail -n 25 "$log_file" >&2
        return 1
    fi
}

compute_key() {
    {
        cat "$REQ_FILE"
        printf 'recipe=%s\npython=%s\n' "$RECIPE_VERSION" "$PYTHON_VERSION"
    } | shasum -a 256 | awk '{print $1}'
}

check_host() {
    [ "$(uname -s)" = "Darwin" ] || die "this setup is for macOS (Darwin)"
    [ "$(uname -m)" = "arm64" ] || die "this setup needs Apple Silicon (arm64)"
    command -v uv >/dev/null 2>&1 || die "uv not found (expected ~/.local/bin/uv)"
    command -v shasum >/dev/null 2>&1 || die "shasum not found"
    [ -f "$REQ_FILE" ] || die "missing $REQ_FILE"
    [ -f "$PROVISION_PY" ] || die "missing $PROVISION_PY"
    [ -f "$SELFCHECK_PY" ] || die "missing $SELFCHECK_PY"
    [ -d "$SERVER_DIR" ] || die "missing server directory $SERVER_DIR"
}

ensure_venv() {
    if [ ! -x "$VENV_PY" ]; then
        run_logged "$LOG_DIR/venv.log" "Creating Python $PYTHON_VERSION environment in easy/.venv ..." \
            uv venv --python "$PYTHON_VERSION" "$VENV_DIR" || die "could not create easy/.venv (see $LOG_DIR/venv.log)"
    fi
    "$VENV_PY" -c 'import sys, platform; sys.exit(0 if sys.version_info[:2] == (3, 10) and platform.machine() == "arm64" else 1)' \
        || die "easy/.venv is not a Python 3.10 arm64 environment; delete easy/.venv and rerun"
}

install_fairseq() {
    local build_dir="$VENV_DIR/build-fairseq"
    local tarball="$build_dir/fairseq-0.12.2.tar.gz"
    local src="$build_dir/fairseq-0.12.2"
    rm -rf "$build_dir"
    mkdir -p "$build_dir"

    say "Fetching fairseq 0.12.2 source (pinned tarball) ..."
    curl --fail --silent --show-error --location --connect-timeout 10 --max-time 600 \
        --output "$tarball" "$FAIRSEQ_URL" || die "download of fairseq source failed: $FAIRSEQ_URL"
    local actual
    actual="$(shasum -a 256 "$tarball" | awk '{print $1}')"
    [ "$actual" = "$FAIRSEQ_SHA256" ] || die "fairseq tarball sha256 mismatch (got $actual)"
    tar -xzf "$tarball" -C "$build_dir"

    # Patch (applied to the temp copy only). fairseq's optional C++ NAT extensions (libbase, libnat)
    # do not compile against torch 2.0.1 headers with the current macOS SDK clang
    # ("'is_arithmetic' cannot be specialized"). The hubert path never imports them: they are only
    # loaded lazily by NAT models. The setup.py guard is turned into a skip.
    sed -i '' 's/^    from torch.utils import cpp_extension$/    raise ImportError("skip C++ NAT extensions")/' "$src/setup.py"
    grep -q 'skip C++ NAT extensions' "$src/setup.py" || die "fairseq setup.py patch did not apply"

    # --no-deps: fairseq's runtime deps are all pinned in requirements-mac.txt, and fairseq's legacy
    # hydra-core/omegaconf pins are installed as-is here so the resolver does not re-resolve them.
    run_logged "$LOG_DIR/install-fairseq.log" "Building fairseq 0.12.2 (first run only, a few minutes) ..." \
        uv pip install --python "$VENV_PY" --no-deps --no-build-isolation "$src" || die "fairseq build failed"
    run_logged "$LOG_DIR/install-fairseq.log" "Installing hydra-core, omegaconf, antlr4 pins (no deps) ..." \
        uv pip install --python "$VENV_PY" --no-deps "hydra-core==1.0.7" "omegaconf==2.0.6" "antlr4-python3-runtime==4.8" \
        || die "hydra/omegaconf install failed"
    rm -rf "$build_dir"
}

install_deps() {
    say "Installing Python packages (first run only, several minutes) ..."
    # Step 1: build prerequisites. setuptools<70 and cython 0.29.x keep the legacy source builds working;
    # numpy<2 matches torch 2.0.1 and pyworld/resampy builds.
    run_logged "$LOG_DIR/install-tools.log" "  build tools (setuptools, wheel, cython, numpy) ..." \
        uv pip install --python "$VENV_PY" "setuptools==68.2.2" "wheel==0.48.0" "cython==0.29.36" "numpy==1.23.5" \
        || die "build tools install failed"
    # Step 2: pinned runtime set. --no-build-isolation so source builds see the venv's numpy and cython.
    run_logged "$LOG_DIR/install-requirements.log" "  requirements-mac.txt (torch 2.0.1 for arm64, onnxruntime CPU, ...) ..." \
        uv pip install --python "$VENV_PY" --no-build-isolation -r "$REQ_FILE" \
        || die "requirements install failed"
    # Step 3: fairseq chain.
    install_fairseq
}

PROVISION_CODE=0
run_provision() {
    PROVISION_CODE=0
    say "Checking model assets (downloads only what is missing or corrupt) ..."
    "$VENV_PY" "$PROVISION_PY" > "$LOG_DIR/provision.log" 2>&1 || PROVISION_CODE=$?
    case "$PROVISION_CODE" in
        0)
            say "Model assets verified."
            ;;
        10)
            say "Model assets provisioned or repaired."
            ;;
        *)
            sed -n '/\[provision\] ERROR/,$p' "$LOG_DIR/provision.log" | head -n 30 >&2
            die "model asset provisioning failed (exit $PROVISION_CODE; full log $LOG_DIR/provision.log)"
            ;;
    esac
}

run_selfcheck() {
    say "Running self-check (loads the models the server uses) ..."
    if ! PYTHONPATH="$SERVER_DIR" "$VENV_PY" "$SELFCHECK_PY" > "$LOG_DIR/selfcheck.log" 2>&1; then
        grep '^FAIL' "$LOG_DIR/selfcheck.log" >&2 || tail -n 20 "$LOG_DIR/selfcheck.log" >&2
        die "self-check failed (full log $LOG_DIR/selfcheck.log)"
    fi
    grep '^OK' "$LOG_DIR/selfcheck.log" | sed 's/^/[setup]   /' || true
}

write_stamp() {
    printf '%s\n' "$1" > "$STAMP_FILE"
}

main() {
    mkdir -p "$LOG_DIR"
    check_host
    local key
    key="$(compute_key)"

    if [ -f "$STAMP_FILE" ] && [ "$(cat "$STAMP_FILE")" = "$key" ] && [ -x "$VENV_PY" ]; then
        say "Environment is up to date. Verifying model assets ..."
        run_provision
        if [ "$PROVISION_CODE" -eq 10 ]; then
            run_selfcheck
            write_stamp "$key"
        fi
        say "Setup complete. Start the server with the launcher."
        return 0
    fi

    rm -f "$STAMP_FILE"
    ensure_venv
    install_deps
    run_provision
    run_selfcheck
    write_stamp "$key"
    say "Setup complete. Start the server with the launcher."
}

main "$@"
