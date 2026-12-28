#!/bin/bash
# Downloads the 4 model files the one-click voice changer needs into easy/drop-in/.
# Double-click it, or run:  bash easy/download_models.command
# Safe to re-run: finished files are skipped, interrupted downloads resume.
# It uses your normal network/proxy settings and does not try to work around them.
#
# Test hooks (optional): VC_DROP_IN_DIR=<dir>  VC_URL_HUBERT / VC_URL_RMVPE / VC_URL_MODEL / VC_URL_ICON=<url or file://...>
# Checksums: the three files that are loaded as code/pickles are checked against the SHA-256 in SHAS below
# (the same pins as easy/provision.py PINNED) before a download is moved into place or an existing file is
# accepted. VC_SKIP_VALIDATE (test-only) skips this checksum check and the final provision.py validation.

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:$PATH"
DIR="$(cd "$(dirname "$0")" && pwd)"
DEST="${VC_DROP_IN_DIR:-$DIR/drop-in}"
HF="https://huggingface.co"

NAMES=(
  "hubert_base.pt"
  "rmvpe_20231006.onnx"
  "tsukuyomi_v2_40k_e100_simple.onnx"
  "tsukuyomi-chan.png"
)
URLS=(
  "${VC_URL_HUBERT:-$HF/ddPn08/rvc-webui-models/resolve/main/embeddings/hubert_base.pt}"
  "${VC_URL_RMVPE:-$HF/wok000/weights_gpl/resolve/main/rmvpe/rmvpe_20231006.onnx}"
  "${VC_URL_MODEL:-$HF/wok000/vcclient_model/resolve/main/rvc_v2_alpha/tsukuyomi-chan/tsukuyomi_v2_40k_e100_simple.onnx}"
  "${VC_URL_ICON:-$HF/wok000/vcclient_model/resolve/main/rvc_v2_alpha/tsukuyomi-chan/tsukuyomi-chan.png}"
)
MINBYTES=(1000000 1000000 1000000 100)
# SHA-256 pins, index-aligned with NAMES (same values as PINNED in easy/provision.py). The URLs use the mutable
# resolve/main ref on purpose: the pin is the trust source, so a changed upstream file is rejected.
# The PNG icon is not loaded as code, so it has no pin.
SHAS=(
  "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96"
  "84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219"
  "99d294dd30b1fcb2881285af9e9fcf0f5fab19187703ffdd746d5fb7b725fcf6"
  ""
)

pause_if_interactive() {
  if [ -t 0 ] && [ -z "${VC_NO_PAUSE:-}" ]; then
    printf 'Press Enter to close this window... '
    read -r _
  fi
}

fail() {
  echo
  echo "ERROR: $*"
  pause_if_interactive
  exit 1
}

errfile=""
cpid=""
cleanup() {
  [ -n "$cpid" ] && kill "$cpid" 2>/dev/null
  [ -n "$errfile" ] && rm -f "$errfile"
}
trap cleanup EXIT
trap 'echo; echo "Interrupted. Re-run to resume."; exit 130' INT TERM HUP

command -v curl >/dev/null 2>&1 || fail "curl was not found on this Mac."
mkdir -p "$DEST" || fail "Cannot create $DEST"

# Total size of a URL (follows redirects; prints nothing when unknown).
# 1st choice: ranged GET of byte 0 and read the total from Content-Range; fallback: HEAD Content-Length.
expected_size() {
  local total
  total="$(curl -sL -r 0-0 -D - -o /dev/null --connect-timeout 15 --max-time 60 "$1" 2>/dev/null \
    | tr -d '\r' | awk 'tolower($0) ~ /^content-range:/ {n=split($0, a, "/"); v=a[n]} END{if (v ~ /^[0-9]+$/) print v}')"
  if [ -z "$total" ]; then
    total="$(curl -sIL --connect-timeout 15 --max-time 60 "$1" 2>/dev/null \
      | tr -d '\r' | awk 'tolower($0) ~ /^content-length:/ {v=$2} END{if (v != "") print v}')"
  fi
  echo "$total"
}

size_of() { stat -f%z "$1" 2>/dev/null || echo 0; }

sha_of() { shasum -a 256 "$1" 2>/dev/null | awk '{print $1}'; }

pin_ok() {  # $1 file, $2 index into NAMES. Succeeds only when the file matches its pin.
  local expected="${SHAS[$2]}" actual
  if [ -n "${VC_SKIP_VALIDATE:-}" ]; then return 0; fi  # test-only, see the header
  if [ -z "$expected" ]; then
    # Only the PNG icon (index 3) is not loaded as code, so it is the only file allowed to have no pin.
    if [ "$2" -eq 3 ]; then return 0; fi
    echo "     no SHA-256 pin for ${NAMES[$2]}; refusing to use it (the pin list in this script is incomplete)"
    return 1
  fi
  actual="$(sha_of "$1")"
  if [ "$actual" = "$expected" ]; then return 0; fi
  echo "     checksum mismatch for ${NAMES[$2]}: got ${actual:0:12}..., expected ${expected:0:12}..."
  return 1
}

looks_valid() {  # $1 file to check, $2 min bytes, $3 final name (decides the kind; $1 may be a .part)
  local f="$1" min="$2" kind_name="${3:-$1}" sz
  [ -f "$f" ] || return 1
  sz="$(size_of "$f")"
  [ "$sz" -ge "$min" ] || return 1
  case "$kind_name" in
    *.png) [ "$(head -c 8 "$f" | od -An -tx1 | tr -d ' \n')" = "89504e470d0a1a0a" ] || return 1 ;;
  esac
  return 0
}

echo "Voice Changer - downloading model files into:"
echo "  $DEST"
echo "(about 600 MB in total; you can stop with Ctrl-C and re-run, it resumes)"
echo

failures=0
i=0
while [ "$i" -lt "${#NAMES[@]}" ]; do
  name="${NAMES[$i]}"; url="${URLS[$i]}"; min="${MINBYTES[$i]}"
  target="$DEST/$name"
  part="$target.part"
  idx=$i
  i=$((i + 1))

  if looks_valid "$target" "$min" "$name"; then
    if ! pin_ok "$target" "$idx"; then
      echo "[$i/${#NAMES[@]}] $name: the existing file does not match its SHA-256 checksum. Delete $target and run this script again (your file was not deleted)."
      failures=$((failures + 1))
      continue
    fi
    echo "[$i/${#NAMES[@]}] $name: already there ($(size_of "$target") bytes), skipping"
    continue
  fi
  if [ -e "$target" ]; then
    echo "[$i/${#NAMES[@]}] $name: existing file looks incomplete/corrupt, downloading again"
    rm -f "$target"
  fi

  echo "[$i/${#NAMES[@]}] $name"
  echo "     from $url"
  errfile="$(mktemp -t vcdl)"
  # --fail: HTTP errors (e.g. 407 proxy auth) become exit 22 instead of saving an error page.
  # -C - : resume a partial .part file.  --retry: transient network errors.
  fetch() { curl -L --fail --retry 3 --retry-delay 2 --connect-timeout 15 "$@" --progress-bar -o "$part" "$url" 2>"$errfile" & cpid=$!; wait "$cpid"; local r=$?; cpid=""; return "$r"; }
  # --fail: HTTP errors (e.g. 407 proxy auth) become exit 22 instead of saving an error page.
  # -C - : resume a partial .part file.  --retry: transient network errors.
  fetch -C -
  rc=$?
  if [ "$rc" -eq 33 ] || { [ "$rc" -ne 0 ] && grep -q " 416" "$errfile"; }; then
    # The server rejected our resume offset (stale/oversized .part). Never trust it: start over once.
    echo "     stale partial file, downloading from the start"
    rm -f "$part"
    fetch
    rc=$?
  fi
  if [ "$rc" -eq 0 ]; then
    # curl treats a stale, too-long .part as "already complete" (exit 0), so compare with the server's size.
    want="$(expected_size "$url")"
    have="$(size_of "$part")"
    if [ -n "$want" ] && [ "$want" -gt 1024 ] && [ "$want" != "$have" ]; then
      echo "     size mismatch (have $have, server says $want), downloading from the start"
      rm -f "$part"
      fetch
      rc=$?
      have="$(size_of "$part")"
      if [ "$rc" -eq 0 ] && [ "$want" != "$have" ]; then
        echo "     FAILED: downloaded $have bytes but the server reports $want"
        rm -f "$part" "$errfile"; failures=$((failures + 1)); continue
      fi
    fi
  fi
  if [ "$rc" -ne 0 ]; then
    echo
    echo "     FAILED (curl exit $rc):"
    sed 's/^/       /' "$errfile" | tail -n 4
    if grep -q -E "407|Proxy" "$errfile"; then
      echo "     The network/proxy blocked this download (HTTP 407 or proxy error)."
      echo "     Run this script from a network that can reach huggingface.co and its file CDN"
      echo "     (us.aws.cdn.hf.co), then run it again - finished files are kept."
    fi
    rm -f "$errfile"
    failures=$((failures + 1))
    continue
  fi
  rm -f "$errfile"
  if ! looks_valid "$part" "$min" "$name"; then
    echo "     FAILED: the downloaded file is too small or not valid (got $(size_of "$part") bytes)."
    rm -f "$part"
    failures=$((failures + 1))
    continue
  fi
  if ! pin_ok "$part" "$idx"; then
    echo "     FAILED: the downloaded file does not match its SHA-256 checksum; the partial file was deleted. Run this script again."
    rm -f "$part"
    failures=$((failures + 1))
    continue
  fi
  mv -f "$part" "$target" || { echo "     FAILED: could not move into place"; failures=$((failures + 1)); continue; }
  echo "     ok ($(size_of "$target") bytes)"
done

echo
if [ "$failures" -ne 0 ]; then
  fail "$failures file(s) could not be downloaded. Fix the network issue and run this script again."
fi

# Optional deep check with the real validator (loads each file) once the Python env exists.
if [ -z "${VC_SKIP_VALIDATE:-}" ] && [ -x "$DIR/.venv/bin/python" ]; then
  echo "Validating the files (loading them)..."
  if "$DIR/.venv/bin/python" "$DIR/provision.py" --offline; then
    rc=0
  else
    rc=$?
  fi
  # provision.py exits 0 (all verified) or 10 (files were provisioned from easy/drop-in): both are success.
  if [ "$rc" -eq 0 ]; then
    echo "All model files are valid and installed."
  elif [ "$rc" -eq 10 ]; then
    echo "Model files were installed from easy/drop-in and are valid."
  else
    fail "A file failed validation (see the message above). Delete it from $DEST and run this script again."
  fi
else
  echo "All 4 files downloaded. They are validated automatically when you start easy/VoiceChanger.command."
fi
echo "Done. Next: double-click easy/VoiceChanger.command"
pause_if_interactive
exit 0
