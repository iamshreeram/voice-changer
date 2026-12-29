#!/bin/bash
# Model downloader AND installer for the one-click voice changer. Needs only curl and shasum (built into macOS).
#
#   bash easy/get_models_standalone.sh
#       Run inside the repo (next to provision.py): downloads the 4 files into easy/drop-in/ and then
#       PLACES them where the voice changer needs them (easy/data/pretrain/..., easy/data/model_dir/0/...).
#
#   bash get_models_standalone.sh <folder>
#       Download only, into <folder>. Use this on a computer that does not have the repo.
#
#   bash easy/get_models_standalone.sh --from <folder>
#       No network. Takes the 4 files you already downloaded into <folder>, checks them, and places them
#       exactly where they are needed (the other half of the line above, on the work Mac).
#
#   --no-install  (with the first form) download into easy/drop-in/ but do not place them yet.
#   --extra-voices  (add it to any form above) also downloads 3 extra voice files into <folder>/extra-voices/:
#       the Arijit Singh model zip and the Tamil female model (.pth + .index). Nothing uses them yet.
#       A failed extra never stops the 4 core files; the script then ends with exit 1 and names the file.
#       Offline, after saving files from a browser:  bash easy/get_models_standalone.sh --extra-voices --from <folder>
#
# Placing is done by the repo's own easy/provision.py --offline (it loads every file to validate it,
# renames rmvpe, writes params.json and the manifest). Nothing is copied by hand.
# Safe to re-run: verified files are skipped, interrupted downloads resume.
# The 3 model files are checked against fixed SHA-256 fingerprints (same as provision.py); a file that does
# not match is deleted and never kept. The PNG icon is only a picture and is checked as a real PNG.
# Test hooks (optional): VC_URL_HUBERT / VC_URL_RMVPE / VC_URL_MODEL / VC_URL_ICON / VC_URL_ARIJIT /
# VC_URL_TAMIL_PTH / VC_URL_TAMIL_INDEX, VC_EXTRA_SPEED_TIME, VC_EXTRA_MAX_TIME, VC_NO_PAUSE=1

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"
HF="https://huggingface.co"

IN_REPO=0
[ -f "$HERE/provision.py" ] && [ -d "$HERE/data" ] && IN_REPO=1
VENV_PY="$HERE/.venv/bin/python"

FROM_DIR=""
CUSTOM_DEST=""
INSTALL=1
EXTRA=0
XEXIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from)
      [ -n "${2:-}" ] || { echo "ERROR: --from needs a folder"; exit 1; }
      FROM_DIR="$2"; shift 2 ;;
    --no-install) INSTALL=0; shift ;;
    --extra-voices) EXTRA=1; shift ;;
    -h|--help) sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "ERROR: unknown option $1"; exit 1 ;;
    *) CUSTOM_DEST="$1"; shift ;;
  esac
done

if [ -n "$FROM_DIR" ]; then
  DEST="$HERE/drop-in"
elif [ -n "$CUSTOM_DEST" ]; then
  DEST="$CUSTOM_DEST"; INSTALL=0
elif [ "$IN_REPO" -eq 1 ]; then
  DEST="$HERE/drop-in"
else
  DEST="$HERE/vc-models"; INSTALL=0
fi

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
SHAS=(
  "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96"
  "84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219"
  "99d294dd30b1fcb2881285af9e9fcf0f5fab19187703ffdd746d5fb7b725fcf6"
  ""
)

# Extra voices (only used with --extra-voices). Staged in <DEST>/extra-voices/, never placed yet.
EX_NAMES=(
  "extra-voices/arijit-singh/ArjitSingh.zip"
  "extra-voices/tamil-female/tamil_female_v2.pth"
  "extra-voices/tamil-female/tamil_female_v2_added_IVF256_Flat_nprobe_1_tamil_female_v2_v2.index"
)
EX_URLS=(
  "${VC_URL_ARIJIT:-$HF/mkaran02/indian-voices-rvc/resolve/main/ArjitSingh.zip}"
  "${VC_URL_TAMIL_PTH:-$HF/lone17k/tamil-female-rvc-v2/resolve/main/tamil_female_v2.pth}"
  "${VC_URL_TAMIL_INDEX:-$HF/lone17k/tamil-female-rvc-v2/resolve/main/tamil_female_v2_added_IVF256_Flat_nprobe_1_tamil_female_v2_v2.index}"
)
EX_SHAS=(
  "f899b06e2fd4d19eabfe329e271690b37f19af79435abd275e272615e3c59a35"
  "a63eeca169a2602f1f1e3ffb59e10cfddf85e108560bb5641dc8e661b1ab9213"
  "17b94fcdafdaa8df0e08636b0882fde0a64038aade5160225fd9f4f6d6c6743d"
)

pause_if_interactive() {
  if [ -t 0 ] && [ -z "${VC_NO_PAUSE:-}" ]; then
    printf 'Press Enter to close this window... '
    read -r _
  fi
}

die() { echo; echo "ERROR: $*"; pause_if_interactive; exit 1; }

command -v shasum >/dev/null 2>&1 || die "shasum was not found."
if [ -z "$FROM_DIR" ]; then
  command -v curl >/dev/null 2>&1 || die "curl was not found."
fi
if [ -n "$FROM_DIR" ]; then
  [ -d "$FROM_DIR" ] || die "folder not found: $FROM_DIR"
  [ "$IN_REPO" -eq 1 ] || die "--from must be run from inside the repo (easy/get_models_standalone.sh), so the files can be placed."
fi

mkdir -p "$DEST" || die "cannot create $DEST"
echo "Working folder: $DEST"
echo

sha_of() { shasum -a 256 "$1" | awk '{print tolower($1)}'; }

is_png() { [ "$(head -c 8 "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n')" = "89504e470d0a1a0a" ]; }

# 0 = file is good, 1 = not good
file_ok() {
  local path="$1" want="$2"
  [ -s "$path" ] || return 1
  if [ -n "$want" ]; then
    [ "$(sha_of "$path")" = "$want" ]
  else
    is_png "$path"
  fi
}

# --from: find the user's file for NAME (rmvpe is also accepted as rmvpe.onnx).
find_in_from() {
  local name="$1" cand
  for cand in "$FROM_DIR/$name" "$FROM_DIR/$( [ "$name" = "rmvpe_20231006.onnx" ] && echo rmvpe.onnx || echo "$name")"; do
    [ -f "$cand" ] && { echo "$cand"; return 0; }
  done
  return 1
}

# ---- --extra-voices helpers (run only with the flag, after the core files are verified) ----
XTMP=""

# The one warning for a failed extra. Callers return 1 right after (XEXIT is set by fetch_extras).
extra_fail() {
  local name="$1" url="$2" reason="$3"
  echo "      EXTRA FAILED: $name: $reason"
  echo "      link: $url"
  echo "      Fix: open the link in a browser, save the file into $DEST/$(dirname "$name")"
  echo "      then rerun: bash easy/get_models_standalone.sh --extra-voices --from \"$DEST\""
  echo "      HTTP 407 means the proxy asked for authentication: save the file from a browser instead."
}

# One extra = exactly one outcome. Returns 0 = verified (placed or already here), 1 = failed (already reported).
# The partial file is only ever $XTMP/data (a folder this run creates); $final.part is never touched.
fetch_one_extra() {
  local name="$1" url="$2" want="$3"
  local final="$DEST/$name" base cand found got attempt
  base="$(basename "$name")"

  # A symlinked folder on the path (the staging folder or the voice subfolder) would redirect every
  # write outside the staging tree: refuse before anything is read, deleted, created or downloaded.
  # DEST itself may be a symlink (the user's choice).
  if [ -L "$DEST/extra-voices" ] || [ -L "$(dirname "$final")" ]; then
    extra_fail "$name" "$url" "a folder on its path is a symlink (refusing to write through it)"
    return 1
  fi

  # A link or a folder in the way is never written through or deleted.
  if [ -L "$final" ] || [ -d "$final" ]; then
    extra_fail "$name" "$url" "a folder or a link is in the way (left untouched)"
    return 1
  fi
  if ! mkdir -p "$(dirname "$final")" 2>/dev/null; then
    extra_fail "$name" "$url" "cannot create the folder $(dirname "$final")"
    return 1
  fi
  if file_ok "$final" "$want"; then
    echo "      already here and verified - skipping"
    return 0
  fi

  # --from: a source that is the destination file itself is refused before anything is deleted.
  if [ -n "$FROM_DIR" ]; then
    for cand in "$FROM_DIR/$name" "$FROM_DIR/$base"; do
      if [ -f "$cand" ] && [ "$cand" -ef "$final" ]; then
        extra_fail "$name" "$url" "source is the same file as the destination (use a different --from folder)"
        return 1
      fi
    done
  fi

  if [ -e "$final" ]; then
    echo "      existing file is wrong or damaged - deleting it"
    if ! rm -f "$final"; then
      extra_fail "$name" "$url" "could not delete the damaged file $final"
      return 1
    fi
  fi

  if ! XTMP="$(mktemp -d "$(dirname "$final")/.xtmp.XXXXXX")"; then
    extra_fail "$name" "$url" "could not create a temporary folder next to the file"
    return 1
  fi

  if [ -n "$FROM_DIR" ]; then
    found=0; got=0
    for cand in "$FROM_DIR/$name" "$FROM_DIR/$base"; do
      [ -f "$cand" ] || continue
      found=1
      if ! cp -f "$cand" "$XTMP/data"; then
        echo "      could not read $cand"
        rm -f "$XTMP/data"
        continue
      fi
      if file_ok "$XTMP/data" "$want"; then
        got=1
        echo "      copied from $cand"
        break
      fi
      echo "      $cand does not match the expected fingerprint - not used (source left as it is)"
      rm -f "$XTMP/data"
    done
    if [ "$got" -ne 1 ]; then
      if [ "$found" -eq 1 ]; then
        extra_fail "$name" "$url" "found in $FROM_DIR but none matched the expected fingerprint"
      else
        extra_fail "$name" "$url" "not found in $FROM_DIR"
      fi
      return 1
    fi
  else
    got=0; attempt=1
    # Each attempt starts from byte zero (no resume): a truncated first response cannot poison the second.
    while [ "$attempt" -le 2 ]; do
      rm -f "$XTMP/data"
      if curl -L --fail --connect-timeout 20 --speed-limit 1000 --speed-time "${VC_EXTRA_SPEED_TIME:-60}" \
          --max-time "${VC_EXTRA_MAX_TIME:-1800}" --progress-bar -o "$XTMP/data" "$url"; then
        if file_ok "$XTMP/data" "$want"; then
          got=1
          break
        fi
        echo "      downloaded file failed the check (attempt $attempt/2)"
      else
        echo "      download problem (curl exit $?, attempt $attempt/2)"
      fi
      attempt=$((attempt + 1))
    done
    if [ "$got" -ne 1 ]; then
      extra_fail "$name" "$url" "download did not verify after 2 attempts"
      return 1
    fi
  fi

  if ! mv -f "$XTMP/data" "$final"; then
    extra_fail "$name" "$url" "could not move the verified file into place"
    return 1
  fi
  echo "      OK (verified)"
  return 0
}

fetch_extras() {
  local k=0 n="${#EX_NAMES[@]}" ok=0 name url want
  echo
  echo "Extra voices (--extra-voices; staged only, nothing uses them yet):"
  while [ "$k" -lt "$n" ]; do
    name="${EX_NAMES[$k]}"; url="${EX_URLS[$k]}"; want="${EX_SHAS[$k]}"
    k=$((k + 1))
    echo "[$k/$n] $name"
    XTMP=""
    if fetch_one_extra "$name" "$url" "$want"; then
      ok=$((ok + 1))
    else
      XEXIT=1
    fi
    if [ -n "$XTMP" ]; then rm -rf "$XTMP"; fi
    XTMP=""
  done

  echo
  echo "Extra voices verified: $ok/$n"
  echo "Extra voices folder: $DEST/extra-voices"
  if [ "$ok" -eq "$n" ]; then
    echo "All 3 extra voices are here. Nothing uses them yet, so the voice changer is unchanged."
  fi
  echo "Handoff: put any missing file into its folder, then run: bash easy/get_models_standalone.sh --extra-voices --from \"$DEST\""
}

failed=0
i=0
while [ "$i" -lt "${#NAMES[@]}" ]; do
  name="${NAMES[$i]}"; url="${URLS[$i]}"; want="${SHAS[$i]}"
  final="$DEST/$name"; part="$DEST/$name.part"
  i=$((i + 1))
  echo "[$i/${#NAMES[@]}] $name"

  if file_ok "$final" "$want"; then
    echo "      already here and verified - skipping"
    continue
  fi
  [ -e "$final" ] && { echo "      existing file is wrong or damaged - deleting it"; rm -f "$final"; }

  if [ -n "$FROM_DIR" ]; then
    src="$(find_in_from "$name")" || src=""
    if [ -n "$src" ] && file_ok "$src" "$want"; then
      cp -f "$src" "$part" && mv -f "$part" "$final" && echo "      copied from $src (verified)"
    elif [ -n "$src" ]; then
      echo "      FAILED: $src does not match the expected fingerprint (damaged or the wrong file)"
      failed=1
    else
      echo "      FAILED: not found in $FROM_DIR"
      failed=1
    fi
    continue
  fi

  attempt=1
  while [ "$attempt" -le 3 ]; do
    # -C - resumes a partial download, -L follows Hugging Face's redirect to its CDN.
    if curl -L --fail --retry 3 --retry-delay 3 -C - --progress-bar -o "$part" "$url"; then
      if file_ok "$part" "$want"; then
        mv -f "$part" "$final" && echo "      OK (verified)" && break
      fi
      echo "      downloaded file failed the check (attempt $attempt/3) - deleting and retrying"
      rm -f "$part"
    else
      code=$?
      # 33 = server cannot resume (partial file is stale); start that file from zero next time.
      [ "$code" -eq 33 ] && rm -f "$part"
      echo "      download problem (curl exit $code, attempt $attempt/3)"
    fi
    attempt=$((attempt + 1))
  done

  if ! file_ok "$final" "$want"; then
    echo "      FAILED: $name"
    echo "      Try opening this link in a browser and saving it into $DEST :"
    echo "      $url"
    rm -f "$part"
    failed=1
  fi
done

echo
[ "$failed" -eq 0 ] || die "Some files failed (see above). Run this script again; finished files are skipped."

echo "All 4 files are verified in: $DEST"

if [ "$EXTRA" -eq 1 ]; then
  fetch_extras
fi

if [ "$INSTALL" -eq 0 ]; then
  echo
  if [ "$IN_REPO" -eq 1 ]; then
    echo "Not placed yet (--no-install or a custom folder). To place them: bash $HERE/get_models_standalone.sh"
  else
    echo "Next: copy this folder to the work Mac, then inside the repo run:"
    echo "      bash easy/get_models_standalone.sh --from <that folder>"
  fi
  ls -lh "$DEST" | sed 's/^/   /'
  pause_if_interactive
  exit "$XEXIT"
fi

# ---- place the files where the voice changer needs them (done by the repo's own provisioning) ----
echo
if [ ! -x "$VENV_PY" ]; then
  echo "The Python environment (easy/.venv) is not built yet, so placing is left to the launcher."
  echo "Start easy/VoiceChanger.command once: its setup finds the files in easy/drop-in/ and places them."
  pause_if_interactive
  exit "$XEXIT"
fi

echo "Placing the files (validating each one first) ..."
VC_DROP_IN_DIR="$DEST" "$VENV_PY" "$HERE/provision.py" --offline > "$DEST/.place.log" 2>&1
pcode=$?
if [ "$pcode" -ne 0 ] && [ "$pcode" -ne 10 ]; then
  tail -n 15 "$DEST/.place.log" | sed 's/^/   /'
  die "Placing failed (exit $pcode). Full log: $DEST/.place.log"
fi
rm -f "$DEST/.place.log"

echo "Done. The voice changer now has:"
for f in "$HERE/data/pretrain/hubert_base.pt" "$HERE/data/pretrain/rmvpe.onnx"; do
  [ -s "$f" ] && ls -lh "$f" | awk '{print "   " $5 "  " $9}' || echo "   MISSING  $f"
done
ls -lh "$HERE"/data/model_dir/0/* 2>/dev/null | awk '{print "   " $5 "  " $9}'
echo
echo "Next: double-click easy/VoiceChanger.command."
pause_if_interactive
exit "$XEXIT"
