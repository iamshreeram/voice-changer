# Context: setup and day-to-day use of this fork

This file is for a person (or an AI assistant) picking up this fork. It says what the project is, what was
added on the `translate-ja-to-en` branch, how to set it up, and what is and is not verified.

## 1. What this repository is

A fork of the open-source real-time voice changer (`w-okada/voice-changer`): a Python server (`server/`) that runs
AI voice-conversion models (RVC and others) on live microphone audio, plus a web client (`client/`).
The `translate-ja-to-en` branch (PR #1) contains:

1. English translation of Japanese comments, docstrings, logs and UI text (text-only).
2. A fix for garbled voice on Apple Silicon (an MPS `F.interpolate` problem in `Pipeline.py`), lazy `fairseq`
   import, and optional CoreML / ONNX-thread settings (`VC_COREML`, `VC_ORT_THREADS`).
3. **A one-click launcher for macOS (Apple Silicon)** in `easy/`, driven by the root `setup.sh`.
4. 7 small server edits that the launcher needs (headless run, local audio devices, CPU/MPS choice).

## 2. Supported platform (read this first)

| Platform | Supported by `setup.sh` / `easy/` |
|---|---|
| macOS on Apple Silicon (M1/M2/M3...), native arm64 Terminal | **Yes** (developed and tested only on macOS 26, M3; older macOS versions are untested) |
| Intel Mac, Linux, Windows | **No.** The script stops with a clear message. Use the upstream project's own instructions (`README_dev_en.md`, Docker, Colab) instead. |

Prerequisites: Command Line Tools (`xcode-select --install`), Python >= 3.8 (`python3`),
[`uv`](https://docs.astral.sh/uv/) (the script offers `brew install uv` if Homebrew is present),
about 2 GB of disk (about 0.2 GB more for optional extra voices), and network access to `github.com` and
`huggingface.co` for the first run. If a corporate proxy blocks Hugging Face, see "Downloads blocked" below.
The BlackHole 2ch virtual audio driver is needed only if *other apps* must hear the converted voice.

## 3. Set up and run

```bash
git clone https://github.com/iamshreeram/voice-changer.git && cd voice-changer
git checkout translate-ja-to-en
bash setup.sh                 # add --yes to allow "brew install uv" without a prompt
bash easy/VoiceChanger.command   # start (or double-click it in Finder). Stop with Ctrl-C.
```

What `setup.sh` does, in order: checks macOS + arm64 + Python, probes the lock on `easy/.lock` first (so it stops early, before any prompt, if the voice changer or another setup is running), checks `uv`, runs `easy/setup.sh` under the lock (creates `easy/.venv`, installs pinned
requirements, downloads and SHA-256-verifies model files, runs a self-check), warns if BlackHole is missing, and
prints the start/stop/audio instructions. It never uses `sudo` and never installs Homebrew.
Exit codes: 0 ok, 1 failed, 2 bad option, 3 the optional extra-voices step failed (core setup is fine; this can also mean a core file needed by that step could not be re-fetched), 4 busy, 128+N cancelled.

In another app (Zoom, QuickTime, ...) choose the microphone **BlackHole 2ch**. Install BlackHole with
`brew install --cask blackhole-2ch` (asks for an admin password; log out and in afterwards). To test locally without
BlackHole set `OUT_NAME` in `easy/config.env` to your **headphones** (speakers would feed back into the mic).
The first start asks for Microphone permission for Terminal.

## 4. Changing the voice (what is and is not possible today)

**Easy mode is fixed to one voice**: the sample voice "Tsukuyomi-chan" in model slot 0. The launcher refuses to start
if slot 0 is anything else (`check_slot_sample` in `easy/vc_easy.py`). What you *can* change, in `easy/config.env`
(created on first start; edit, save, restart):

| Setting | Meaning |
|---|---|
| `PITCH=0` | Pitch shift in semitones (-24..24). This is the supported way to make the voice higher or lower. |
| `CHUNK=64` | Block size (x128 samples). Larger = fewer dropouts, more delay. |
| `MIC_NAME=` | Part of the microphone name; empty = built-in MacBook microphone. |
| `OUT_NAME=BlackHole 2ch` | Output device. |
| `PORT=18888` | Local server port. |

Example: `PITCH=5`, then start again.

**Switching to a different voice model is NOT supported by easy mode.** The optional extra voices
(`bash setup.sh --extra-voices`, or `bash easy/get_models_standalone.sh --no-install --extra-voices`) only download
files into `easy/drop-in/extra-voices/` (an Arijit Singh RVC zip, a Tamil female `.pth` and its `.index`, all
SHA-256-verified). The launcher expects ONNX models and does **not load** them. Using them would need either
converting them to ONNX or running the upstream server and web UI by hand; that route is not set up or tested here.

## 5. Layout of what was added

| Path | Purpose |
|---|---|
| `setup.sh` | Root bootstrap wrapper described above. |
| `easy/setup.sh` | Builds/verifies the environment (idempotent; a warm run takes seconds). |
| `easy/vc_easy.py`, `easy/VoiceChanger.command` | Launcher/supervisor: starts the server headless, selects devices, verifies audio, shuts down cleanly. |
| `easy/provision.py`, `easy/selfcheck.py` | Model download/verification and the environment self-check. |
| `easy/get_models_standalone.sh`, `easy/download_models.command` | Download model files to `easy/drop-in/` (for blocked networks) and place them. |
| `easy/test_*.py`, `easy/testsupport/` | Test suites (stdlib `unittest`). |
| `easy/README.md` | End-user guide (shorter than this file). |
| `easy/.venv`, `easy/data`, `easy/logs`, `easy/drop-in`, `easy/config.env`, `easy/server.log` | Local runtime state, gitignored. |

## 6. Downloads blocked, rebuild, logs

- Blocked downloads: put the files listed in `easy/README.md` into `easy/drop-in/` and run `bash setup.sh` again.
  Files are checked against pinned SHA-256 values; a mismatch means delete and re-download.
- Rebuild a damaged environment: `rm -rf easy/.venv easy/.setup_done && bash setup.sh`.
  Re-running setup only re-verifies; it does not guarantee a repair of a damaged venv.
- Logs: `easy/server.log` (server) and `easy/logs/` (setup steps).
- "Already running": another launcher or setup holds `easy/.lock`; close it first.

## 7. Tests

```bash
python3 -m unittest easy.test_setup_root             # 38 tests: root setup.sh (hermetic: stub brew/uv, bash 3.2)
python3 -m unittest easy.test_get_models_standalone  # 27 tests: downloader, incl. pseudo-terminal tests
python3 -m unittest discover -s easy -p 'test_*.py'  # everything
```

## 8. Design decisions worth knowing

- RVC torch models run on **CPU** in the launcher (`VC_FORCE_CPU=1`): the hubert step uses ops that MPS lacks.
  The ONNX voice model can use CoreML (`VC_COREML=0` turns it off).
- Model files are pinned by SHA-256; nothing is loaded before it matches.
- `setup.sh` serialises against the launcher with `fcntl.flock` on `easy/.lock`, held separately for each step (not while `brew` runs or between steps). On Ctrl-C it terminates the whole
  process group of the running step and releases the lock only after the group is gone (it keeps waiting, with a warning, if a process refuses to die). Signals sent to the wrapper alone are forwarded too.
- Real-time speed depends on machine load: on a busy M3 Air a 0.51 s audio block took 0.39 to 1.24 s to convert, so
  stutter is possible under load.

## 9. Verification status and known gaps

Verified (one machine: Apple Silicon, macOS 26, system bash 3.2.57): the unit/integration suites listed above;
a warm `bash setup.sh` run (see PR #1 for the latest results).
**Not verified:** a cold setup on a pristine Mac (no venv, no Homebrew, no uv), the real `brew install` paths,
BlackHole installation, and conversion quality inside Zoom or other apps. Treat first-time setup on a new machine
as untested until someone runs it and reports back.
