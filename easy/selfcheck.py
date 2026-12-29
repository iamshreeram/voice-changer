#!/usr/bin/env python3
"""Self-check for the voice-changer server environment. Run with easy/.venv/bin/python.

Runs from easy/data with server/ on sys.path, the way the server runs. Prints one OK or FAIL line
per check and exits 0 only when every check passed. Every model file is checked against its pinned
SHA-256 (provision.PINNED) BEFORE the loader that opens it runs.

Checks:
  1. the modules the server imports at startup
  2. provisioned assets verify offline (provision.py --offline)
  3. slot 0 is the sample Tsukuyomi-chan_o and its model opens in onnxruntime
  4. hubert_base.pt loads through the server's EmbedderManager (FairseqHubert)
  5. rmvpe.onnx loads through the server's PitchExtractorManager and extracts f0 from 1 s of server/test.wav

Not covered: a full slot-0 voice conversion (VoiceChangerManager.changeVoice). The launcher's /test
check exercises that path against the running server.
"""

import importlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HERE)
SERVER_DIR = os.path.join(REPO_DIR, "server")
DATA_DIR = os.path.join(HERE, "data")
SAMPLE_ID = "Tsukuyomi-chan_o"
F0_WINDOW = 160  # server RVC hop size at 16 kHz

SERVER_MODULES = [
    "const",
    "data.ModelSlot",
    "data.ModelSample",
    "mods.log_control",
    "mods.ssl",
    "Exceptions",
    "voice_changer.VoiceChangerParamsManager",
    "voice_changer.utils.VoiceChangerParams",
    "voice_changer.VoiceChangerManager",
    "voice_changer.VoiceChangerV2",
    "voice_changer.RVC.RVCr2",
    "voice_changer.RVC.embedder.EmbedderManager",
    "voice_changer.RVC.pitchExtractor.PitchExtractorManager",
    "voice_changer.RVC.inferencer.InferencerManager",
    "voice_changer.RVC.RVCModelSlotGenerator",
    "voice_changer.ModelSlotManager",
    "downloader.SampleDownloader",
    "downloader.WeightDownloader",
    "restapi.MMVC_Rest",
    "sio.MMVC_SocketIOApp",
    "voice_changer.RVC.embedder.FairseqHubert",
    "voice_changer.RVC.pitchExtractor.RMVPEOnnxPitchExtractor",
    "voice_changer.RVC.deviceManager.DeviceManager",
]

# The server's argparse defaults (server/MMVCServerSIO.py), with the default RVC path's files.
SERVER_PARAM_DEFAULTS = dict(
    model_dir="model_dir",
    content_vec_500="pretrain/checkpoint_best_legacy_500.pt",
    content_vec_500_onnx="pretrain/content_vec_500.onnx",
    content_vec_500_onnx_on=True,
    hubert_base="pretrain/hubert_base.pt",
    hubert_base_jp="pretrain/rinna_hubert_base_jp.pt",
    hubert_soft="pretrain/hubert/hubert-soft-0d54a1f4.pt",
    nsf_hifigan="pretrain/nsf_hifigan/model",
    sample_mode="production",
    crepe_onnx_full="pretrain/crepe_onnx_full.onnx",
    crepe_onnx_tiny="pretrain/crepe_onnx_tiny.onnx",
    rmvpe="pretrain/rmvpe.pt",
    rmvpe_onnx="pretrain/rmvpe.onnx",
    whisper_tiny="pretrain/whisper_tiny.pt",
)

failures = []


def check(name, function):
    try:
        detail = function()
    except Exception as exc:  # every check reports its own failure and the run continues
        failures.append(name)
        print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
        return
    suffix = f": {detail}" if detail else ""
    print(f"OK   {name}{suffix}", flush=True)


def check_server_imports():
    for module_name in SERVER_MODULES:
        importlib.import_module(module_name)
    return f"{len(SERVER_MODULES)} modules"


def load_provision():
    """Load easy/provision.py once under the name 'provision' (the tests share this module object)."""
    if "provision" not in sys.modules:
        spec = importlib.util.spec_from_file_location("provision", os.path.join(HERE, "provision.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["provision"] = module
        spec.loader.exec_module(module)
    return sys.modules["provision"]


def verify_pin_before_load(relpath, pin_name):
    """Raise unless the file under DATA_DIR matches its pinned SHA-256. Every loader check calls this first."""
    load_provision().verify_pin(os.path.join(DATA_DIR, relpath), pin_name)


def check_assets_offline():
    provision = load_provision()
    code = provision.main(["--offline"])
    if code != 0:
        raise RuntimeError(f"provision.py --offline exited {code}")
    return "manifest matches"


def load_slot0_params():
    params_path = os.path.join(DATA_DIR, "model_dir", "0", "params.json")
    with open(params_path, "r", encoding="utf-8") as handle:
        params = json.load(handle)
    if params.get("sampleId") != SAMPLE_ID:
        raise RuntimeError(f"slot 0 sampleId is {params.get('sampleId')!r}, expected {SAMPLE_ID!r}")
    return params


def check_slot0_model():
    params = load_slot0_params()
    model_relpath = os.path.join("model_dir", str(0), params["modelFile"])
    verify_pin_before_load(model_relpath, params["modelFile"])  # pinned SHA-256 before onnxruntime opens it
    import onnxruntime

    model_path = os.path.join(DATA_DIR, model_relpath)
    onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return f"{SAMPLE_ID} ({params['modelFile']})"


def server_params():
    from voice_changer.utils.VoiceChangerParams import VoiceChangerParams

    return VoiceChangerParams(**SERVER_PARAM_DEFAULTS)


def check_hubert():
    verify_pin_before_load(os.path.join("pretrain", "hubert_base.pt"), "hubert_base.pt")  # before fairseq loads it
    import torch
    from voice_changer.RVC.embedder.EmbedderManager import EmbedderManager

    EmbedderManager.initialize(server_params())
    embedder = EmbedderManager.getEmbedder("hubert_base", False, torch.device("cpu"))
    if embedder is None:
        raise RuntimeError("EmbedderManager returned no embedder")
    return type(embedder).__name__


def check_rmvpe_f0():
    verify_pin_before_load(os.path.join("pretrain", "rmvpe.onnx"), "rmvpe_20231006.onnx")  # before onnxruntime
    import librosa
    import numpy as np
    import soundfile

    from voice_changer.RVC.pitchExtractor.PitchExtractorManager import PitchExtractorManager

    PitchExtractorManager.initialize(server_params())
    extractor = PitchExtractorManager.getPitchExtractor("rmvpe_onnx", -1)

    wav_path = os.path.join(SERVER_DIR, "test.wav")
    audio, sample_rate = soundfile.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    one_second = audio[: sample_rate]
    audio16k = librosa.resample(one_second, orig_sr=sample_rate, target_sr=16000)
    frames = len(audio16k) // F0_WINDOW
    pitchf = np.zeros(frames, dtype=np.float32)
    f0 = extractor.extract(audio16k.astype(np.float32), pitchf, 0, 16000, F0_WINDOW)
    f0 = np.asarray(f0)
    if f0.size == 0 or not np.all(np.isfinite(f0)):
        raise RuntimeError(f"rmvpe returned an invalid f0 array (shape {f0.shape})")
    return f"{type(extractor).__name__}, {f0.size} frames from 1 s of test.wav"


def main():
    if not os.path.isdir(DATA_DIR):
        print(f"FAIL setup: {DATA_DIR} does not exist; run easy/provision.py first", flush=True)
        return 1
    os.chdir(DATA_DIR)
    sys.path.insert(0, SERVER_DIR)

    check("server startup imports", check_server_imports)
    check("provisioned assets verify", check_assets_offline)
    check("slot 0 is the sample model", check_slot0_model)
    check("hubert loads via server EmbedderManager", check_hubert)
    check("rmvpe_onnx loads and extracts f0", check_rmvpe_f0)

    passed = 5 - len(failures)
    if failures:
        print(f"selfcheck: {len(failures)} check(s) FAILED: {', '.join(failures)}", flush=True)
        return 1
    print(f"selfcheck: all {passed} checks passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
