"""Headless route surface, slot-0 pinning and startup slot rules (STEP 11a, validator S1).

Each scenario runs in its own interpreter (easy/.venv/bin/python) because enableHeadless() sets a
process-wide flag. The probe builds the real MMVC_Rest app and VoiceChangerManager, serves them with
uvicorn on an ephemeral 127.0.0.1 port, and talks to them over HTTP with urllib.

Stubbed in the probe (and only there):
  - RVCr2 (the model loader) is a Mock that records the modelFile it is given and returns a Mock.
  - VoiceChangerV2 (the voice-changer wrapper) is a Mock.
  - getSampleInfos (a network catalog fetch done by /info) returns [].
  - ServerDevice.start is a no-op, so no audio device is opened.
No model file is real: slot files are empty placeholders and the loader never reads them.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest

EASY_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.join(os.path.dirname(EASY_DIR), "server")
VENV_PYTHON = os.path.join(EASY_DIR, ".venv", "bin", "python")
SKIP_REASON = "easy/.venv is missing: run easy/setup.sh first (the server needs the venv's torch/fastapi)"
SENTINEL = "@@RESULT@@"
APPROVED = "tsukuyomi_v2_40k_e100_simple.onnx"

# Every route of the headless app. A new route must be added here on purpose.
EXPECTED_HEADLESS_ROUTES = {
    "GET /api/hello",
    "GET /info",
    "GET /performance",
    "POST /update_settings",
    "POST /test",
    "ROUTE /openapi.json",
    "ROUTE /docs",
    "ROUTE /docs/oauth2-redirect",
    "ROUTE /redoc",
    "MOUNT /tmp",
    "MOUNT /upload_dir",
    "MOUNT /model_dir",
}
# Model-mutating routes: upload, load, export, merge or rewrite a slot. Headless never registers them.
REMOVED_IN_HEADLESS = {
    "POST /upload_file",
    "POST /concat_uploaded_file",
    "POST /load_model",
    "GET /onnx",
    "POST /merge_model",
    "POST /update_model_default",
    "POST /update_model_info",
    "POST /upload_model_assets",
}
# GUI-only static mounts (the UI and the model_dir_static assets).
GUI_ONLY_MOUNTS = {"MOUNT /front", "MOUNT /trainer", "MOUNT /recorder", "MOUNT /model_dir_static"}
EXPECTED_GUI_ROUTES = EXPECTED_HEADLESS_ROUTES | REMOVED_IN_HEADLESS | GUI_ONLY_MOUNTS

PROBE = r'''
import json, os, socket, sys, threading, time, urllib.error, urllib.parse, urllib.request
from unittest import mock

spec = json.loads(sys.argv[1])
sys.path.insert(0, spec["serverDir"])
os.makedirs("model_dir", exist_ok=True)
for number, slotParams in spec["slots"].items():
    slotDir = os.path.join("model_dir", number)
    os.makedirs(slotDir, exist_ok=True)
    if slotParams.get("modelFile"):
        open(os.path.join(slotDir, slotParams["modelFile"]), "wb").close()
    with open(os.path.join(slotDir, "params.json"), "w", encoding="utf-8") as handle:
        json.dump(slotParams, handle)
if spec["stored"] is not None:
    with open("stored_setting.json", "w", encoding="utf-8") as handle:
        json.dump(spec["stored"], handle)

from fastapi.routing import APIRoute
from starlette.routing import Mount
import voice_changer.RVC.RVCr2 as rvcModule
import voice_changer.VoiceChangerManager as managerModule
from voice_changer.Local.ServerDevice import ServerDevice, enableHeadless
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams
from voice_changer.RVC.pitchExtractor.PitchExtractorManager import PitchExtractorManager

if spec["headless"]:
    enableHeadless()

# realRvc keeps the real RVCr2 and VoiceChangerV2; only the pitch loader and the pipeline factory are mocked.
realRvc = bool(spec.get("realRvc"))
loaded = []
pitchLoaded = []
pipelineCalls = []
RealRVCr2 = rvcModule.RVCr2

def recordLoad(params, slotInfo):
    loaded.append(slotInfo.modelFile)
    if realRvc:
        return RealRVCr2(params, slotInfo)
    return mock.MagicMock(name="rvcModel")

def recordPitch(pitchType, gpu):
    pitchLoaded.append(pitchType)
    return mock.MagicMock(name="pitchExtractor")

def fakePipeline(params, slotInfo, gpu, f0Detector):
    pipelineCalls.append(f0Detector)
    PitchExtractorManager.getPitchExtractor(f0Detector, gpu)
    pipeline = mock.MagicMock(name="pipeline")
    pipeline.getPipelineInfo.return_value = "fake pipeline"
    return pipeline

rvcMock = mock.Mock(side_effect=recordLoad)
v2Mock = mock.Mock(name="VoiceChangerV2")
v2Mock.return_value.get_info.return_value = {}
patches = [
    mock.patch.object(rvcModule, "RVCr2", rvcMock),
    mock.patch.object(managerModule, "getSampleInfos", lambda mode: []),
    mock.patch.object(ServerDevice, "start", lambda self: None),
    mock.patch.object(PitchExtractorManager, "loadPitchExtractor", mock.Mock(side_effect=recordPitch)),
    mock.patch.object(rvcModule, "createPipeline", fakePipeline),
]
if not realRvc:
    patches.append(mock.patch.object(managerModule, "VoiceChangerV2", v2Mock))
for patch in patches:
    patch.start()

params = VoiceChangerParams(
    model_dir="model_dir", content_vec_500="", content_vec_500_onnx="", content_vec_500_onnx_on=False,
    hubert_base="", hubert_base_jp="", hubert_soft="", nsf_hifigan="", sample_mode="production",
    crepe_onnx_full="", crepe_onnx_tiny="", rmvpe="", rmvpe_onnx="", whisper_tiny="",
)
manager = managerModule.VoiceChangerManager(params)
startupLoaded = list(loaded)
startupPitch = list(pitchLoaded)

from restapi.MMVC_Rest import MMVC_Rest
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probeSocket:
    probeSocket.bind(("127.0.0.1", 0))
    port = probeSocket.getsockname()[1]
app = MMVC_Rest.get_instance(manager, params, [], port, headless=spec["headless"])

routes = []
for route in app.routes:
    if isinstance(route, APIRoute):
        for method in sorted(route.methods):
            routes.append(method + " " + route.path)
    elif isinstance(route, Mount):
        routes.append("MOUNT " + route.path)
    else:
        routes.append("ROUTE " + route.path)

import uvicorn
server = uvicorn.Server(uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="warning"))
server.install_signal_handlers = lambda: None
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
deadline = time.time() + 60
while not server.started and time.time() < deadline:
    time.sleep(0.05)
if not server.started:
    raise SystemExit("probe server did not start")

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def call(method, path, form):
    body, headers = None, {}
    if form is not None:
        body = urllib.parse.urlencode(form).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    request = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=body, method=method, headers=headers)
    try:
        with opener.open(request, timeout=60) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")

steps = []
for method, path, form in spec["requests"]:
    status, text = call(method, path, form)
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    steps.append({"request": method + " " + path, "status": status, "json": parsed,
                  "text": text[:300], "loads": len(loaded), "pitches": len(pitchLoaded),
                  "pipelines": len(pipelineCalls)})

storedAfter = None
if os.path.exists("stored_setting.json"):
    with open("stored_setting.json", "r", encoding="utf-8") as handle:
        storedAfter = json.load(handle)

direct = None
if realRvc and getattr(manager, "voiceChangerModel", None) is not None:
    accepted = manager.voiceChangerModel.update_settings("f0Detector", "crepe_tiny")
    direct = {"accepted": accepted, "f0Detector": manager.voiceChangerModel.settings.f0Detector,
              "pitches": len(pitchLoaded)}
server.should_exit = True
thread.join(10)
result = {"routes": sorted(routes), "startupLoaded": startupLoaded, "steps": steps,
          "loaded": list(loaded), "storedAfter": storedAfter, "startupPitch": startupPitch,
          "pitchLoaded": list(pitchLoaded), "pipelineCalls": list(pipelineCalls),
          "headlessKeys": sorted(managerModule.HEADLESS_SETTING_KEYS), "direct": direct}
sys.stdout.write("%s%s\n" % ("@@RESULT@@", json.dumps(result)))
sys.stdout.flush()
os._exit(0)
'''

_PROBE_CACHE = {}


def approvedParams(modelFile=APPROVED, modelType="onnxRVC", voiceChangerType="RVC"):
    return {
        "sampleId": "Tsukuyomi-chan_o",
        "modelFile": modelFile,
        "iconFile": "",
        "voiceChangerType": voiceChangerType,
        "modelType": modelType,
        "samplingRate": 40000,
        "f0": True,
        "name": "Tsukuyomi-chan_o",
    }


def settingsForm(slotValue):
    return {"key": "modelSlotIndex", "val": str(slotValue)}


def removedRouteRequests():
    return [
        ("POST", "/load_model", {"slot": "0", "isHalf": "false", "params": "{}"}),
        ("POST", "/upload_file", {"filename": "x.onnx"}),
        ("POST", "/concat_uploaded_file", {"filename": "x.onnx", "filenameChunkNum": "1"}),
        ("GET", "/onnx", None),
        ("POST", "/merge_model", {"request": "{}"}),
        ("POST", "/update_model_default", None),
        ("POST", "/update_model_info", {"newData": "{}"}),
        ("POST", "/upload_model_assets", {"params": "{}"}),
    ]


@unittest.skipUnless(os.path.exists(VENV_PYTHON), SKIP_REASON)
class ProbeCase(unittest.TestCase):
    def runProbe(self, headless, slots=None, stored=None, requests=(), realRvc=False):
        root = tempfile.mkdtemp(prefix="vc headless routes ", dir="/tmp")
        self.addCleanup(shutil.rmtree, root, True)
        work = os.path.join(root, "work")
        os.makedirs(os.path.join(work, "model_dir_static"))
        os.makedirs(os.path.join(root, "client", "demo", "dist"))  # ../client/demo/dist from work/
        spec = {"serverDir": SERVER_DIR, "headless": headless, "slots": slots or {},
                "stored": stored, "requests": [list(item) for item in requests], "realRvc": realRvc}
        completed = subprocess.run(
            [VENV_PYTHON, "-c", PROBE, json.dumps(spec)],
            cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=300,
        )
        lines = [line for line in completed.stdout.splitlines() if line.startswith(SENTINEL)]
        if completed.returncode != 0 or not lines:
            tail = "\n".join(completed.stderr.splitlines()[-20:])
            self.fail("probe failed (exit %s):\n%s" % (completed.returncode, tail))
        return json.loads(lines[-1][len(SENTINEL):])


def cachedProbe(key, make):
    """Run one expensive probe once per test process and share its result between tests."""
    if key not in _PROBE_CACHE:
        _PROBE_CACHE[key] = make()
    return _PROBE_CACHE[key]


HEADLESS_SURFACE_REQUESTS = (
    [("GET", "/info", None)]
    + removedRouteRequests()
    + [
        ("POST", "/update_settings", settingsForm(3)),
        ("POST", "/update_settings", settingsForm(0)),
        ("POST", "/update_settings", {"key": "gpu", "val": "0"}),
    ]
)
# Step indices for HEADLESS_SURFACE_REQUESTS: 0 = GET /info, 1..8 = removed routes,
# 9 = slot 3 refused, 10 = slot 0 accepted, 11 = gpu setting.
REMOVED_FIRST, REFUSED, ACCEPTED, OTHER = 1, 9, 10, 11


class HeadlessRouteSurfaceTests(ProbeCase):
    def headlessResult(self):
        return cachedProbe("headless-surface", lambda: self.runProbe(
            True, slots={"0": approvedParams()}, requests=HEADLESS_SURFACE_REQUESTS))

    def test_1_headless_registers_exactly_the_expected_routes(self):
        routes = set(self.headlessResult()["routes"])
        self.assertEqual(routes, EXPECTED_HEADLESS_ROUTES,
                         "extra: %s missing: %s" % (sorted(routes - EXPECTED_HEADLESS_ROUTES),
                                                    sorted(EXPECTED_HEADLESS_ROUTES - routes)))
        self.assertTrue(routes.isdisjoint(REMOVED_IN_HEADLESS))

    def test_1b_removed_routes_return_404_and_load_nothing(self):
        result = self.headlessResult()
        startupCount = len(result["startupLoaded"])
        removed = result["steps"][REMOVED_FIRST:REMOVED_FIRST + len(REMOVED_IN_HEADLESS)]
        self.assertEqual([step["request"] for step in removed],
                         ["%s %s" % (method, path) for method, path, _ in removedRouteRequests()])
        for step in removed:
            self.assertEqual(step["status"], 404, step["request"])
            self.assertEqual(step["loads"], startupCount, step["request"])

    def test_1c_settings_slot_3_is_refused_with_400_and_loads_nothing(self):
        result = self.headlessResult()
        before = result["steps"][REFUSED - 1]
        refused = result["steps"][REFUSED]
        self.assertEqual(refused["request"], "POST /update_settings")
        self.assertEqual(refused["status"], 400, refused["text"])
        self.assertEqual(refused["loads"], before["loads"])

    def test_1d_settings_slot_0_is_accepted_and_reloads_the_approved_model(self):
        result = self.headlessResult()
        accepted = result["steps"][ACCEPTED]
        self.assertEqual(accepted["status"], 200, accepted["text"])
        self.assertEqual(accepted["json"]["modelSlotIndex"], 0)
        self.assertIsNone(accepted["json"]["lastError"])
        self.assertEqual(accepted["loads"], result["steps"][REFUSED]["loads"] + 1)
        self.assertEqual(result["loaded"][-1], APPROVED)

    def test_1e_other_settings_still_work_and_slot_choices_are_never_saved(self):
        result = self.headlessResult()
        self.assertEqual(result["steps"][OTHER]["status"], 200, result["steps"][OTHER]["text"])
        self.assertNotIn("modelSlotIndex", result["storedAfter"] or {})


class GuiRouteBaselineTests(ProbeCase):
    def guiResult(self):
        return cachedProbe("gui", lambda: self.runProbe(
            False,
            slots={"0": approvedParams(), "3": approvedParams("extra_voice.onnx")},
            stored={"modelSlotIndex": 3},
            requests=[("GET", "/info", None), ("POST", "/update_settings", settingsForm(3))],
        ))

    def test_2_gui_keeps_every_original_route(self):
        routes = set(self.guiResult()["routes"])
        self.assertEqual(routes, EXPECTED_GUI_ROUTES,
                         "extra: %s missing: %s" % (sorted(routes - EXPECTED_GUI_ROUTES),
                                                    sorted(EXPECTED_GUI_ROUTES - routes)))
        self.assertTrue(REMOVED_IN_HEADLESS <= routes)

    def test_2b_gui_minus_headless_is_exactly_the_removed_routes_and_gui_mounts(self):
        headless = set(cachedProbe("headless-surface", lambda: self.runProbe(
            True, slots={"0": approvedParams()}, requests=HEADLESS_SURFACE_REQUESTS))["routes"])
        gui = set(self.guiResult()["routes"])
        self.assertEqual(gui - headless, REMOVED_IN_HEADLESS | GUI_ONLY_MOUNTS)
        self.assertEqual(headless - gui, set())

    def test_2c_gui_startup_still_restores_the_persisted_slot_and_info_has_no_lastError(self):
        result = self.guiResult()
        self.assertEqual(result["startupLoaded"], ["extra_voice.onnx"])
        info = result["steps"][0]
        self.assertEqual(info["status"], 200)
        self.assertNotIn("lastError", info["json"])
        self.assertEqual(result["steps"][1]["status"], 200)
        self.assertEqual(result["loaded"][-1], "extra_voice.onnx")


class HeadlessStartupTests(ProbeCase):
    def test_3_persisted_nonzero_slot_never_reaches_a_loader_and_is_not_rewritten(self):
        stored = {"modelSlotIndex": 3, "gpu": 0}
        result = self.runProbe(
            True,
            slots={"0": approvedParams(), "3": approvedParams("extra_voice.onnx")},
            stored=stored,
            requests=[("GET", "/info", None)],
        )
        self.assertEqual(result["startupLoaded"], [APPROVED])
        self.assertNotIn("extra_voice.onnx", result["loaded"])
        info = result["steps"][0]["json"]
        self.assertEqual(info["modelSlotIndex"], 0)
        self.assertIsNone(info["lastError"])
        self.assertEqual(result["storedAfter"], stored)

    def test_4_unapproved_slot0_file_is_not_loaded_even_when_asked(self):
        result = self.runProbe(
            True,
            slots={"0": approvedParams("evil.onnx")},
            requests=[("GET", "/info", None), ("POST", "/update_settings", settingsForm(0))],
        )
        self.assertEqual(result["startupLoaded"], [])
        self.assertEqual(result["loaded"], [])
        for step in result["steps"]:
            self.assertEqual(step["status"], 200, step["text"])
            self.assertIn("is not the approved sample", step["json"]["lastError"])

    def test_5_non_onnx_slot0_loader_is_not_loaded(self):
        result = self.runProbe(
            True,
            slots={"0": approvedParams(modelType="pyTorchRVC")},
            requests=[("GET", "/info", None)],
        )
        self.assertEqual(result["loaded"], [])
        lastError = result["steps"][0]["json"]["lastError"]
        self.assertIn("pyTorchRVC", lastError)
        self.assertIn("is not an approved ONNX loader", lastError)

    def test_6_missing_slot0_is_not_loaded(self):
        result = self.runProbe(True, slots={}, requests=[("GET", "/info", None)])
        self.assertEqual(result["loaded"], [])
        self.assertIn("has no model", result["steps"][0]["json"]["lastError"])


# ---- STEP 12a: one-click allowlist and the pinned pitch extractor (validator S1, runtime) ----
REFUSED_F0_VALUES = ["crepe", "crepe_tiny", "crepe_full", "rmvpe", "fcpe", "harvest", "dio", "RMVPE_ONNX", "rmvpe_onnx "]
REFUSED_KEYS = [
    "embedder", "onnxExecutionProvider", "rvcQuality", "dstId", "silentThreshold", "indexRatio", "protect",
    "modelSamplingRate", "recordIO", "passThrough", "speakers", "enableServerAudio", "serverMonitorDeviceId",
    "serverInputAudioGain", "crossFadeOffsetRate", "modelFile", "voiceChangerType", "unknownKey",
]
REFUSAL_TEXT = "not allowed in the one-click mode"
EASY_VC = os.path.join(EASY_DIR, "vc_easy.py")  # read only: the supervisor's real payload
# Runs MMVCServerSIO.py at module level only (its __main__/MMVCServerSIO guards stay false), so no server boots.
SIGHUP_PROBE = r'''
import json, os, runpy, signal, sys
mode, path = sys.argv[1], sys.argv[2]
if mode == "without-sighup":
    del signal.SIGHUP
sys.argv = [path]
sys.path.insert(0, os.path.dirname(path))
namespace = runpy.run_path(path, run_name="stop_table_probe")
names = sorted(signal.Signals(number).name for number in namespace["HEADLESS_STOP_SIGNALS"])
sys.stdout.write("@@RESULT@@" + json.dumps(names) + "\n")
sys.stdout.flush()
'''


def pitchRequests():
    refused = [("POST", "/update_settings", {"key": "f0Detector", "val": value}) for value in REFUSED_F0_VALUES]
    allowed = [("POST", "/update_settings", {"key": "f0Detector", "val": "rmvpe_onnx"})]
    keys = [("POST", "/update_settings", {"key": key, "val": "1"}) for key in REFUSED_KEYS]
    return [("GET", "/info", None)] + refused + allowed + keys


class HeadlessPitchPinTests(ProbeCase):
    def pitchResult(self):
        return cachedProbe("headless-pitch", lambda: self.runProbe(
            True, slots={"0": approvedParams()}, realRvc=True, requests=pitchRequests()))

    def test_p1_refused_f0Detector_values_are_400_and_never_load_a_pitch_extractor(self):
        result = self.pitchResult()
        refused = result["steps"][1:1 + len(REFUSED_F0_VALUES)]
        before = result["steps"][0]["pitches"]
        self.assertEqual(len(refused), len(REFUSED_F0_VALUES))
        for step in refused:
            self.assertEqual(step["status"], 400, step["request"])
            self.assertIn(REFUSAL_TEXT, step["text"])
            self.assertEqual(step["pitches"], before, step["request"])
            self.assertEqual(step["pipelines"], result["steps"][0]["pipelines"], step["request"])

    def test_p2_refused_keys_are_400_and_change_nothing(self):
        result = self.pitchResult()
        start = 2 + len(REFUSED_F0_VALUES)
        keySteps = result["steps"][start:]
        before = result["steps"][start - 1]["pitches"]  # the accepted rmvpe_onnx step reloads the pinned extractor once
        self.assertEqual(len(keySteps), len(REFUSED_KEYS))
        for step in keySteps:
            self.assertEqual(step["status"], 400, step["request"])
            self.assertIn(REFUSAL_TEXT, step["text"])
            self.assertEqual(step["pitches"], before, step["request"])
        stored = result["storedAfter"] or {}
        for key in REFUSED_KEYS:
            self.assertNotIn(key, stored)

    def test_p3_pinned_f0Detector_rmvpe_onnx_is_accepted(self):
        step = self.pitchResult()["steps"][1 + len(REFUSED_F0_VALUES)]
        self.assertEqual(step["status"], 200, step["text"])
        self.assertEqual(step["json"]["f0Detector"], "rmvpe_onnx")

    def test_p4_only_the_pinned_pitch_extractor_ever_loads(self):
        result = self.pitchResult()
        self.assertTrue(result["pitchLoaded"])
        self.assertEqual(set(result["pitchLoaded"]), {"rmvpe_onnx"})
        self.assertEqual(set(result["pipelineCalls"]), {"rmvpe_onnx"})

    def test_p5_the_rvc_model_itself_refuses_an_alternate_f0Detector(self):
        result = self.pitchResult()
        direct = result["direct"]
        self.assertIsNotNone(direct)
        self.assertFalse(direct["accepted"])
        self.assertEqual(direct["f0Detector"], "rmvpe_onnx")
        self.assertEqual(direct["pitches"], result["steps"][-1]["pitches"])


@unittest.skipUnless(os.path.exists(VENV_PYTHON), SKIP_REASON)
class HeadlessRestorePitchTests(ProbeCase):
    def test_p6_persisted_alternate_f0Detector_is_ignored_at_startup_and_never_rewritten(self):
        stored = {"modelSlotIndex": 0, "f0Detector": "crepe_tiny", "gpu": 0}
        result = self.runProbe(True, slots={"0": approvedParams()}, stored=stored, realRvc=True,
                               requests=[("GET", "/info", None)])
        self.assertEqual(result["startupPitch"], ["rmvpe_onnx"])
        self.assertNotIn("crepe_tiny", result["pitchLoaded"])
        self.assertEqual(result["storedAfter"], stored)
        self.assertEqual(result["steps"][0]["json"]["f0Detector"], "rmvpe_onnx")


@unittest.skipUnless(os.path.exists(VENV_PYTHON), SKIP_REASON)
class GuiPitchTests(ProbeCase):
    def test_p7_gui_mode_still_accepts_every_f0Detector(self):
        requests = [("POST", "/update_settings", {"key": "f0Detector", "val": value})
                    for value in ["crepe_tiny", "rmvpe", "crepe"]]
        result = self.runProbe(False, slots={"0": approvedParams()}, stored={"modelSlotIndex": 0},
                               realRvc=True, requests=requests)
        for step in result["steps"]:
            self.assertEqual(step["status"], 200, step["request"] + " " + step["text"])
        self.assertIn("crepe_tiny", result["pitchLoaded"])
        self.assertIn("rmvpe", result["pitchLoaded"])
        self.assertEqual(result["storedAfter"]["f0Detector"], "crepe")


@unittest.skipUnless(os.path.exists(VENV_PYTHON), SKIP_REASON)
class SupervisorPayloadTests(ProbeCase):
    def supervisorPosts(self):
        """The real apply_settings payload from easy/vc_easy.py, recorded (no server, no devices)."""
        import sys
        from unittest import mock

        if EASY_DIR not in sys.path:
            sys.path.insert(0, EASY_DIR)
        import vc_easy

        posted, info = [], {}

        def fakeUpdate(base, key, val, *args, **kwargs):
            posted.append((key, str(val)))
            info[key] = val

        def fakeInfo(base, *args, **kwargs):
            return dict(info, modelSlots=[{"sampleId": vc_easy.SAMPLE_ID}])

        cfg = {"PORT": 18888, "CHUNK": 64, "PITCH": 0, "MIC_NAME": "", "OUT_NAME": "BlackHole 2ch"}
        picked = {"in_index": 1, "out_index": 2}
        with mock.patch.object(vc_easy, "update_setting", fakeUpdate), \
                mock.patch.object(vc_easy, "get_info", fakeInfo):
            vc_easy.apply_settings("http://127.0.0.1:1", cfg, picked, 48000, 64)
        with open(EASY_VC, encoding="utf-8") as handle:
            source = handle.read()
        import re

        literal = set(re.findall(r'update_setting\(\s*[\w.]+,\s*"(\w+)"', source))
        return posted, literal

    def test_p8_every_key_the_supervisor_posts_is_on_the_allowlist_and_accepted(self):
        posted, literal = self.supervisorPosts()
        supervisorKeys = {key for key, _ in posted} | literal
        self.assertIn("serverAudioStated", supervisorKeys)  # start/stop posts in vc_easy.py
        requests = [("POST", "/update_settings", {"key": key, "val": val}) for key, val in posted]
        requests += [("POST", "/update_settings", {"key": "serverAudioStated", "val": v}) for v in ("1", "0")]
        result = self.runProbe(True, slots={"0": approvedParams()}, requests=requests)
        for step in result["steps"]:
            self.assertEqual(step["status"], 200, step["request"] + " " + step["text"])
        self.assertEqual(set(result["headlessKeys"]), supervisorKeys)


@unittest.skipUnless(os.path.exists(VENV_PYTHON), SKIP_REASON)
class StopSignalTableTests(unittest.TestCase):
    """HUP is optional (no SIGHUP on Windows). The real MMVCServerSIO module must import with it absent."""

    def importTable(self, mode):
        work = tempfile.mkdtemp(prefix="vc stop table ", dir="/tmp")
        self.addCleanup(shutil.rmtree, work, True)
        sioPath = os.path.join(SERVER_DIR, "MMVCServerSIO.py")
        completed = subprocess.run(
            [VENV_PYTHON, "-c", SIGHUP_PROBE, mode, sioPath],
            cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=300,
        )
        lines = [line for line in completed.stdout.splitlines() if line.startswith(SENTINEL)]
        if completed.returncode != 0 or not lines:
            tail = "\n".join(completed.stderr.splitlines()[-20:])
            self.fail("module import failed (exit %s):\n%s" % (completed.returncode, tail))
        return json.loads(lines[-1][len(SENTINEL):])

    def test_s1_module_imports_without_sighup_and_keeps_int_and_term(self):
        self.assertEqual(self.importTable("without-sighup"), ["SIGINT", "SIGTERM"])

    def test_s2_control_with_sighup_maps_hup_to_term(self):
        self.assertEqual(self.importTable("with-sighup"), ["SIGHUP", "SIGINT", "SIGTERM"])


# ---------------------------------------------------------------- STEP 13a (F2): saved settings and recordIO

RECORDER_PROBE = r'''
import json, os, sys
from unittest import mock

spec = json.loads(sys.argv[1])
sys.path.insert(0, spec["serverDir"])
os.makedirs(os.path.join("model_dir", "0"), exist_ok=True)
open(os.path.join("model_dir", "0", spec["modelFile"]), "wb").close()
with open(os.path.join("model_dir", "0", "params.json"), "w", encoding="utf-8") as handle:
    json.dump(spec["params"], handle)
if spec["stored"] is not None:
    with open("stored_setting.json", "w", encoding="utf-8") as handle:
        json.dump(spec["stored"], handle)

import voice_changer.RVC.RVCr2 as rvcModule
import voice_changer.VoiceChangerManager as managerModule
from voice_changer.Local.ServerDevice import ServerDevice, enableHeadless
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams

if spec["headless"]:
    enableHeadless()

# Mocked model and voice changer: every update_settings call that reaches them is recorded.
rvcMock = mock.Mock(name="RVCr2")
v2Mock = mock.Mock(name="VoiceChangerV2")
v2Mock.return_value.get_info.return_value = {}
patches = [
    mock.patch.object(rvcModule, "RVCr2", rvcMock),
    mock.patch.object(managerModule, "VoiceChangerV2", v2Mock),
    mock.patch.object(managerModule, "getSampleInfos", lambda mode: []),
    mock.patch.object(ServerDevice, "start", lambda self: None),
]
for patch in patches:
    patch.start()

params = VoiceChangerParams(
    model_dir="model_dir", content_vec_500="", content_vec_500_onnx="", content_vec_500_onnx_on=False,
    hubert_base="", hubert_base_jp="", hubert_soft="", nsf_hifigan="", sample_mode="production",
    crepe_onnx_full="", crepe_onnx_tiny="", rmvpe="", rmvpe_onnx="", whisper_tiny="",
)
manager = managerModule.VoiceChangerManager(params)
for key, val in spec["posts"]:
    manager.update_settings(key, val)

def dispatched(mockObj):
    return [[call.args[0], call.args[1]] for call in mockObj.update_settings.call_args_list]

recordIO = v2Mock.return_value.settings.recordIO
storedAfter = None
if os.path.exists("stored_setting.json"):
    with open("stored_setting.json", "r", encoding="utf-8") as handle:
        storedAfter = json.load(handle)
result = {
    "allowlist": sorted(managerModule.HEADLESS_SETTING_KEYS),
    "loaded": [call.args[1].modelFile for call in rvcMock.call_args_list],
    "v2Dispatched": dispatched(v2Mock.return_value),
    "rvcDispatched": dispatched(rvcMock.return_value),
    "v2RecordIO": recordIO if isinstance(recordIO, int) else None,
    "storedAfter": storedAfter,
}
sys.stdout.write("@@RESULT@@" + json.dumps(result) + "\n")
sys.stdout.flush()
os._exit(0)
'''


@unittest.skipUnless(os.path.exists(VENV_PYTHON), SKIP_REASON)
class RecordingGuardTests(unittest.TestCase):
    """F2: while headless, a saved recordIO or any other saved setting outside the allowlist never reaches the model."""

    def runRecorder(self, headless, stored, posts):
        root = tempfile.mkdtemp(prefix="vc recorder guard ", dir="/tmp")
        self.addCleanup(shutil.rmtree, root, True)
        spec = {"serverDir": SERVER_DIR, "headless": headless, "stored": stored,
                "posts": [list(item) for item in posts], "modelFile": APPROVED, "params": approvedParams()}
        completed = subprocess.run(
            [VENV_PYTHON, "-c", RECORDER_PROBE, json.dumps(spec)],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=300,
        )
        lines = [line for line in completed.stdout.splitlines() if line.startswith(SENTINEL)]
        if completed.returncode != 0 or not lines:
            tail = "\n".join(completed.stderr.splitlines()[-20:])
            self.fail("recorder probe failed (exit %s):\n%s" % (completed.returncode, tail))
        return json.loads(lines[-1][len(SENTINEL):])

    def test_r1_headless_saved_recordio_never_reaches_the_voice_changer_and_the_file_is_not_rewritten(self):
        stored = {"modelSlotIndex": 0, "gpu": 0, "recordIO": 1}
        result = self.runRecorder(True, stored, [("modelSlotIndex", "0"), ("recordIO", "1")])
        self.assertNotIn("recordIO", [key for key, _val in result["v2Dispatched"]])
        self.assertEqual(result["v2RecordIO"], 0)
        self.assertEqual(result["storedAfter"], stored)

    def test_r2_headless_saved_loader_and_model_settings_never_reach_the_model(self):
        stored = {"modelSlotIndex": 0, "gpu": 0, "recordIO": 1, "embedder": "content_vec",
                  "onnxExecutionProvider": "CPUExecutionProvider", "modelSamplingRate": 99,
                  "rvcQuality": 1, "dstId": 7}
        result = self.runRecorder(True, stored, [("modelSlotIndex", "0")])
        dispatched = result["v2Dispatched"] + result["rvcDispatched"]
        allowed = set(result["allowlist"])
        for key, _val in dispatched:
            self.assertIn(key, allowed)
        for name in ("recordIO", "embedder", "onnxExecutionProvider", "modelSamplingRate", "rvcQuality", "dstId"):
            self.assertNotIn(name, [key for key, _val in dispatched])
        self.assertEqual(set(result["loaded"]), {APPROVED})

    def test_r3_gui_still_restores_a_saved_recordio(self):
        result = self.runRecorder(False, {"modelSlotIndex": 0, "recordIO": 1}, [])
        self.assertIn(["recordIO", 1], result["v2Dispatched"])

    def test_r4_headless_recordio_requests_are_refused_and_the_recorder_stays_off(self):
        result = self.runRecorder(True, None, [("recordIO", "1"), ("recordIO", "2")])
        self.assertNotIn("recordIO", [key for key, _val in result["v2Dispatched"]])
        self.assertEqual(result["v2RecordIO"], 0)


if __name__ == "__main__":
    unittest.main()
