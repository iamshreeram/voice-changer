"""Subprocess helper for the starved-queue tests (easy/test_integration_server.py, StarvedQueueTests).

Runs under easy/.venv/bin/python with cwd = a temp directory. `sounddevice` is replaced by a fake module before the
server code is imported, so no audio device is opened and no model is loaded. The voice-changer callbacks are a stub
that echoes each input block; nothing here converts audio.

  python starved_probe.py callbacks
      Drives the REAL ServerDevice headless callbacks (no stream is opened): an empty output queue, an input block,
      the consumed output block, then another empty output queue. Prints one line: PROBE_RESULT <json>

  python starved_probe.py runner <port>
      Drives the same callbacks into a starved state (input frames received, output underruns counted), starts one
      non-daemon thread that stays blocked forever, then runs the REAL HeadlessRunner (server/MMVCServerSIO.py, the
      --headless path) on 127.0.0.1:<port> serving a stub ASGI app. Prints PRECONDITIONS <json> before serving, then
      blocks in HeadlessRunner.run() until a stop signal. Exit is HeadlessRunner's own os._exit path.
"""
import importlib.util
import json
import os
import sys
import threading
import types

import numpy as np

TESTSUPPORT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.join(os.path.dirname(os.path.dirname(TESTSUPPORT_DIR)), "server")
BLOCK = 64  # frames per callback block


class _NoAudioDevice(object):
    def __init__(self, *args, **kwargs):
        raise RuntimeError("the starved-queue probe must never open an audio stream")


def install_fake_sounddevice():
    fake = types.ModuleType("sounddevice")
    fake.default = types.SimpleNamespace(blocksize=None, device=None)
    fake.InputStream = _NoAudioDevice
    fake.OutputStream = _NoAudioDevice
    fake.Stream = _NoAudioDevice
    fake.WasapiSettings = _NoAudioDevice
    fake.PortAudioError = RuntimeError
    fake._terminate = lambda: None
    fake._initialize = lambda: None
    sys.modules["sounddevice"] = fake


class StubCallbacks(object):
    """Stands in for the voice changer: echoes the block. Implements the ServerDeviceCallbacks protocol."""

    def on_request(self, unpacked):
        return unpacked, [0.0, 0.0, 0.0]

    def emitTo(self, performance):
        pass

    def get_processing_sampling_rate(self):
        return 48000

    def setInputSamplingRate(self, sr):
        pass

    def setOutputSamplingRate(self, sr):
        pass


def rms(block):
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))


def drive_starved_sequence(dev):
    """empty output -> input block -> consumed output -> empty output. Returns what the callbacks wrote."""
    starved_1 = np.full((BLOCK, 1), 0.5, dtype=np.float32)
    dev.audioOutput_callback(starved_1, BLOCK, None, None)
    indata = np.full((BLOCK, 1), 0.25, dtype=np.float32)
    dev.audioInput_callback_outQueue(indata, BLOCK, None, None)
    queued = dev.outQueue.qsize()
    consumed = np.zeros((BLOCK, 1), dtype=np.float32)
    dev.audioOutput_callback(consumed, BLOCK, None, None)
    starved_2 = np.full((BLOCK, 1), 0.5, dtype=np.float32)
    dev.audioOutput_callback(starved_2, BLOCK, None, None)
    return {
        "queued_after_input": queued,
        "starved_1_rms": rms(starved_1),
        "consumed_rms": rms(consumed),
        "starved_2_rms": rms(starved_2),
        "pending_after": dev.outQueue.qsize(),
    }


def callbacks_mode():
    from voice_changer.Local.ServerDevice import ServerDevice, enableHeadless

    enableHeadless()  # what runHeadless() does first; the flag is read when ServerDevice is built
    dev = ServerDevice(StubCallbacks())
    seq = drive_starved_sequence(dev)
    result = {
        "headless": dev.headless,
        "statsEnabled": dev.statsEnabled,
        "stats": dict(dev.serverAudioStats),
        "sequence": seq,
    }
    print("PROBE_RESULT " + json.dumps(result, sort_keys=True), flush=True)
    return 0


async def stub_app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"ok"})


def runner_mode(port):
    # Import the real module without running __main__: argv is what its module-level arg parser reads.
    sys.argv = ["MMVCServerSIO.py", "--headless", "1", "-p", str(port), "--host", "127.0.0.1"]
    spec = importlib.util.spec_from_file_location("vc_starved_probe_mmvc", os.path.join(SERVER_DIR, "MMVCServerSIO.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    from voice_changer.Local.ServerDevice import ServerDevice, enableHeadless

    enableHeadless()
    dev = ServerDevice(StubCallbacks())
    dev.serverAudioStats["streamsOpen"] = True  # no stream is opened; the flag marks the capture as active
    seq = drive_starved_sequence(dev)

    never = threading.Event()
    blocked = threading.Thread(target=never.wait, name="starved-worker", daemon=False)  # non-daemon, blocked forever
    blocked.start()

    stats = dict(dev.serverAudioStats)
    print("PRECONDITIONS " + json.dumps({
        "headless": dev.headless,
        "streamsOpen": stats["streamsOpen"],
        "inFrames": stats["inFrames"],
        "underruns": stats["underruns"],
        "outFrames": stats["outFrames"],
        "blocked_alive": blocked.is_alive(),
        "sequence": seq,
    }, sort_keys=True), flush=True)

    runner = module.HeadlessRunner(stub_app, "127.0.0.1", port, "critical")
    runner.run()  # never returns: HeadlessRunner exits the process itself
    return 1


def main(argv):
    install_fake_sounddevice()
    if len(argv) >= 2 and argv[1] == "callbacks":
        return callbacks_mode()
    if len(argv) >= 3 and argv[1] == "runner":
        return runner_mode(int(argv[2]))
    print("usage: starved_probe.py callbacks | runner <port>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
