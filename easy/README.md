# Voice Changer (easy mode, macOS)

Changes your voice in real time into the sample voice (Tsukuyomi-chan). Apple Silicon Macs only.
Other apps hear the converted voice when you pick **BlackHole 2ch** as the microphone.
The converted voice is not played through your speakers.

## First run
1. Double-click `easy/VoiceChanger.command`. If macOS blocks it, right-click it, choose Open, then Open again.
2. The first run installs about 2 GB and can take several minutes. Later starts are quick.
3. If BlackHole 2ch is missing and you started the launcher from a Terminal, it offers to install it with Homebrew (no offer when there is no interactive terminal). That asks for your
   admin password once, and you may need to log out and back in. Manual: `brew install --cask blackhole-2ch`
4. Allow Terminal under System Settings > Privacy & Security > Microphone.

## Using it
In Zoom, QuickTime or Voice Memos, choose **BlackHole 2ch** as the microphone.
Keep the launcher window open. Stop with Ctrl-C, or close the window.

## Downloads blocked by a proxy (drop-in)
If the first run cannot download model files, download these into `easy/drop-in/`, then start again:
- hubert_base.pt: https://huggingface.co/ddPn08/rvc-webui-models/resolve/main/embeddings/hubert_base.pt
- rmvpe_20231006.onnx: https://huggingface.co/wok000/weights_gpl/resolve/main/rmvpe/rmvpe_20231006.onnx
- tsukuyomi_v2_40k_e100_simple.onnx: https://huggingface.co/wok000/vcclient_model/resolve/main/rvc_v2_alpha/tsukuyomi-chan/tsukuyomi_v2_40k_e100_simple.onnx
- tsukuyomi-chan.png: https://huggingface.co/wok000/vcclient_model/resolve/main/rvc_v2_alpha/tsukuyomi-chan/tsukuyomi-chan.png

Downloaded model files are checked against fixed SHA-256 checksums before they are ever loaded; if a checksum does not match, delete the file and download it again.

## Settings: easy/config.env
Edit, save, then start again.
- `PORT`: local server port (default 18888).
- `CHUNK`: audio block size in units of 128 samples (16 to 512, default 64). Smaller means lower delay,
  more CPU use and more risk of dropouts. Raise it if you hear crackling.
- `PITCH`: pitch shift in semitones (default 0).
- `MIC_NAME`: part of your microphone's name. Empty means the MacBook microphone.
- `OUT_NAME`: virtual output device (default `BlackHole 2ch`).

## Logs
Server output goes to `easy/server.log`.

## Troubleshooting
- **BlackHole 2ch not found**: install it (step 3 above), then start again.
- **Microphone silent warning**: allow Terminal under Microphone privacy, then start again.
- **Port already in use**: another program uses the port. Change `PORT` in config.env.
- **Already running**: another launcher window is open. Close it first.
- **Anything else**: read the last lines of `easy/server.log`.

## Trying it without BlackHole (local test)

BlackHole is only needed so *other apps* can hear the converted voice. To check that the voice
changer itself works, send the output to your Mac speakers or headphones instead:

1. Open `easy/config.env` and set `OUT_NAME=MacBook Pro Speakers` (or the name of your headphones).
2. **Use headphones**, otherwise the speakers feed back into the microphone.
3. Start the launcher. When it prints "VERIFIED: converted voice is reaching ...", speak and you
   should hear the converted voice.

If the Mac says the microphone is blocked, allow Terminal under
System Settings > Privacy & Security > Microphone and start again.

If the launcher says "This Mac needs a larger audio buffer", it raised `CHUNK` automatically for
smooth audio (a little more delay).
