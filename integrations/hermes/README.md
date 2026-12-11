# watchreel for Hermes Agent

A portable Hermes plugin for [watchreel](https://github.com/chevgan/watchreel). It gives the agent the watchreel MCP server and a skill that says how to use it.

watchreel turns a video into a report the agent can read: the transcript, the text on screen (OCR) and key frames as image files. For reels, TikToks and Shorts it adds the hook, cuts, pace and captions. The source is a link (YouTube, TikTok, Instagram, anything yt-dlp supports) or a local file. Speech recognition and OCR run on your machine, with no API keys.

This folder has no code of its own, only `plugin.json`, `mcp.json` and `skills/watchreel/SKILL.md`. The server is the `watchreel` package from PyPI, pinned to 0.8.1.

## What you need

- [uv](https://docs.astral.sh/uv/) available to the Hermes backend. Hermes starts the server with `uv tool run`.
- FFmpeg with `ffprobe` on the `PATH` of the Hermes backend.
- For YouTube links, Deno, Node or Bun on the same `PATH`. yt-dlp uses it to run YouTube's player code.
- macOS or Linux. This package was tested in Hermes on both: Ubuntu 24.04 and macOS on Apple Silicon. Windows is not tested.
- Hermes 0.23.0 or newer.

## Install

1. Prepare the server. The first start downloads watchreel 0.8.1 and its Python dependencies from PyPI, about 800 MB on disk on Linux. If uv has no Python 3.12 yet, it downloads one from `releases.astral.sh`. On a slow connection this takes longer than Hermes waits for an MCP server to connect (60 seconds by default), so run it once by hand:

   ```sh
   uv tool run --python 3.12 --from watchreel==0.8.1 watchreel --version
   ```

   It prints `watchreel 0.8.1`.

2. Install and enable the plugin, then restart Hermes:

   ```sh
   hermes plugins install watchreel
   hermes plugins enable watchreel
   ```

The first analysis also downloads the speech models: `large-v3-turbo` and `small`, up to about 2.1 GB together, on a CPU or an Apple Silicon Mac, and `large-v3`, about 3 GB, when a CUDA GPU is found. The OCR models (13 MB) come the first time the text on screen is read. That happens inside the tool call, so nothing has to be prepared for it.

## What runs on your machine

Hermes starts `uv tool run --python 3.12 --from watchreel==0.8.1 watchreel mcp` over stdio. The server has four tools: `analyze_video`, `analyze_batch`, `get_frames` and `get_transcript`. `plugin.json` lets a tool call run for up to 1860 seconds, because a long video on a CPU takes a while. The server stops an analysis after 1800 seconds on its own. A larger `timeout_s` does not help, because Hermes stops waiting at 1860 seconds.

What the server does when the agent calls a tool:

- **Results.** The transcript, the text from the screen and the frames the agent opens go into the agent's context, so they reach your model provider like any other tool result.
- **Network.** uv can contact PyPI when the server starts. The server downloads the video from the URL the agent passes, through yt-dlp. It downloads the speech models from Hugging Face on first use and asks Hugging Face about them again at each analysis. Each model comes from the repository faster-whisper names for it: `large-v3-turbo`, the default on a CPU and on an Apple Silicon Mac, from `mobiuslabsgmbh/faster-whisper-large-v3-turbo`; `small`, which detects the language there when the video has up to two minutes of speech, from `Systran/faster-whisper-small`; `large-v3`, the default with a CUDA GPU, from `Systran/faster-whisper-large-v3`. `analyze_video` and `analyze_batch` take a `model` parameter. The name goes to faster-whisper as it is, so the agent can name another Hugging Face repository or a local folder. The first time the text on screen is read (`ocr=true` or `ocr_cjk=true`), it downloads the OCR models from `www.modelscope.cn`; `ocr_cjk=true` adds one more recognizer model. With `speakers=true` it downloads two voice models (35 MB) from the sherpa-onnx releases on GitHub and checks their SHA-256. watchreel makes no LLM or cloud API calls.
- **Telemetry.** watchreel has none. ONNX Runtime, which the voice detector and the OCR models run on, sends usage telemetry to Microsoft by default. watchreel turns it off when it starts, and this package also sets `ORT_DISABLE_TELEMETRY=1` in `mcp.json`.
- **Commands.** It runs `ffmpeg` and `ffprobe` on the video. For YouTube, yt-dlp runs Deno, Node or Bun, whichever it finds, on the player code it downloads from YouTube.
- **Files it reads.** A local video at the path the agent passes. A report (`report.json`) and its frames at the path the agent passes to `get_frames` or `get_transcript`. A cookies file, only when the agent passes one in `cookies`; it is used for that download and never written back.
- **Files it writes.** The video, frames and reports go to `~/.cache/watchreel/runs/<video>/`, or to the folder passed in `out_dir`. A relative `out_dir` lands in the plugin's data folder in the Hermes home, so pass an absolute path. Models go to `~/.cache`.
- **Background.** Nothing keeps running between tool calls except the MCP server itself. Each analysis is a child process that ends with the call.

uv resolves the dependencies of watchreel 0.8.1 when it builds the tool environment. The watchreel version is pinned; the versions of its dependencies are not locked by this package.

There are no Hermes hooks, no tool overrides, no desktop code and no self-updater. A new watchreel version reaches Hermes only through a new pinned commit in the plugin catalog.

## License

MIT, the same as watchreel. See [LICENSE](LICENSE).
