# Security policy

## Supported versions

Only the latest release gets security fixes.

## Reporting a vulnerability

Please do not open a public issue. Report it privately through GitHub: **Security → Report a vulnerability** on [the repository](https://github.com/chevgan/watchreel/security/advisories/new). Include the version (`watchreel --version`), what an attacker can do, and steps to reproduce. You should get an answer within a week.

## What watchreel touches

Knowing this helps to judge a report:

- **Network.** watchreel downloads media through yt-dlp from the URL you give it. The speech model is downloaded from Hugging Face on first use, and faster-whisper asks Hugging Face about it again at each run. From 0.7.0, when a larger model runs on an Apple GPU or the CPU, `small` is downloaded and asked about the same way: it tells the language. Each model comes from the repository faster-whisper names for it: `small` and `large-v3` from `Systran/faster-whisper-small` and `Systran/faster-whisper-large-v3`, `large-v3-turbo` (the default on an Apple GPU and the CPU from 0.7.0) from `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, another publisher. A name given with `--model`, MCP `model` or `WATCHREEL_MODEL` goes to faster-whisper as it is, so it can also be another Hugging Face repository or a local folder. The OCR models are downloaded once from `www.modelscope.cn`, RapidOCR's default source. With `--speakers`, two voice models are downloaded once from the sherpa-onnx releases on GitHub into `~/.cache/watchreel/speakers/` and checked against a SHA-256. watchreel has no telemetry of its own and makes no LLM or cloud API calls.
- **Telemetry of ONNX Runtime.** ONNX Runtime, which the voice detector and the OCR models run on, sends usage telemetry to Microsoft by default (see its `Privacy.md`). Since 0.5.2 watchreel turns it off: it sets `ORT_DISABLE_TELEMETRY=1` when the package is imported, before ONNX Runtime loads, and leaves a value you set yourself alone. Versions up to 0.5.1 did not turn it off. If you import `onnxruntime` in your own program before `watchreel`, set the variable yourself.
- **Programs it runs.** `ffmpeg` and `ffprobe` on the video. For YouTube, yt-dlp runs Deno, Node or Bun, whichever is installed, on the player code it downloads from YouTube.
- **Cookies.** A cookies file is read only when you pass `--cookies` (or `cookies` in MCP), and it is never written back. yt-dlp is used through its Python API, which does not read yt-dlp config files.
- **Files.** Output goes to `./watchreel-out/<slug>-<hash>/` or the folder you pass; the MCP server uses `watchreel-out/` in the client's first root (your project folder), or `~/.cache/watchreel/runs/` when the client sends no roots or that folder is not writable. A default `watchreel-out/` gets a `.gitignore` with `*`, so downloaded media stays out of git. When an output folder is reused, only watchreel's own `frame_*.jpg` files are deleted; with `--no-frames`, frames for OCR go to a temporary folder that is removed afterwards.
- **MCP server.** `watchreel mcp` speaks stdio only and opens no ports. Its tools read local files the client names and the reports watchreel wrote.

Media files are decoded by FFmpeg, so a malicious file is as dangerous as FFmpeg on your system makes it: keep FFmpeg up to date.
