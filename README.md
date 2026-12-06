# watchreel

<!-- mcp-name: io.github.chevgan/watchreel -->

Turn a video link or a local file into structured JSON and Markdown for LLMs and agents:

- **speech** with an honest label for every segment (speech / music / noise / silence) and a `suspect` flag on text the recognizer probably made up;
- **language** detected from the audio, including videos that mix languages; never translated;
- **on-screen text** (Latin and Cyrillic) merged into time spans, with animated word-by-word captions joined into lines;
- **key frames** saved as files, picked at scene changes;
- **metadata**: platform, title, author, duration, date, views, likes;
- **reel facts** (`--mode reel`): hook, cuts, speech pace, on-screen text share, word captions, ending, calls to action, loop.

Everything runs locally, on GPU or CPU, with no API keys and no model calls besides local speech recognition and OCR.

Agents use it through an MCP server (`watchreel mcp`) or an agent skill; both ship in this repository, which is also a Claude Code and Codex plugin marketplace.

## Install

Requires Python 3.10+ and FFmpeg (`ffmpeg` and `ffprobe` on `PATH`, any version from 4 to 8).

```bash
uv tool install git+https://github.com/chevgan/watchreel     # puts `watchreel` on PATH
# or: pip install git+https://github.com/chevgan/watchreel
# or, from a clone: uv sync && uv run watchreel ...
```

Speech recognition uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper). A CUDA GPU is used automatically when CTranslate2 can see one; otherwise it runs on CPU. Models are downloaded on first use into `~/.cache`.

**GPU for on-screen text (optional).** OCR runs on ONNX Runtime. The default `onnxruntime` package is CPU-only. To run OCR on an NVIDIA GPU, replace it with `onnxruntime-gpu` in the same environment:

```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]"    # pulls the CUDA and cuDNN libraries from PyPI (~2.5 GB)
```

watchreel then uses the CUDA provider and falls back to CPU if it is missing or fails; `ocr.device` in the report says which one ran. On a 43-second 1080×1920 TikTok (40 frames) OCR took 33 s on CPU and 6 s on an RTX 5060 Ti.

## Command line

```bash
watchreel https://www.youtube.com/watch?v=... --format md
watchreel https://www.tiktok.com/@user/video/... --mode reel --format md
watchreel clip.mp4 --out analysis/ --no-ocr
watchreel https://www.instagram.com/reel/... --cookies cookies.txt
```

```
watchreel <url|path> [--out DIR] [--format json|md] [--mode full|reel] [--no-ocr]
                    [--no-frames] [--no-subtitles] [--max-frames N] [--cookies FILE]
                    [--device auto|cuda|cpu] [--model NAME] [-q]
watchreel mcp        # MCP server on stdio
```

The report is printed to stdout and written to `report.json` and `report.md` in the output directory (default `./watchreel-out/<slug>/`), together with the downloaded media and `frames/`.

| Exit code | Meaning |
|---|---|
| 0 | ok |
| 2 | bad arguments |
| 3 | file not found, or URL not supported |
| 4 | the post needs a login: pass `--cookies FILE` |
| 5 | download failed |
| 6 | missing dependency (FFmpeg, or `--device cuda` without a GPU for speech) |
| 7 | the media could not be decoded |

## MCP server

`watchreel mcp` is a stdio MCP server built on the official Python SDK. Tools:

| Tool | Returns |
|---|---|
| `analyze_video(source, mode="full"\|"reel", out_dir?, cookies?, device?, ocr?, subtitles?, max_frames?, timeout_s?)` | the Markdown summary and the path of `report.json` |
| `get_frames(report_path, timestamps? \| start?, end?, count?, max_side?)` | frames as images (MCP image content), at exact times or spread over a range, up to 12 per call |
| `get_transcript(report_path, start?, end?)` | a stretch of the transcript, suspect text marked |

`analyze_video` runs the analysis in a child process. Each stage (download, audio, speech, frames, OCR, reel) is sent as a progress notification, with a heartbeat every 10 s while a stage runs. It stops with an explicit error after `timeout_s` (default 1800). Output goes to `~/.cache/watchreel/runs/<slug>/` unless `out_dir` is given. GPU memory is released when the child process ends.

Install the `watchreel` command first (see Install), then connect your client.

**Claude Code**

```bash
claude mcp add watchreel -- watchreel mcp
```

**Codex**

```bash
codex mcp add watchreel -- watchreel mcp
```

Codex stops tool calls after 300 s by default. For long videos, raise it in `~/.codex/config.toml`:

```toml
[mcp_servers.watchreel]
command = "watchreel"
args = ["mcp"]
tool_timeout_sec = 1800
```

**Cursor** (`~/.cursor/mcp.json`, or `.cursor/mcp.json` in a project)

```json
{
  "mcpServers": {
    "watchreel": { "type": "stdio", "command": "watchreel", "args": ["mcp"] }
  }
}
```

## Plugin and skill

The skill in [`skills/watchreel/SKILL.md`](skills/watchreel/SKILL.md) teaches an agent to run watchreel, read `report.md`, open frames when the question is about the picture, say "no speech" and never quote `suspect` text, and break down a reel from the facts. The plugin bundles the skill and the MCP server. The plugin's MCP server runs the `watchreel` command, so install it first.

**Claude Code**

```
/plugin marketplace add chevgan/watchreel
/plugin install watchreel@watchreel
```

**Codex**

```bash
codex plugin marketplace add chevgan/watchreel
codex plugin add watchreel@watchreel
```

**Skill only** (Claude Code, Codex, Cursor and other agents that read Agent Skills)

```bash
npx skills add chevgan/watchreel
```

## Reel mode

`--mode reel` (or `mode="reel"` in MCP) adds a `reel` section to the JSON and the Markdown. It contains measurements and pattern matches only; why a reel works is left to the agent (the skill has a step-by-step breakdown).

| Field | What it is |
|---|---|
| `hook` | trusted speech and on-screen text in the first 3 s, and the opening key frame |
| `cuts`, `cuts_per_10s` | times of edits: ffmpeg scene score ≥ 0.15 on frames compared at 4 fps, scores within 0.5 s merged; hard cuts and short dissolves count, slow dissolves can be missed |
| `speech_words`, `words_per_minute` | words in trusted speech over the time from the first to the last speech segment |
| `on_screen_text_share` | share of key frames that show text |
| `word_captions`, `caption_fragments` | animated word-by-word captions: 5 or more short fragments joined into caption lines |
| `ending` | trusted speech and on-screen text in the last 5 s |
| `cta` | calls to action in speech or on screen, English and Russian: comment, code word ("comment GUIDE", «пиши YouTube в комментариях»), follow, subscribe, like, link in bio, save, share, DM; with time and whether it is in the ending |
| `loop_similarity`, `loops` | how alike the first and last frame are (32×32 grayscale: the lower of pixel closeness and correlation, so two different dark frames do not match); `loops` is true at 0.9 and above |

## Python

```python
import watchreel

report = watchreel.analyze("https://www.youtube.com/shorts/...", device="auto", ocr=True, mode="reel")
print(report.has_speech, report.transcript.language, report.transcript.source)
trusted = [s.text for s in report.transcript.segments if not s.suspect]
print(report.reel.cuts_per_10s, report.reel.words_per_minute)
print(report.to_markdown())          # compact summary for an LLM context
data = report.to_dict()              # JSON-ready, with "schema_version"
```

The JSON schema (version 0.2) is in [`src/watchreel/schema/report.schema.json`](src/watchreel/schema/report.schema.json).

## How it decides

- **Transcript source.** Platform subtitles are used only when they are in the video's *original* language: a manual track first, then the automatic (speech-recognized) track. Auto-translations are never used. On dubbed videos with several `-orig` tracks the original is taken from the original audio track. Otherwise the audio is transcribed locally. `transcript.source` says which one was used.
- **Language.** Detected on up to six 30-second windows of real speech spread across the video. If the windows disagree, transcription runs in multilingual mode so each part keeps its own language (`mixed_language: true`).
- **Honest speech.** The audio is split into speech / music / noise / silence from loudness, Silero VAD and spectral flatness. A segment is `suspect` when it sits on non-speech audio, loops, has a high compression ratio, matches a known recognizer artifact ("Субтитры сделал DimaTorzok", "Amara.org"), or shows two weak signals together (high `no_speech_prob`, low log-probability, a stock sign-off). `has_speech` is true only if some non-suspect speech remains.
- **Frames.** Scene changes are scored at 4 fps; the strongest cuts are kept, then the largest gaps are filled. Clips shorter than 10 s are sampled every 0.5 s. Default budget: 40 frames (`--max-frames`).
- **On-screen text.** [RapidOCR](https://github.com/RapidAI/RapidOCR) on ONNX Runtime with the PP-OCRv5 "eslav" recognizer, which reads Latin and Cyrillic in one pass and installs from PyPI without system packages. Word boxes on one row are joined into lines. Lines without information are dropped: hex dumps, bare numbers and calendar grids, rows of one- and two-character tokens, and fragments of up to 3 characters below a 0.8 score. Latin/Cyrillic look-alikes mixed inside one word are fixed. Short word groups that appear one after another at the same height while the same words are spoken are joined into caption lines (`parts` > 1).
- **Cookies.** yt-dlp is used through its Python API, which does not read yt-dlp config files. Cookies are only used when you pass `--cookies`, and the file is never written back.

## Example output (`--format md`, shortened)

A Fireship video:

```
# Python in 100 Seconds
youtube · Fireship · 2:23 · 2021-10-25 · 3.1M views · 116.5K likes
https://www.youtube.com/watch?v=x7X9w_GIm1s

**Speech:** yes · source: auto subtitles (track en-orig) · language: en
**Audio:** speech 100%

## Transcript
[0:00–0:29] python a highlevel interpreted programming language famous for its zen-like code …

## On-screen text (rapidocr/PP-OCRv5 eslav (Latin+Cyrillic), on cuda)
[0:08] TIOBE INDEX 2020 | RATING | 1. PYTHON | 11.27% | 11.16% | 3.JAVA | 10.46% | …
[0:26] def spam(): | def foo(): | eggs = 10 | bar = 10 | return | return
[0:41–0:45] The Zen of Python, by Tim Peters | Beautiful is better than ugly. | Explicit is better than implicit. | …

## Key frames (40, in out/frames)
0:00 frame_001_00000.100s.jpg · 0:04 frame_002_00003.925s.jpg · …
```

A BBC News TikTok with `--mode reel`:

```
## Reel
- **Duration:** 0:43 · loops: no (first/last frame similarity 0.0)
- **Hook (0:00–0:03):** speech: [0:00–0:02] Should we be digging out the woolly winter thermals? … · on-screen text: Should we be digging | Is the UK going to | get COLDER? | BBC WEATHER | … · first frame: out/frames/frame_001_00000.100s.jpg
- **Cuts:** 18 (4.19 per 10 s) at 2.5s, 4.5s, 7.2s, 9.5s, 11.0s, …
- **Speech pace:** 197.1 words/min (143 words)
- **On-screen text:** on 100% of key frames · word-by-word captions: yes (32 word fragments joined)
- **Ending (0:38–0:43):** speech: [0:40–0:44] and the latest thoughts are that any chillier interval could be fairly short-lived. · on-screen text: … | the latest thoughts are that any chillier interval
- **Calls to action:** none found
```

On a clip with only music, the report says `**Speech:** NO SPEECH DETECTED`, and any text the recognizer produced is listed as `⚠ suspect (non_speech_audio)`.

## Tests

```bash
uv run pytest
```

Synthetic fixtures (silence, tones, noise, Cyrillic `drawtext`, cuts) are generated with FFmpeg inside the tests. The MCP tests drive the server with the SDK client, in process and as a `watchreel mcp` subprocess. Real-world runs are opt-in:

```bash
WATCHREEL_IT_SOURCES="https://youtu.be/...,/path/clip.mp4" uv run pytest tests/test_integration.py
```

## License

MIT
