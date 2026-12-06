<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/watchreel-on-dark.svg">
    <img alt="watchreel" src="assets/watchreel-on-light.svg" width="368">
  </picture>
</h1>

<p align="center"><b>Let your AI agent actually watch the video.</b></p>

<!-- mcp-name: io.github.chevgan/watchreel -->

Turn a video link or a local file into structured JSON and Markdown for LLMs and agents:

- **speech** with an honest label for every segment (speech / music / noise / silence), a `suspect` flag on text the recognizer probably made up, and an explicit `(speech, not transcribed)` mark where someone speaks but no text came out;
- **language** detected from the audio, including videos that mix languages; never translated;
- **on-screen text** (Latin and Cyrillic; Chinese and Japanese with `--ocr-cjk`) merged into time spans, with animated word-by-word captions joined into lines;
- **key frames** saved as files, picked at scene changes and on flashes too short for the sampled frames;
- **metadata**: platform, title, author, duration, date, views, likes;
- **reel facts** (`--mode reel`): hook, cuts, speech pace, on-screen text share, word captions, ending, calls to action, loop.

Everything runs locally, on GPU or CPU, with no API keys and no model calls besides local speech recognition and OCR.

Agents use it through an MCP server (`watchreel mcp`) or an agent skill; both ship in this repository, which is also a Claude Code and Codex plugin marketplace and a Gemini CLI extension.

## Install

Requires Python 3.10+ and FFmpeg (`ffmpeg` and `ffprobe` on `PATH`, any version from 4 to 8).

```bash
uv tool install watchreel     # puts `watchreel` on PATH
# or: pipx install watchreel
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
watchreel <url|path> [--out DIR] [--format json|md] [--mode full|reel] [--no-ocr] [--ocr-cjk]
                    [--no-frames] [--no-subtitles] [--max-frames N] [--cookies FILE]
                    [--device auto|cuda|cpu] [--model NAME] [-q]
watchreel --version
watchreel mcp        # MCP server on stdio
```

The report is printed to stdout and written to `report.json` and `report.md` in the output directory (default `./watchreel-out/<slug>-<hash>/`, where the hash comes from the full URL or absolute path, so two files with the same name do not share a folder), together with the downloaded media and `frames/`.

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
| `analyze_video(source, mode="full"\|"reel", out_dir?, cookies?, device?, ocr?, ocr_cjk?, subtitles?, max_frames?, timeout_s?)` | the Markdown summary and the path of `report.json` |
| `get_frames(report_path, timestamps? \| start?, end?, count?, max_side?)` | frames as images (MCP image content), at exact times or spread over a range, up to 12 per call |
| `get_transcript(report_path, start?, end?)` | a stretch of the transcript, suspect text marked |

`analyze_video` runs the analysis in a child process. Each stage (download, audio, speech, frames, OCR, reel) is sent as a progress notification, with a heartbeat every 10 s while a stage runs. It stops with an explicit error after `timeout_s` (default 1800). Output goes to `~/.cache/watchreel/runs/<slug>-<hash>/` unless `out_dir` is given. GPU memory is released when the child process ends.

Relative paths (`source="clip.mp4"`, `out_dir="out"`) are resolved against the client's MCP roots when the client sends them: the source is looked up in every root, `out_dir` is taken from the first. Some hosts start the server in the plugin's folder rather than your project, so without roots a relative path that does not exist gives an error naming the server's working directory; pass an absolute path then.

## Integrations

Every integration runs the same local stdio server, `watchreel mcp`, or the skill in [`skills/watchreel/SKILL.md`](skills/watchreel/SKILL.md), which teaches an agent to run watchreel, read `report.md`, open frames when the question is about the picture, say "no speech" and never quote `suspect` text, tell the user about speech that was not transcribed, and break down a reel from the facts. Install the `watchreel` command first (see Install). A long video takes minutes, so where a client cuts tool calls short, the snippets raise its limit to 30 minutes.

### Plugins: MCP server and skill together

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

The plugin keeps Codex's 300 s limit per tool call. For long videos, use the MCP server entry below (and `npx skills add` for the skill) instead of the plugin.

**Gemini CLI**

```bash
gemini extensions install https://github.com/chevgan/watchreel
```

**Devin** (Devin CLI and Devin Local; reads the Claude Code plugin)

```bash
devin plugins install chevgan/watchreel
```

### Skill only

```bash
npx skills add chevgan/watchreel                               # Claude Code, Codex, Cursor and other agents that read Agent Skills
hermes skills install chevgan/watchreel/skills/watchreel       # Hermes Agent
openclaw skills install skills-sh:chevgan/watchreel/watchreel  # OpenClaw, once the skill is listed on skills.sh
```

### MCP server

**Claude Code**

```bash
claude mcp add watchreel -- watchreel mcp
```

**Codex** (`~/.codex/config.toml`; `codex mcp add watchreel -- watchreel mcp` adds the same entry without the timeout)

```toml
[mcp_servers.watchreel]
command = "watchreel"
args = ["mcp"]
tool_timeout_sec = 1800
```

**Cursor / Grok Build** (`~/.cursor/mcp.json`, or `.cursor/mcp.json` in a project; the Grok Build terminal UI reads it too)

```json
{
  "mcpServers": {
    "watchreel": { "type": "stdio", "command": "watchreel", "args": ["mcp"] }
  }
}
```

**VS Code + GitHub Copilot** (`~/.copilot/mcp-config.json`, or `.mcp.json` in the workspace root)

```json
{
  "mcpServers": {
    "watchreel": { "type": "stdio", "command": "watchreel", "args": ["mcp"], "tools": ["*"] }
  }
}
```

**Cline**

```bash
cline mcp add watchreel --yes -- watchreel mcp
```

In the VS Code extension, add the same `command` and `args` under `mcpServers` in **MCP Servers → Configure → Configure MCP Servers**, and raise the server's timeout there for long videos.

**Roo Code** (`.roo/mcp.json` in a project, or the global `mcp_settings.json`; `timeout` is in seconds, default 60)

```json
{
  "mcpServers": {
    "watchreel": { "command": "watchreel", "args": ["mcp"], "timeout": 1800 }
  }
}
```

**Windsurf / Devin** (Devin CLI, Devin Local and Windsurf Cascade share `~/.config/devin/mcp_config.json`)

```bash
devin mcp add -s user watchreel -- watchreel mcp
```

**Zed** (`settings.json`)

```json
{
  "context_servers": {
    "watchreel": { "command": "watchreel", "args": ["mcp"] }
  }
}
```

**Hermes Agent** (`hermes mcp add watchreel --command watchreel --args mcp`, or `~/.hermes/config.yaml`)

```yaml
mcp_servers:
  watchreel:
    command: watchreel
    args: [mcp]
    timeout: 1800
```

**OpenClaw** (`openclaw mcp add watchreel --command watchreel --arg mcp`, or the config file; the default request timeout is 60 s)

```json5
{
  mcp: {
    servers: {
      watchreel: { command: "watchreel", args: ["mcp"], requestTimeoutMs: 1800000 },
    },
  },
}
```

### Python agent frameworks

**Pydantic AI** (`pip install "pydantic-ai-slim[mcp]"`)

```python
from fastmcp.client.transports import StdioTransport
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset

watchreel = MCPToolset(StdioTransport(command="watchreel", args=["mcp"]))
agent = Agent("openai:gpt-6.1-sol", toolsets=[watchreel])
```

**CrewAI** (`pip install "crewai-tools[mcp]"`)

```python
from crewai import Agent
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

with MCPServerAdapter(StdioServerParameters(command="watchreel", args=["mcp"])) as tools:
    analyst = Agent(role="Video analyst", goal="Answer questions about videos", backstory="Watches videos with watchreel.", tools=tools)
```

**LangChain** (`pip install "langchain[mcp]"`, LangChain 1.4+)

```python
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

config = {"mcpServers": {"watchreel": {"command": "watchreel", "args": ["mcp"]}}}

async def make_agent():
    async with MCPAdapter(config) as adapter:
        return create_agent("claude-sonnet-5", await adapter.list_tools())
```

With the older `langchain-mcp-adapters` package: `MultiServerMCPClient({"watchreel": {"transport": "stdio", "command": "watchreel", "args": ["mcp"]}})`, then `await client.get_tools()`.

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
| `cta` | calls to action in speech or on screen, English and Russian: comment, code word ("comment GUIDE", «пиши YouTube в комментариях»), follow, subscribe, like, link (in bio, «переходи по ссылке», "visit example.org"), save, share, DM, channel (go to or join a channel, chat or community: «залетай в …», «всё в моём телеграме», "join my Discord", "everything I use is on my Telegram"); with time and whether it is in the ending |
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
- **Language.** With up to two minutes of speech (reels, shorts, clips), detected on every piece of about 2 s of speech: Silero VAD phrases split at pauses of 0.15 s, phrases under 1.3 s joined with the next one, longer ones cut into equal pieces of 1.3–3 s. Pieces are short because fluent speech can run for 15 s without a pause and an edit can join two languages with no pause at all, and on a piece that holds both, Whisper names only one. If at least two languages each hold 20 % or more, the report says `mixed_language: true` and each run of pieces is transcribed in its own language: a 30-second reel switching between Russian and English every sentence keeps both. Where the language changes, the halves of the two pieces around the change are checked once more, so the switch is placed to about a second. The cost is one language check per 2 s of speech: about 0.15 s each on a GPU with large-v3, 0.9 s on a CPU with small. Longer videos are checked on up to six 30-second windows of real speech spread across the video; if the windows disagree, transcription runs in faster-whisper's multilingual mode, which picks a language per 30 seconds.
- **Honest speech.** The audio is split into speech / music / noise / silence from loudness, Silero VAD and spectral flatness. A segment is `suspect` when it sits on non-speech audio, loops, has a high compression ratio, matches a known recognizer artifact ("Субтитры сделал DimaTorzok", "Amara.org"), or shows two weak signals together (high `no_speech_prob`, low log-probability, a stock sign-off). `has_speech` is true only if some non-suspect speech remains. Speech is never dropped silently: where the audio sounds like speech for 2 s or more and no segment has text, the report adds a segment with empty text over that stretch, a warning with the times, and a `(speech, not transcribed)` line in Markdown. An agent should tell the user that this part is missing rather than present the transcript as complete (the skill and the MCP server tell it so).
- **Frames.** One decoding pass scores scene changes twice: on frames sampled at 4 fps (for cuts and dissolves) and on every frame. A picture that appears and is gone again within 0.6 s (a flash, a very short shot) is a brief event; its first frame is kept first (`reason: "brief"`, up to a quarter of the budget). Then the strongest cuts are kept and the largest gaps are filled. Clips shorter than 10 s are sampled every 0.5 s. Default budget: 40 frames (`--max-frames`). A flash only one frame long is not found: ffmpeg's scene score does not see where it ends.
- **On-screen text.** [RapidOCR](https://github.com/RapidAI/RapidOCR) on ONNX Runtime with the PP-OCRv5 "eslav" recognizer, which reads Latin and Cyrillic in one pass and installs from PyPI without system packages. Word boxes on one row are joined into lines. Lines without information are dropped: hex dumps, timers, bare numbers in small type and calendar grids, rows of one- and two-character tokens, and fragments of up to 3 characters below a 0.8 score; a number standing alone in large type (at least 5 % of the frame height) is kept. Latin/Cyrillic look-alikes mixed inside one word are fixed. Short word groups that appear one after another at the same height while the same words are spoken are joined into caption lines (`parts` > 1). `--ocr-cjk` (`ocr_cjk` in Python and MCP) adds a second pass with the PP-OCRv5 Chinese recognizer (Chinese and Japanese, a 17 MB model downloaded on first use). It is off by default: it is a whole second recognition pass (OCR two to three times slower), and on videos without CJK text it can read icons and dot patterns as Chinese characters; see [the benchmark](bench/README.md#where-watchreel-loses).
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

## Benchmark

[`bench/`](bench/) is a small open benchmark run with one command (`uv run python -m bench`): invented speech on clips with no speech, non-English and language-switching speech, on-screen text in several scripts, short flashes between frames, and reel facts. It uses synthetic clips and openly licensed media, deterministic metrics and no LLM judges, and compares watchreel with bare faster-whisper and, where they run locally without API keys, mcp-video-analyzer and claude-video. Results, including where watchreel loses, are in [`bench/README.md`](bench/README.md).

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
