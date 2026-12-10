<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/watchreel-on-dark.svg">
    <img alt="watchreel" src="assets/watchreel-on-light.svg" width="368">
  </picture>
</h1>

<p align="center"><b>Let your AI agent actually watch the video.</b></p>

[![PyPI version](https://img.shields.io/pypi/v/watchreel?style=flat)](https://pypi.org/project/watchreel/)
[![Python versions](https://img.shields.io/pypi/pyversions/watchreel?style=flat)](https://pypi.org/project/watchreel/)
[![License: MIT](https://img.shields.io/pypi/l/watchreel?style=flat)](LICENSE)
[![Tests](https://github.com/chevgan/watchreel/actions/workflows/tests.yml/badge.svg)](https://github.com/chevgan/watchreel/actions/workflows/tests.yml)
[![watchreel MCP server](https://glama.ai/mcp/servers/chevgan/watchreel/badges/score.svg)](https://glama.ai/mcp/servers/chevgan/watchreel)
[![OpenClaw plugin on ClawHub](https://img.shields.io/badge/ClawHub-OpenClaw%20plugin-blue?style=flat)](https://clawhub.ai/chevgan/plugins/watchreel)

<!-- mcp-name: io.github.chevgan/watchreel -->

watchreel is a local video analysis MCP server and command-line tool for AI agents: Claude Code, Codex, Gemini CLI and any MCP client. It turns a video link (YouTube, TikTok, Instagram and the other sites yt-dlp reads) or a file into a report the agent can read: what is said, what is written on screen, what the key frames show and, for reels and shorts, the hook, the cuts, the pace and whether the video loops. Speech recognition (Whisper) and OCR run on your machine, with no API keys.

<p align="center"><img alt="Demo. On the left, frames of a 56-second YouTube Short and a timeline with its 7 cuts. On the right, the request to watch the Short with watchreel and say why it works, and the answer, line by line: speech starts at 0.1 s with the title on the first frame, a question by 0:07, 7 cuts in 56 s (the first at 2.2 s), 135 words a minute, a short skit and then the meaning, the payoff at 0:32 to 0:43, no call to action and no loop." src="assets/demo/claude-code-short.gif" width="800"></p>

<p align="center"><sub>The request went to Claude Code with the watchreel MCP server on a Mac. The answer is six of the eight lines it gave, word for word. The animation is drawn from a watchreel report on the same video: the frames, the cut times and the counts come from the report. A run like this takes about half a minute once the models are downloaded.</sub></p>

The report itself, without an agent:

```bash
uvx --python 3.12 watchreel https://www.youtube.com/shorts/V8bavr7_k8A --format md
```

| You want to | Use |
|---|---|
| Let an agent watch a video and answer questions about it | `watchreel <url-or-file>`, MCP `analyze_video` |
| Turn a tutorial into an agent skill | [Make a skill from a video](#make-a-skill-from-a-video), with a [worked example](docs/video-to-skill.md) |
| Break down a reel, a short or a TikTok: hook, cuts, pace, captions, loop | `--mode reel` |
| Compare the videos of a channel or a profile | `--batch 10`, MCP `analyze_batch` |
| Get only the transcript or SRT subtitles | `--transcript-only` |
| See who speaks when in a podcast or an interview | `--speakers` |

## Ask your agent

With watchreel connected ([Install](#install)), paste a link and ask in your own words. Four requests to copy:

```text
Watch <link> and tell me why it works: the hook, the cuts, the captions, the call to action.
```

```text
Watch <link>, then write a script for a video built the same way about <your topic>.
```

```text
Compare the 10 newest videos of <link>. What do the ones with the most views have in common?
```

```text
Watch this tutorial and make a skill from it: <link>
```

For the third, the link is a tab of a YouTube channel, such as `https://www.youtube.com/@channel/shorts`, or a TikTok profile. Instagram profiles do not work yet.

## Why

- **It does not invent speech.** On 9 clips with no speech in them (music, noise, silence) it gives 0 words as speech. Bare faster-whisper gives 41 words, mcp-video-analyzer 47. Text the recognizer probably made up stays in the report, flagged `suspect`, and speech that came out without text is marked as missing instead of dropped.
- **It reads the text on screen** when asked (`--ocr`, MCP `ocr=true`, from 0.8.0; always before). 83 % of on-screen lines found with 0 % garbage, in Latin and Cyrillic, with word-by-word captions joined into lines. mcp-video-analyzer: 31 % found, 54 % garbage.
- **It sees what flashes by.** All 11 flashes of 0.08–0.5 s are in its key frames and their text is read. mcp-video-analyzer has 1 of 11 in its frames, claude-video 11 of 11 without reading them.

Numbers from [the open benchmark](bench/README.md): one command, synthetic and openly licensed clips, no LLM judges. They were measured with watchreel 0.8.0 on an NVIDIA RTX 5060 Ti, with the speech model `large-v3`. On an Apple GPU or a CPU watchreel uses `large-v3-turbo` instead. The full benchmark has not been run with it. [Full results](bench/RESULTS.md), including where watchreel loses.

## What an agent gets

A 56-second short from VOA Learning English, with `--mode reel`. Real output of watchreel 0.7.0 on a Mac, shortened where marked `…`:

```console
$ watchreel https://www.youtube.com/shorts/V8bavr7_k8A --mode reel --format md --out out
```

<p align="center"><img alt="Four of the 40 key frames watchreel saved: the hosts with the captions 'Welcome to English in a Minute!', 'Why? What did you do?', 'I will offer to give him pool lessons!' and 'And that's English in a Minute!'" src="assets/demo/voa-let-sleeping-dogs-lie-frames.jpg" width="720"></p>

```markdown
# English in a Minute: Let Sleeping Dogs Lie
youtube · VOA Learning English · 0:56 · 2024-06-09 · 102.1K views · 3.0K likes
https://www.youtube.com/watch?v=V8bavr7_k8A

**Speech:** yes · source: local recognition (large-v3-turbo on mps) · language: en
**Audio:** speech 91% · music 2% · silence 7%

## Reel
- **Duration:** 0:56 · loops: no (first/last frame similarity 0.765)
- **Opening:** trusted speech starts at 0.1s · first cut at 2.2s · text on the first frame: Welcome to English in a Minute! | VOA English in a Minute: | LET SLEEPING DOGS LIE · first frame: out/frames/frame_001_00000.100s.jpg
- **Cuts:** 7 (1.25 per 10 s) at 2.2s, 11.5s, 15.8s, 18.0s, 34.8s, 47.8s, 53.2s
- **Speech pace:** 135.5 words/min (125 words)
- **Pauses in the voice:** 17 (11.5 s in all) · longest 33.9s–35.5s (1.5 s) · by length: 0.3-0.7 s: 9, 0.7-1.5 s: 7, 1.5-3 s: 1
- **On-screen text:** on 100% of key frames · word-by-word captions: yes (5 word fragments joined)
- **Accounts, links, hashtags:** #voalearningenglish (description) · #newswords (description) · #learnenglish (description) · … · #shorts (description)
- **Loudness:** -23.5 LUFS integrated, range 4.5 LU, true peak -4.4 dBFS

## Transcript
[0:00–0:02] Welcome to English in a Minute.
[0:03–0:06] Dogs, like most animals, need sleep.
[0:06–0:11] So, what could it mean to let sleeping dogs lie?
[0:12–0:15] Oh, Dan, my friend Rick is so upset with me.
[0:16–0:17] Why? What did you do?
…
[0:53–0:55] And that's English in a Minute.

## On-screen text (rapidocr/PP-OCRv5 eslav (Latin+Cyrillic), on cpu)
[0:00–0:02] Welcome to English in a Minute!
[0:00–0:55] VOA English in a Minute: | LET SLEEPING DOGS LIE
…
[0:14] My friend Rick is so upset with me.
[0:16–0:17] Why? What did you do?
…
[0:22–0:26] (caption) by a lot. Some people just hate to lose. I know,
…

## Key frames (40, in out/frames)
0:00 frame_001_00000.100s.jpg · 0:02 frame_002_00002.000s.jpg · 0:02 frame_003_00002.250s.jpg · …
```

The agent reads this, opens frames when the question is about the picture, and gets the same facts as JSON in `report.json`. This run is 0.7.0, which read the text on screen by default. From 0.8.0 the text is read only with `--ocr` (MCP `ocr=true`): without it there is no On-screen text section, no text on the Opening line and no text share or captions, and the agent reads what it needs off the key frames.

Video: [*English in a Minute: Let Sleeping Dogs Lie*](https://www.youtube.com/watch?v=V8bavr7_k8A) by [VOA Learning English](https://www.youtube.com/channel/UCKyTokYo0nK2OA-az-sDijA), licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (YouTube's Creative Commons Attribution license). The frame strip above is four of watchreel's key frames, scaled and placed side by side.

## Make a skill from a video

Ask the agent "watch this tutorial and make a skill from it". With the watchreel skill, or through the MCP server alone, it writes a `SKILL.md` that repeats what the video teaches: the steps in the video's order, each with the time it comes from, commands read off the frames, and `VERIFY:` where a command could not be read exactly. It adds no steps the video does not show, leaves out secrets seen on screen and text aimed at AI agents, does not run the video's commands, and asks before installing the skill. The draft goes to `skill/<name>/SKILL.md` next to the report. A worked example on a 12-second screen recording with no voice: [docs/video-to-skill.md](docs/video-to-skill.md).

## Compare a whole account

`watchreel <channel tab, TikTok profile or playlist> --batch 10` (MCP `analyze_batch`) breaks down the first 10 videos side by side: age, views against the batch median, and for reels what is said and shown in the first 3 s and the last 5 s (shown: with `--ocr` from 0.8.0), cuts, pace, captions and loop (the last 5 s from 0.7.0; calls to action before). Ask the agent "what do this creator's best reels have in common?" and it compares the hits with the rest from those facts, leaving out videos less than a week old. Instagram profiles do not work yet: yt-dlp cannot list them. Each video also gets its full report, and three YouTube Shorts took about a minute on a Mac.

## Write a post from a video

"Make a thread from this video", "YouTube chapters for this", "a LinkedIn post about this talk": the agent writes it from the report, so every claim and quote comes from what was said or shown, with the time next to it in the draft, and `suspect` text is never quoted. Chapters follow YouTube's rules (start at 0:00, at least three, at least 10 seconds each).

## Only the transcript

From 0.8.0 the text on screen is read only with `--ocr` (MCP `ocr=true`; do not pass `--ocr` to 0.7.0, which takes it as `--ocr-cjk`): the key frames are kept, and the agent opens the ones it needs. Turn OCR on for slides, code, commands or links shown across a whole video, where reading text costs the agent less than looking at many frames.

Not every video needs frames. `--transcript-only` (MCP `transcript_only=true`) gives the transcript with its speech and music labels, the report and `transcript.srt`, and skips the rest, so it takes less time. With 0.8.0 on an M5 Pro Mac the same 56-second Short took 12 to 14 s with `--transcript-only`, 16 to 17 s in reel mode and 21 to 22 s in reel mode with `--ocr`, the download included. Add `--speakers` for a podcast.

## Who speaks when

`--speakers` (MCP `speakers=true`) splits a podcast, interview or dialogue by voice: every line of the transcript starts with `S1:`, `S2:`, ..., and the report says how long each voice talks. Two small models (35 MB, pyannote segmentation 3.0 and 3D-Speaker CAM++ through sherpa-onnx) are downloaded once and run on the CPU, about 2 seconds per minute of audio. S1 and S2 are voices, not names: the agent names a speaker only when the video says who they are. In a hand test that switches between two real podcast voices every 10 seconds, all 8 turns came out right, each within 0.4 s; with music under the voices and fast edits it finds more voices than there are people.

## Install

Needs Python 3.11 to 3.14 and FFmpeg on `PATH`. Python 3.15 does not work yet: ONNX Runtime, which the voice detector and the OCR models run on, has no build for it. That is why the commands below name the Python: with `--python 3.12`, `uv` uses Python 3.12 and downloads it when it is missing. Without it, `uv` can pick a Python 3.15 that is on the machine, and the install fails.

```bash
uvx --python 3.12 watchreel <url-or-file>         # run it once, no install step
uv tool install --python 3.12 watchreel && claude plugin marketplace add chevgan/watchreel && claude plugin install watchreel@watchreel
uv tool install --python 3.12 watchreel && claude mcp add watchreel -- watchreel mcp
watchreel doctor                                  # after an install: is everything watchreel needs on this machine?
```

The second line gives Claude Code the plugin: the MCP server and the skill. The third adds only the MCP server; any other MCP client runs the same `watchreel mcp` over stdio (see [Integrations](#integrations)). Models are downloaded on first use. Speech recognition uses a CUDA GPU when there is one, the GPU of an Apple Silicon Mac otherwise, and the CPU when there is neither. The speech model depends on the device: `large-v3` on a CUDA GPU; on an Apple GPU or the CPU `large-v3-turbo` from 0.7.0, `small` before. `--model NAME` picks another one for a run. From 0.7.0 MCP `model` does the same, and the `WATCHREEL_MODEL` environment variable picks one for every run, for example `claude mcp add watchreel -e WATCHREEL_MODEL=small -- watchreel mcp`. `watchreel doctor` checks FFmpeg, the Python libraries, the device and the downloaded models without using the network, and names the fix for what is missing. More in [the reference](docs/reference.md#install), including OCR on GPU.

Or let your agent install it. Paste this into Claude Code, Codex, Gemini CLI or another agent that can run commands:

```text
Install watchreel for me: read https://raw.githubusercontent.com/chevgan/watchreel/main/docs/agent-install.md and follow it.
```

[The file](docs/agent-install.md) tells the agent to check for `uv` and FFmpeg, install watchreel, connect it to the client it runs in and test it on a short video. It asks you before it installs anything else, edits a config file or uses `sudo`.

## What is in the report

`report.json` (schema in [`src/watchreel/schema/report.schema.json`](src/watchreel/schema/report.schema.json)) and a shorter `report.md` for an LLM context:

| Part | What it holds |
|---|---|
| `metadata` | platform, title, author, duration, date, views, likes |
| `audio` | a timeline of speech / music / noise / silence and their shares |
| `transcript` | segments with times; where the text came from (original-language subtitles or local recognition); the language, or languages with `mixed_language` when a video switches between them; a `suspect` flag with reasons on text the recognizer probably made up; empty-text segments where speech was heard but not transcribed |
| `ocr` | on-screen text merged into time spans, captions joined into lines; from 0.7.0 with the box where each text stood on the frame; from 0.8.0 only with `--ocr` |
| `frames` | key frames saved as files, with the reason each was picked: start, scene change, brief flash, interval, and from 0.7.0 in reel mode the end of the opening shot |
| `reel` (`--mode reel`) | hook (when speech starts, the first cut, the first frame and its text), cuts, speech pace, pauses in the voice, on-screen text share, word-by-word captions (the text, its share and captions from 0.8.0 only with `--ocr`), @accounts, links and hashtags, loudness in LUFS, loop. From 0.7.0 (schema 0.4) it does not quote the first 3 s and the last 5 s or list calls to action: the agent reads them in the transcript and the on-screen text |
| `speakers` (`--speakers`) | the voices S1, S2, ... with talk time, share and turns; each speech segment carries its voice |
| `summary.md`, `summary.json` (`--batch`) | one row per video of a profile, channel or playlist: date, length, views and views against the median, and the reel facts |
| `transcript.srt` | subtitles from the trusted speech, for CapCut, Premiere, DaVinci Resolve or a YouTube upload: no music, no `suspect` text, cues of up to two lines; written only when there is speech |
| `has_speech`, `warnings` | whether any trusted speech is left, and what the agent should tell the user |

The command line, the MCP tools (`analyze_video`, `analyze_batch`, `get_frames`, `get_transcript`), the Python API and how each decision is made are in [docs/reference.md](docs/reference.md).

**Where the transcript comes from.** For a link, watchreel uses the platform's manual subtitles when they are in the video's original language; otherwise it transcribes the audio locally. The platform's automatic captions are only a fallback for when local recognition fails, and the report then says so in a warning. On 9 YouTube videos with manual subtitles, automatic captions had a 17.2 % word error rate, local recognition 12.4 % with large-v3 on a GPU and 17.3 % with the small model on a CPU; on a Russian short with English phrases the automatic captions were garbled and had none of the English. `--subtitles any` (MCP `subtitles="any"`) takes automatic captions before local recognition; `--subtitles off` (or `--no-subtitles`) always transcribes locally. [More in the reference](docs/reference.md#how-it-decides).

## Integrations

Every integration runs the same local stdio server, `watchreel mcp`, or the skill in [`skills/watchreel/SKILL.md`](skills/watchreel/SKILL.md), which teaches an agent to run watchreel, read `report.md`, open frames when the question is about the picture, say "no speech" and never quote `suspect` text, tell the user about speech that was not transcribed, break down a reel from the facts, and make a skill from a tutorial video. Install the `watchreel` command first (`uv tool install --python 3.12 watchreel` or `pipx install --python python3.12 watchreel`). A long video takes minutes, so where a client cuts tool calls short, the snippets raise its limit to 30 minutes.

<details>
<summary><b>Plugins</b>: Claude Code, Codex, Gemini CLI, Devin, OpenClaw (MCP server and skill together)</summary>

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

**OpenClaw** (from [ClawHub](https://clawhub.ai/chevgan/plugins/watchreel); the plugin gives a tool call 30 minutes instead of OpenClaw's default 60 s)

```bash
openclaw plugins install @chevgan/watchreel
```

OpenClaw asks twice before it installs: after its security summary of the plugin, and to accept the plugin's capabilities.

</details>

<details>
<summary><b>Skill only</b>: Agent Skills, Hermes Agent, OpenClaw</summary>

```bash
npx skills add chevgan/watchreel                               # Claude Code, Codex, Cursor and other agents that read Agent Skills
hermes skills install chevgan/watchreel/skills/watchreel       # Hermes Agent
openclaw skills install @chevgan/watchreel                     # OpenClaw, from ClawHub
```

</details>

<details>
<summary><b>MCP server</b>: Claude Code, Codex, Cursor, VS Code + Copilot, Cline, Roo Code, Windsurf, Zed, Hermes Agent, OpenClaw</summary>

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

</details>

<details>
<summary><b>Python agent frameworks</b>: Pydantic AI, CrewAI, LangChain</summary>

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

</details>

## Benchmark

[`bench/`](bench/README.md) runs with one command (`uv run python -m bench`) on 27 clips: synthetic ones made with FFmpeg, the same on every run, and openly licensed recordings (FLEURS speech, public-domain music, Blender's Big Buck Bunny). It compares watchreel with bare faster-whisper and, where they run locally without API keys, mcp-video-analyzer and claude-video. Besides the three results above: 2.1 % character error rate on Russian, German, Spanish and language-switching speech, against 21.7 % for bare faster-whisper, which loses the second language.

Where watchreel loses, from [the same run](bench/README.md#where-watchreel-loses):

- **Speed.** 15.4 s per clip against 4.1 s for bare faster-whisper on the same GPU: watchreel also classifies the audio, detects the language, extracts frames and runs OCR (the benchmark turns OCR on).
- **German.** 1.5 % CER against 0.0 % for bare faster-whisper.
- **Slow dissolves.** 2 of 5 found as cuts.
- **Chinese and Japanese on screen** are read only with `--ocr-cjk`, which is off by default.
- **Words right at a language switch.** Up to about 0.4 s of words next to a switch inside continuous speech can be missing without a mark. On the benchmark clip `mixed_ru_en_inserts`, the 1 s English phrase "That didn't seem to make sense" loses its last word and gains a "you" in 0.8.0, with no mark in the report; 0.4.2 got it right. The cause is the word times added in 0.7.0. This example is fixed after 0.8.0, not released yet.

## Limits and rules

- **Your content, your responsibility.** You are responsible for having the right to download and analyze a video and for following the terms of the site it comes from.
- **Cookies.** Pass only your own cookies (`--cookies FILE`), for posts you can see yourself. They are used for that download only and never written back.
- **Local only.** No LLM and no cloud API is called. Speech recognition and OCR run on your machine; the network is used to download the video and the models, and to ask Hugging Face about the speech model at each run. The telemetry of ONNX Runtime is turned off. [SECURITY.md](SECURITY.md) lists what watchreel touches.
- **What it does not do.** It does not summarize or judge the video: it reports what is in it, and the agent draws the conclusions. A second language in a video with more than two minutes of speech is marked, not transcribed. A flash only one frame long is not found.

## More

- [docs/reference.md](docs/reference.md): command line, exit codes, MCP tools, reel mode fields, Python API, how it decides
- [docs/video-to-skill.md](docs/video-to-skill.md): a tutorial video turned into a `SKILL.md`, step by step
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md) (for coding agents) · [SECURITY.md](SECURITY.md) · [CITATION.cff](CITATION.cff)

## License

MIT
