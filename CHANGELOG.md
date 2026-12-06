# Changelog

All notable changes to watchreel. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0 a minor version can change the report format; the JSON schema carries its own `schema_version`.

All versions up to 0.4.3 were made on 2026-12-06.

## 0.4.3

### Changed
- Python 3.11 or newer is required; Python 3.10 is no longer supported. CI runs on 3.11, 3.12 and 3.13.
- On a link, the platform's automatic captions are no longer used by default. The transcript comes from manual subtitles in the video's original language, otherwise from local recognition; automatic captions are only a fallback for when local recognition fails. On a Russian YouTube short with English phrases, 0.4.2 took YouTube's automatic `ru-orig` track: garbled text, none of the English, `mixed_language: false`, no warning. On 9 YouTube videos with manual subtitles, automatic captions had 17.2 % word error rate, local large-v3 on a GPU 12.4 %, local small on a CPU 17.3 % at 9–12 times real time; the numbers are in `docs/reference.md`.
- `--subtitles manual|any|off` (MCP `subtitles`, Python `analyze(subtitles=...)`) replaces the on/off switch: `manual` is the default, `any` also takes automatic captions before local recognition, `off` always transcribes locally. `--no-subtitles` still works and means `off`.

### Added
- A warning whenever the transcript is automatic captions: quality not checked, one language assumed so a second one is not detected, and how to get local recognition. The skill and the MCP server tell the agent to say so to the user when the text looks garbled.

### Fixed
- `loops: unknown` on downloaded videos whose site duration is rounded up past the end of the file (56 s for a 55.7 s file): the loop check now takes the last frame from the file's own duration.

## 0.4.2

### Fixed
- A short phrase in the other language next to a language switch was dropped without a mark. On a Russian lesson that quotes English phrases, the 1.1 s "No worries." shared a 2 s piece with Russian speech, the piece got no language, joined the Russian run, and Whisper left it out. In a clip with mixed languages, speech that a run leaves without text is now transcribed on its own: from 0.5 s when Whisper finds the other language there, from 0.8 s in any case.
- Speech the recognizer skipped is now marked from 0.8 s, not 2 s. The check uses the voice detector's phrases, which have exact edges; the 0.8 s threshold was measured on 161 saved reports (none of the 143 correct transcripts has such a stretch).

### Added
- Benchmark case `mixed_ru_en_inserts`: Russian speech with English inserts of 1.0–2.0 s and 0.1 s pauses (FLEURS). 0.4.1 drops one insert there without a mark.
- Benchmark: `--text-runs N` reads the on-screen text clips N times per tool; the tables show the range.
- `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, this changelog, and issue templates for bugs and feature requests.

### Changed
- Benchmark clips are reproducible: the random FFmpeg sources (`gradients`, `life`, `cellauto`, `anoisesrc`) have fixed seeds, and a test checks that two renders give the same frames. Before, every render made new clips, and mcp-video-analyzer's OCR garbage moved between 19 % and 45 % with nothing else changed.
- The README is a short overview with a demo on a CC BY video; the full reference (command line, MCP tools, reel fields, Python API, how it decides) moved to `docs/reference.md`. In the PyPI description, links to files in the repository point at the release tag.

## 0.4.1

### Fixed
- English speech was lost without a mark on a real reel mixing Russian and English with short pauses: the language was told on whole phrases of up to 15 s, which held both languages. It is now told on pieces of about 2 s, and the switch between languages is placed to about a second.
- Speech is never dropped silently: a stretch of 2 s or more that sounds like speech and has no text gets an empty segment, a warning with the times, and `(speech, not transcribed)` in Markdown and in the MCP `get_transcript` tool.

### Added
- Benchmark case `mixed_ru_en_nogap`: Russian and English sentences joined with no pause.
- `ruff check` in CI.

## 0.4.0

### Added
- Language per phrase on clips with up to two minutes of speech; each run of phrases is transcribed in its own language.
- Key frames for flashes shorter than a quarter second.
- `--ocr-cjk`: a second OCR pass for Chinese and Japanese.
- Reel calls to action: "channel" (join my Discord, залетай в …), "visit example.org" links, «переходи по ссылке».
- Logo and icon.

### Changed
- OCR keeps large standalone numbers and joins captions seen on three frames.
- Calls to action are matched on the whole speech, not per segment.

## 0.3.0

### Added
- An open benchmark in `bench/`, run with one command: invented speech, languages, on-screen text, fast events and reel facts, against bare faster-whisper and local competitors.
- MCP Registry `server.json`, a Gemini CLI extension, an Agent Plugins manifest, PyPI metadata and a publish workflow (PyPI Trusted Publishing).
- CI: pytest on Python 3.10, 3.12 and 3.13.
- `--version`; MCP relative paths resolved against the client's roots.

### Changed
- Output folders are keyed by the source's name plus a hash of the full URL or path, so two files with the same name no longer share a folder.

## 0.2.0

### Added
- `--mode reel`: hook, cuts, speech pace, on-screen text share, word captions, ending, calls to action, loop.
- MCP server on stdio (`watchreel mcp`): `analyze_video`, `get_frames`, `get_transcript`.
- The agent skill and a Claude Code / Codex plugin marketplace in this repository.

### Changed
- On-screen text cleanup: hex dumps and bare numbers dropped, word-by-word captions joined into lines.
- Dissolves count as edits; OCR runs again on CPU when it fails on the GPU.

## 0.1.0

### Added
- `analyze()`, a command line and a JSON schema: video link or file to transcript, language, on-screen text, key frames and metadata.
- Honest speech: every segment labeled speech / music / noise / silence, text the recognizer probably made up flagged `suspect`.
- Platform subtitles only in the video's original language; otherwise local transcription with faster-whisper.
- Downloads through the yt-dlp Python API; cookies only when passed explicitly.

