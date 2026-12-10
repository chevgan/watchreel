# Notes for coding agents

watchreel turns a video link or file into a report an AI agent can read: transcript, on-screen text, key frames, facts about short vertical videos. It is a Python package with a command line and an MCP server, and it runs on the user's machine. People should read [CONTRIBUTING.md](CONTRIBUTING.md); this file has the same rules in the form an agent needs, plus the traps.

## Commands

```bash
uv sync                                # Python 3.11 to 3.14, FFmpeg on PATH
uv run pytest                          # about 20 s, no network
uvx ruff@0.17.6 check src tests bench  # the same pinned ruff as CI
uv run watchreel doctor                # is FFmpeg, every library and a speech device here?
uv run watchreel clip.mp4 --format md  # a real run on a local file
```

Run the tests and ruff before you say a change is done. CI runs both on Python 3.11, 3.12, 3.13 and 3.14.

## Where things are

| Path | What |
|---|---|
| `src/watchreel/cli.py` | the command line and its exit codes |
| `src/watchreel/pipeline.py` | one analysis from source to report |
| `src/watchreel/source.py`, `subtitles.py` | download through yt-dlp, platform subtitles |
| `src/watchreel/speech.py`, `audio.py`, `segments.py` | speech recognition, speech against music and noise, `suspect` text |
| `src/watchreel/frames.py`, `ocr.py` | key frames and on-screen text |
| `src/watchreel/reel.py`, `batch.py`, `speakers.py` | reel facts, a whole account, who speaks when |
| `src/watchreel/report.py`, `schema/` | the report and its JSON schema (`schema_version`) |
| `src/watchreel/mcp_server.py` | the MCP server: four tools and the instructions clients read |
| `src/watchreel/doctor.py` | `watchreel doctor` |
| `skills/watchreel/` | the skill; `integrations/hermes/` holds a second copy of it |
| `bench/` | the benchmark against other tools |
| `tests/test_manifests.py` | keeps versions, manifests, README links and the two skill copies in step |

## Rules

- A change in behavior needs a test that fails without it. Tests make their clips with FFmpeg; do not add tests that need the network (those go in `tests/test_integration.py`, which is opt-in).
- watchreel calls no LLM and no paid API, and has no telemetry. Do not add any of them. Anything new that goes over the network must be named in [SECURITY.md](SECURITY.md).
- Never read cookies, tokens or browser data implicitly. Cookies come only from the file the user passes.
- Do not commit videos, audio, frames, reports or cookies. `.gitignore` blocks media; do not force-add. Benchmark cases use synthetic clips or downloads under CC0, CC BY or public domain, with the license in `bench/cases.json`.
- The report format is a contract: a change to its fields goes with `src/watchreel/schema/report.schema.json`, `docs/reference.md` and, when it breaks readers, a new `schema_version`.
- Text for users (README, docs, help, error messages, the skill, server instructions) is plain English and says only what was checked. No claim about speed, accuracy or a platform without a run that shows it.

## Traps

- The version is written in many files (`pyproject.toml`, `server.json`, the plugin manifests, `CITATION.cff`, the Hermes package, the issue template). `tests/test_manifests.py` fails when one is behind. Do not bump the version in a feature change: releases are made by the maintainer.
- `README.md` is shown on GitHub from `main` and on PyPI from the last release. A flag or command that is only on `main` must not be described as if everyone had it: say from which version it works.
- `docs/agent-install.md` is read by agents from `main`. Keep only commands that work with the version on PyPI.
- The two `SKILL.md` files must say the same thing below the header; edit both.
- The skill is installed from `main` (the plugins, `npx skills add`, `hermes skills install`), while the user may still run an older watchreel from PyPI. Mark anything new in it with the version it needs.
- Install commands name the Python (`--python 3.12`): ONNX Runtime has no build for Python 3.15, and `uv` can pick 3.15 by itself.
- On macOS the Objective-C runtime prints duplicate-class warnings when PyAV and OpenCV load. `src/watchreel/native.py` hides them; load those libraries through it.
- Speech models are several hundred MB. Tests must not download one: pass fakes, as the existing tests do.

## Commits and pull requests

One change per pull request. The commit message says what changed and why in one line, details below if needed. Say in the pull request what you ran and what you could not check.
