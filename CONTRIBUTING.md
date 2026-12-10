# Contributing to watchreel

Thanks for helping. Bug reports with a `report.json` and a command that shows the problem are the most useful thing you can send. Pull requests are welcome too; for a large change, open an issue first so we can agree on the approach. If you work with a coding agent, [AGENTS.md](AGENTS.md) has these rules in the form it reads.

## Set up

You need Python 3.11 to 3.14, [uv](https://docs.astral.sh/uv/) and FFmpeg (`ffmpeg` and `ffprobe` on `PATH`).

```bash
git clone https://github.com/chevgan/watchreel
cd watchreel
uv sync                       # the package in editable mode, plus pytest and jsonschema
uv run watchreel --version
uv run watchreel clip.mp4 --format md
```

Speech recognition picks a CUDA GPU (model `large-v3`), then the GPU of an Apple Silicon Mac, then the CPU (both `large-v3-turbo`, with `small` telling the language); `--model` or `WATCHREEL_MODEL` picks another model, and `--device cpu` skips the GPU. Details in [the reference](docs/reference.md#install).

## Tests and lint

```bash
uv run pytest                          # about 20 s; FFmpeg makes the test clips
uvx ruff@0.17.6 check src tests bench  # the same pinned ruff as CI
```

Both run in CI on every push and pull request (Python 3.11, 3.12, 3.13 and 3.14). Tests that need network or real media are opt-in:

```bash
WATCHREEL_IT_SOURCES="https://youtu.be/...,/path/clip.mp4" uv run pytest tests/test_integration.py
```

A change in behavior needs a test that fails without it. If you change speech, language or OCR handling, also run the benchmark categories it touches.

## Benchmark

```bash
uv run python -m bench --only language       # one category, or comma-separated case ids
uv run python -m bench                       # everything; rewrites bench/RESULTS.md and the summary in bench/README.md
```

It needs `espeak-ng`, `fc-match` with the DejaVu and Noto Sans CJK fonts, and FFmpeg with `drawtext` and `xfade`. Clips are made from synthetic sources with fixed seeds and from openly licensed downloads, so two runs score the same files. How to add the competitors, and what every number means: [bench/README.md](bench/README.md).

New benchmark cases must use media you may share: synthetic clips made by `bench/prepare.py`, or a download under CC0, CC BY or public domain, with the license written in `bench/cases.json`.

## What not to commit

- Videos, audio, frames or reports of videos you do not have the rights to share. `.gitignore` keeps media and `watchreel-out/` out of git; please do not force-add them.
- Cookies or any other credentials.
- Calls to LLMs or paid APIs inside the package: watchreel runs locally.

## Style

Match the code around your change: small functions, comments that say why, plain English in user-facing text. Commit messages say what changed and why in one line, with details below if needed.
