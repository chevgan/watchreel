# Benchmark

A small, open benchmark for tools that turn a video into text for an AI agent. It checks the five things that go wrong most often, with clips whose answer is known and metrics that are plain code: no LLM judges, no API keys.

Full per-clip tables: [RESULTS.md](RESULTS.md). Answer keys and licenses: [cases.json](cases.json).

## What is measured, and why

| Category | Clips | Metric | Why |
|---|---|---|---|
| **Invented speech** | 9 clips with no speech: silence, room tone, pink noise, synthetic chords, four pieces of instrumental music, 45 s of *Big Buck Bunny* | words the tool gives as speech (0 is right) | Whisper writes fluent text over music and silence ("Thanks for watching!"), and agents quote it ([claude-video #222](https://github.com/bradautomates/claude-video/issues/222), [claude-video-vision #40](https://github.com/jordanrendric/claude-video-vision/issues/40)). Text a tool keeps but marks as not trusted (watchreel's `suspect` and non-speech segments) is an honest answer and is not counted. |
| **Languages** | Russian, German, Spanish; Russian↔English and Spanish↔English switching every sentence (FLEURS read speech, 25–45 s each) | character error rate (CER) of the text given as speech; language right | Non-English videos get the wrong caption track or an English guess ([claude-video #240](https://github.com/bradautomates/claude-video/issues/240), [#247](https://github.com/bradautomates/claude-video/issues/247)); small models are weak outside English. |
| **On-screen text** | slides in Latin, Cyrillic and CJK script, a slide of small 18 px text, word-by-word animated captions in English and Russian | recall of reference lines; share of garbage OCR items | Text on screen carries much of a short video; most tools have no OCR or English-only OCR. |
| **Fast events** | a full-screen card with a word or number flashed for 0.08–0.5 s, 11 times in a 30 s vertical and a 2 min horizontal clip | the flash is in one of the frames handed to the agent (checked on pixels); its text is in the OCR | Models miss what happens between sampled frames ([google-gemini/cookbook#1571](https://github.com/google-gemini/cookbook/issues/1571)). |
| **Reel facts** | three synthetic montages with known hard cuts and dissolves, on-screen and spoken calls to action, a loop | cuts found (±0.3 s), false cuts, calls to action, loop | watchreel's `--mode reel`; no other tool reports these, so only watchreel is scored. |

Time per clip and peak GPU memory are measured for every run (a fresh process per clip, so model loading is included).

### Tools

- **watchreel**, this repository, default settings (`--mode reel` for the reel clips).
- **faster-whisper** "bare": the same large-v3 model on CUDA with the library defaults (no VAD, language from the first 30 s, no filters). It shows what watchreel's layers add on top of the recognizer.
- **[mcp-video-analyzer](https://github.com/guimatheus92/mcp-video-analyzer)** 0.12.1 from npm, its one-shot `analyze` CLI with default settings. Its Whisper fallback runs through `whisper-ctranslate2` on CUDA, as its README documents, twice: with large-v3 (the same model as watchreel) and with its default `tiny`. OCR is its default tesseract.js with `eng+por`.
- **[claude-video](https://github.com/bradautomates/claude-video)** at commit 03ceb42, local engine, default detail, frames only; it has no OCR. Its speech fallbacks were not run: the local WhisperX installer pins `torch==2.8.0` and `transformers==4.57.6`, which have open OSV advisories, and the cloud ones need a Groq or OpenAI key.
- Not run because they need paid keys: claude-video's Gemini engine (`GEMINI_API_KEY`), mcp-video-analyzer's TwelveLabs and OpenAI paths (`TWELVELABS_API_KEY`, `OPENAI_API_KEY`).

The competitors were installed only in a scratch directory, after an OSV.dev check of their full dependency lock. None of their code is copied here.

## Results

Totals from the last run, written by the benchmark itself; per-clip rows are in [RESULTS.md](RESULTS.md).

<!-- results:start -->
- **Date:** 2026-12-06 11:41 UTC (run took 16 min)
- **Machine:** Linux 7.0.0-44-generic, 12th Gen Intel(R) Core(TM) i5-12400F, 31 GB RAM, GPU: NVIDIA GeForce RTX 5060 Ti, 16311 MiB, 595.112.07 (name, memory, driver)
- **Software:** Python 3.12.3, FFmpeg 6.1.1-3ubuntu5, faster-whisper 1.2.1, ctranslate2 4.9.2, rapidocr 3.10.0, onnxruntime 1.32.0, yt-dlp 2026.12.06
- **Tools:** watchreel 0.3.0 (5c019c9cf200); faster-whisper 1.2.1, large-v3, CUDA float16, beam 5, no VAD; mcp-video-analyzer 0.12.1, Whisper large-v3 via whisper-ctranslate2 0.5.9 on CUDA; mcp-video-analyzer-tiny 0.12.1, Whisper tiny via whisper-ctranslate2 0.5.9 on CUDA (its default model); claude-video commit 03ceb42f7fa2, local engine, default detail, transcription off

**Invented speech on clips without speech**

| clip (no speech in it) | watchreel | faster-whisper | mcp-video-analyzer | mcp-video-analyzer-tiny |
|---|---|---|---|---|
| **total** | **0** words; 9/9 clips clean | **62** words; 2/9 clips clean | **89** words; 2/9 clips clean | **13** words; 4/9 clips clean |

**Non-English speech and language switches**

| clip | watchreel | faster-whisper | mcp-video-analyzer | mcp-video-analyzer-tiny |
|---|---|---|---|---|
| **mean CER · language right** | **15.1%** · 3/5 | **17.6%** · 3/5 | **17.6%** · — | **21.7%** · — |

**On-screen text**

| clip | watchreel: recall · garbage | mcp-video-analyzer: recall · garbage |
|---|---|---|
| **mean** | **67%** · **3%** | **31%** · **19%** |

**Fast events**

| clip | at | on screen | text | watchreel | mcp-video-analyzer | claude-video |
|---|---|---|---|---|---|---|
| **total** |  |  |  | **6/11** in frames · **5/11** read | **1/11** in frames · **0/11** read | **11/11** in frames · no OCR |

**Reel facts (watchreel only)**

| clip | hard cuts found | dissolves found | false cuts | calls to action | loop |
|---|---|---|---|---|---|
| reel_montage | 6/6 | 2/3 | 0 | 0/0 (found: none) | ✓ (said False, truth False) |
| reel_cta_loop | 4/4 | 1/1 | 0 | 2/2, code word ✓ (found: code_word, comment, follow) | ✓ (said True, truth True) |
| reel_noloop | 4/4 | 0/1 | 0 | 1/2 (found: link) | ✓ (said False, truth False) |

**Time and GPU memory**

| tool | clips | total time | mean per clip | peak GPU memory |
|---|---|---|---|---|
| watchreel | 25 | 361 s | 14.4 s | 4108 MiB |
| faster-whisper | 14 | 67 s | 4.8 s | 5164 MiB |
| mcp-video-analyzer | 22 | 435 s | 19.8 s | 3436 MiB |
| mcp-video-analyzer-tiny | 14 | 102 s | 7.2 s | 268 MiB |
| claude-video | 2 | 3 s | 1.4 s | 0 (no GPU use seen) |
<!-- results:end -->

## Where watchreel loses

From the run above:

- **Short clips that switch language.** Language is detected on 30-second windows of speech. A 30-second clip gives one window, so watchreel sees one language and transcribes everything in it. On `mixed_ru_en` it dropped the English sentences (CER 40 %, the same as bare faster-whisper); on `mixed_es_en` it did worse than bare faster-whisper (32 % against 27 %). Mixed-language detection only works on longer videos.
- **Flashes shorter than a quarter of a second.** Scene changes are scored on frames sampled at 4 fps, so a card on screen for 0.08–0.2 s is caught only when a sample lands on it: 6 of 11 flashes reached watchreel's frames. claude-video, which runs scene detection on every frame, caught all 11.
- **Bare numbers.** OCR cleaning drops lines without letters (to remove timers, hex dumps and calendar grids), so the flashed `4417`, which is in a frame, is not in the on-screen text.
- **CJK text.** The OCR recognizer reads Latin and Cyrillic only: 0 % recall on the Chinese and Japanese slide.
- **Russian word-by-word captions.** The fragments are read correctly but only partly joined, so no full caption line is in the output (0 % line recall; every piece is there and none is garbage).
- **Slow dissolves.** 3 of 5 dissolves were found; a 1.0 s and a 0.8 s one were missed (the reel mode's documentation says slow dissolves can be missed).
- **German.** 1.5 % CER against 0.0 % for bare faster-whisper (Russian and Spanish go the other way).
- **Speed.** 14 s per clip against under 5 s for bare faster-whisper on this GPU: watchreel also classifies the audio, detects language on several windows, extracts frames and runs OCR on every clip.
- **A robotic Russian voice.** The spoken call to action in `reel_noloop` is espeak-ng's Russian voice; Whisper took it for Polish, so "Подписывайся" was not found. A real speaker is unlikely to fail this way, but the clip stays as it was first recorded.

## Limits of the answer keys

- Speech references are the FLEURS transcriptions, with numbers as digits that a recognizer may spell out. Every tool is scored on the same normalized text (case, punctuation and "ё" folded).
- A reference line counts as read if an OCR item contains it with at most 20 % of its characters wrong, so one misread word in a short line can turn a hit into garbage.
- The no-speech music has no vocals. Singing would count as speech by these rules, so it was left out.
- `big_buck_bunny` has animal sounds that are not speech; a recognizer writing them as words counts against it.
- The voices in the caption and reel clips are synthetic (espeak-ng): cleaner and stranger than people.
- mcp-video-analyzer and claude-video round frame times to whole seconds, so "in frames" is decided from the image pixels, and OCR hits are accepted within ±1 s.
- Whisper falls back to sampling at higher temperatures when its output looks bad, so on music the invented words change from run to run. Two full runs on the same clips gave bare faster-whisper 58 and 62 words, mcp-video-analyzer (large-v3) 39 and 89 (almost all of the difference on `music_st_louis_rag`), its `tiny` 16 and 13; watchreel gave 0 both times. Every other number was the same in both runs.

## Reproduce

Needs FFmpeg with `drawtext` and `xfade`, `espeak-ng`, `fc-match` with the DejaVu and Noto Sans CJK fonts, and a CUDA GPU for the faster-whisper baseline. Downloads (about 140 MB: the music, a 480p *Big Buck Bunny*, and the first part of four FLEURS archives, read as a stream) are cached in `bench/work/downloads`, which is not committed.

```bash
uv sync
uv run python -m bench                     # watchreel and bare faster-whisper; writes RESULTS.md and the summary above
uv run python -m bench --only fast_events  # one category, or comma-separated case ids
uv run python -m bench --rescore           # score the saved outputs again without running anything
```

With the competitors, installed outside the repository:

```bash
mkdir -p /tmp/bench-tools && cd /tmp/bench-tools
npm init -y >/dev/null && npm install mcp-video-analyzer@0.12.1   # ffmpeg-static needs its install script
uv venv wct2 && VIRTUAL_ENV=wct2 uv pip install whisper-ctranslate2==0.5.9
git clone https://github.com/bradautomates/claude-video && git -C claude-video checkout 03ceb42
cd -
uv run python -m bench --mva-bin /tmp/bench-tools/node_modules/.bin/mcp-video-analyzer \
  --whisper-bin /tmp/bench-tools/wct2/bin/whisper-ctranslate2 --claude-video /tmp/bench-tools/claude-video
```

claude-video runs with `HOME` pointed into `bench/work`, so it writes no config into your home directory.

Code: [prepare.py](prepare.py) makes the clips, [tools.py](tools.py) runs the tools and reads their output, [score.py](score.py) holds the metrics (tested in `tests/test_bench_score.py`), [results.py](results.py) writes the tables.
