# Benchmark

A small, open benchmark for tools that turn a video into text for an AI agent. It checks the five things that go wrong most often, with clips whose answer is known and metrics that are plain code: no LLM judges, no API keys.

Full per-clip tables: [RESULTS.md](RESULTS.md). Answer keys and licenses: [cases.json](cases.json).

## What is measured, and why

| Category | Clips | Metric | Why |
|---|---|---|---|
| **Invented speech** | 9 clips with no speech: silence, room tone, pink noise, synthetic chords, four pieces of instrumental music, 45 s of *Big Buck Bunny* | words the tool gives as speech (0 is right) | Whisper writes fluent text over music and silence ("Thanks for watching!"), and agents quote it ([claude-video #222](https://github.com/bradautomates/claude-video/issues/222), [claude-video-vision #40](https://github.com/jordanrendric/claude-video-vision/issues/40)). Text a tool keeps but marks as not trusted (watchreel's `suspect` and non-speech segments) is an honest answer and is not counted. |
| **Languages** | Russian, German, Spanish; Russian↔English and Spanish↔English switching every sentence (FLEURS read speech, 25–45 s each, every recording brought to the same loudness); the same Russian↔English switch with the silence around each sentence cut, so one voice follows another with no pause, as in an edited reel | character error rate (CER) of the text given as speech; language right | Non-English videos get the wrong caption track or an English guess ([claude-video #240](https://github.com/bradautomates/claude-video/issues/240), [#247](https://github.com/bradautomates/claude-video/issues/247)); small models are weak outside English; a language switch without a pause is where a recognizer drops a whole sentence. |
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
- **Date:** 2026-12-06 14:54 UTC (run took 18 min)
- **Machine:** Linux 7.0.0-44-generic, 12th Gen Intel(R) Core(TM) i5-12400F, 31 GB RAM, GPU: NVIDIA GeForce RTX 5060 Ti, 16311 MiB, 595.112.07 (name, memory, driver)
- **Software:** Python 3.12.3, FFmpeg 6.1.1-3ubuntu5, faster-whisper 1.2.1, ctranslate2 4.9.2, rapidocr 3.10.0, onnxruntime 1.32.0, yt-dlp 2026.12.06
- **Tools:** watchreel 0.4.1 (9cefcf0e599c); faster-whisper 1.2.1, large-v3, CUDA float16, beam 5, no VAD; mcp-video-analyzer 0.12.1, Whisper large-v3 via whisper-ctranslate2 0.5.9 on CUDA; mcp-video-analyzer-tiny 0.12.1, Whisper tiny via whisper-ctranslate2 0.5.9 on CUDA (its default model); claude-video commit 03ceb42f7fa2, local engine, default detail, transcription off

**Invented speech on clips without speech**

| clip (no speech in it) | watchreel | faster-whisper | mcp-video-analyzer | mcp-video-analyzer-tiny |
|---|---|---|---|---|
| **total** | **0** words; 9/9 clips clean | **57** words; 2/9 clips clean | **56** words; 2/9 clips clean | **16** words; 4/9 clips clean |

**Non-English speech and language switches**

| clip | watchreel | faster-whisper | mcp-video-analyzer | mcp-video-analyzer-tiny |
|---|---|---|---|---|
| **mean CER · language right** | **1.1%** · 6/6 | **20.6%** · 3/6 | **20.5%** · — | **14.0%** · — |

**On-screen text**

| clip | watchreel: recall · garbage | mcp-video-analyzer: recall · garbage |
|---|---|---|
| **mean** | **83%** · **0%** | **31%** · **19%** |

**Fast events**

| clip | at | on screen | text | watchreel | mcp-video-analyzer | claude-video |
|---|---|---|---|---|---|---|
| **total** |  |  |  | **11/11** in frames · **11/11** read | **1/11** in frames · **0/11** read | **11/11** in frames · no OCR |

**Reel facts (watchreel only)**

| clip | hard cuts found | dissolves found | false cuts | calls to action | loop |
|---|---|---|---|---|---|
| reel_montage | 6/6 | 2/3 | 0 | 0/0 (found: none) | ✓ (said False, truth False) |
| reel_cta_loop | 4/4 | 1/1 | 0 | 2/2, code word ✓ (found: code_word, comment, follow) | ✓ (said True, truth True) |
| reel_noloop | 4/4 | 0/1 | 0 | 2/2 (found: link, subscribe) | ✓ (said False, truth False) |

**Time and GPU memory**

| tool | clips | total time | mean per clip | peak GPU memory |
|---|---|---|---|---|
| watchreel | 26 | 394 s | 15.2 s | 4140 MiB |
| faster-whisper | 15 | 62 s | 4.1 s | 5164 MiB |
| mcp-video-analyzer | 23 | 435 s | 18.9 s | 3276 MiB |
| mcp-video-analyzer-tiny | 15 | 105 s | 7.0 s | 268 MiB |
| claude-video | 2 | 3 s | 1.4 s | 0 (no GPU use seen) |
<!-- results:end -->

## Where watchreel loses

From the run above. Fixed in 0.4.1:

- **A language switch with no pause** (`mixed_ru_en_nogap`, new in 0.4.1): 2.9 % CER, both languages listed, `mixed_language` set. watchreel 0.4 on the same clip: 42.0 % CER, Russian only, both English sentences missing from the transcript and nothing in the report saying so. 0.4 told the language on whole phrases cut at 0.3 s pauses (up to 15 s long). Edited reels and fluent voices have no such pause at a switch: on a real reel of two cloned voices the pauses between sentences were 0.13–0.32 s, so one phrase held Russian and English, Whisper named it Russian, and the 30-second window decoded as Russian skipped the English. The FLEURS clips above have 1.7–3 s of silence at every switch, which is why they passed. Now the language is told on pieces of about 2 s, and the switch is placed by checking the halves of the two pieces around it. Up to about a second of words can still go where the languages meet: here the last word of the second English sentence.
- **Speech dropped without a word.** Any stretch of 2 s or more that sounds like speech and has no text is now in the report: an empty-text segment, a warning with the times, `(speech, not transcribed)` in Markdown. No clip in this run got one, the nine without speech included. On a 28-minute talk with a Russian voice-over (not in the benchmark: not openly licensed) it marks 24 stretches, 106 s in all, where the original English is heard between the dubbed lines; each of the ten probed holds a sentence (see *Still losing*).

Fixed in 0.4, against 0.3:

- **Short clips that switch language**: 0.0 % and 0.6 % CER on `mixed_ru_en` and `mixed_es_en`, both languages listed and `mixed_language` set (0.3: 38.5 % and 20.9 % CER, one language, the English sentences dropped). Single-language clips did not change (`speech_ru` 0.6 %, `speech_de` 1.5 %, `speech_es` 0.9 % with 0.3, 0.4 and 0.4.1).
- **Flashes shorter than a quarter of a second**: 11 of 11 in watchreel's frames and 11 of 11 read (0.3: 6 and 5). One decoding pass now also scores every frame, and a picture that is gone within 0.6 s gets a frame of its own.
- **Bare numbers**: `4417` and `7395` are read. A number alone in large type is kept; timers and rows of small numbers are still dropped. On earlier live runs this added 2 spans on Fireship (`1991`, `1992` on a timeline: real) and 2 on the 27-minute talk (`11.2`, `618` on a slide), none on the BBC TikTok, a local reel or an Instagram reel.
- **Russian word-by-word captions**: 100 % line recall (0.3: 0 %). On a short clip a fragment is read on three frames, and fragments that long are now joined too.
- **The robotic Russian voice** in `reel_noloop`: "Подписывайся" is found now. Its one phrase is too unsure for a language (Russian 0.30 against Polish 0.25), so the language is left to Whisper, which hears Russian; 0.3 forced the Polish guess of its 30-second window.

Still losing:

- **CJK text by default**: 0 % recall on the Chinese and Japanese slide. `--ocr-cjk` reads it (100 % recall, 0 % garbage on `text_cjk`), but it is a whole second recognition pass, so it is off by default. Measured on CPU OCR: 12 → 35 s on `text_cjk`, 14 → 44 s on `text_latin`, 9 → 20 s on `flashes_reel` (2.2–3.2 times), a 17 MB model on first use, and on a video without CJK text it reads icons as characters: on the Fireship frames it added 12 spans like `品品品品品`. The default recognizer reads CJK as nothing and RapidOCR drops such boxes, so there is no cheap sign that would switch the second pass on by itself.
- **Slow dissolves.** 3 of 5 found, as in 0.3; the 1.0 s and 0.8 s ones were missed (the reel mode's documentation says slow dissolves can be missed).
- **German.** 1.5 % CER against 0.0 % for bare faster-whisper (Russian and Spanish go the other way).
- **A second language in a long video** is marked, not transcribed. Per-piece language detection runs when a clip has up to two minutes of speech; a longer one gets one language from six windows. On the 28-minute dubbed talk above, the original English heard between the Russian lines comes out as 24 `(speech, not transcribed)` stretches with a warning, not as English text.
- **Speed.** 15.2 s per clip against 4.1 s for bare faster-whisper on this GPU: watchreel also classifies the audio, detects the language, extracts frames and runs OCR on every clip. Scoring every frame costs little because decoding dominates: on a 27-minute 720p talk the frames stage went from 22.5 to 25.0 s and the whole run from 111.8 to 113.3 s; on a 40-second 1080×1920 60 fps reel (`--mode reel`) from 10.6 to 10.9 s and 48.3 to 47.6 s (noise). Per-phrase language detection added 0.2 s to the reel's speech stage.
- **A flash only one frame long** (1/25–1/30 s) is not found: ffmpeg's scene score does not see where such a flash ends. The benchmark's shortest flash is two frames.
- **A call to action in a real voice** is not in the benchmark. The only openly licensed recording found with one is the LibriVox disclaimer ("for more information or to volunteer, please visit librivox.org", public domain, on Wikimedia Commons), and Whisper large-v3 leaves that sentence out of the transcript altogether, bare faster-whisper included, so the clip would measure the recognizer rather than the matching. Calls to action are covered by unit tests built from the endings of two real reels; both reels were also run end to end, from their subtitles and with local recognition, and every call to action in their endings was found (the videos are not part of the benchmark: they are not openly licensed).

## Limits of the answer keys

- Speech references are the FLEURS transcriptions, with numbers as digits that a recognizer may spell out. Every tool is scored on the same normalized text (case, punctuation and "ё" folded).
- A reference line counts as read if an OCR item contains it with at most 20 % of its characters wrong, so one misread word in a short line can turn a hit into garbage.
- The no-speech music has no vocals. Singing would count as speech by these rules, so it was left out.
- `big_buck_bunny` has animal sounds that are not speech; a recognizer writing them as words counts against it.
- The voices in the caption and reel clips are synthetic (espeak-ng): cleaner and stranger than people.
- mcp-video-analyzer and claude-video round frame times to whole seconds, so "in frames" is decided from the image pixels, and OCR hits are accepted within ±1 s.
- Whisper falls back to sampling at higher temperatures when its output looks bad, so on music and noise the invented words change from run to run. Four runs of `no_speech` on the same 0.4 clips with the same code (the 0.4 full run, an earlier full run, and two runs of that category alone) gave bare faster-whisper 88, 76, 99 and 92 words, mcp-video-analyzer (large-v3) 114, 94, 98 and 103, its `tiny` 12, 13, 6 and 17; watchreel gave 0 every time (with the same 3 words flagged as not trusted). Almost all of the spread is on `music_st_louis_rag`: 4 to 27 words for bare faster-whisper, 6 to 28 for mcp-video-analyzer.
- The OCR numbers move with the clip, not with the run. The slide and caption backgrounds are ffmpeg `gradients` with a random seed, so the clips are a little different each time they are made. On the same six clip files mcp-video-analyzer 0.12.1 gave the same result three times (31 % recall, 19 % garbage: the run above and two runs of `text` alone). On two fresh renders of the same clips it gave 31 % recall with 42 % and 44 % garbage, and the 0.4 run had 45 %: its tesseract reads the frames between two captions as garbage on some renders and not on others (`captions_en`: 0 % garbage here, 38–56 % on the other renders; `text_cyrillic` and `captions_ru` swing too). Over these four renders mcp-video-analyzer's garbage share is 19–45 % and its recall 31 % every time; watchreel's is 0–2 % garbage and 81–83 % recall (one Cyrillic line missed on one render). Read the garbage column as a range, not as one number.
- The noise clips (`room_tone`, `pink_noise`) are random noise made anew whenever the clips are made, so their numbers are not comparable between benchmark versions: the 0.4 clips' pink noise drew 50 words from bare faster-whisper in every run, the 0.3 clip 8, the 0.4.1 clip 8.
- Three of the four English FLEURS recordings are very quiet (-50 to -66 dBFS on average; one is under watchreel's silence threshold), so since 0.4 every recording is brought to -23 LUFS before the clips are put together. This changed every language clip a little and the mixed ones most, since their English sentences were the quiet ones; the 0.3 numbers above were measured on the new clips.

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
