# watchreel reference

The full description of the command line, the MCP server, the report and how watchreel decides. The overview is in the [README](../README.md).

## Install

Requires Python 3.11 to 3.14 and FFmpeg (`ffmpeg` and `ffprobe` on `PATH`, any version from 4 to 9). Python 3.15 does not work yet: ONNX Runtime has no build for it, so `pip install watchreel` fails there, and so do `uvx` and `uv tool install` when the Python `uv` picks is 3.15. Name the version: with `--python 3.12`, `uv` uses Python 3.12 and downloads it when it is missing.

```bash
uv tool install --python 3.12 watchreel     # puts `watchreel` on PATH
# or: pipx install --python python3.12 watchreel
# or, without installing: uvx --python 3.12 watchreel <url>
# or, from a clone: uv sync && uv run watchreel ...
watchreel doctor                            # is everything watchreel needs on this machine?
```

`watchreel doctor` prints one line for each thing watchreel needs: `ffmpeg` and `ffprobe`, the Python libraries, the device and model that speech recognition will use, the models already downloaded, the free disk space, and whether the `watchreel` command is on `PATH`. A line is `ok`, `note` (nothing to fix, for example a model that the first run will download), `warn` (works now, may fail later, for example a yt-dlp older than 120 days) or `fail`, with the command that fixes it. It reads only this machine: no network, nothing downloaded. `--json` prints the same as JSON. The exit code is 0 when nothing is marked `fail` and 6 otherwise. In the output the home folder is written as `~`, so it can be pasted into an issue.

### Speech model

Speech recognition uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper), on the best device it finds: a CUDA GPU when CTranslate2 can see one, else the GPU of an Apple Silicon Mac through CTranslate2's Metal (MPS) backend, else the CPU. `--device cpu` skips the GPU.

| Device | Default model | First download, into `~/.cache/huggingface` |
|---|---|---|
| CUDA GPU | `large-v3` | about 3 GB |
| Apple Silicon GPU (MPS) | `large-v3-turbo` from 0.7.0, `small` before | up to about 2.1 GB from 0.7.0, 0.5 GB before |
| CPU | `large-v3-turbo` from 0.7.0, `small` before | up to about 2.1 GB from 0.7.0, 0.5 GB before |

On the Apple GPU and the CPU, from 0.7.0 the `small` model tells the language of each piece of speech in a video with up to two minutes of speech (see Language below) and the larger model writes the text, so a first run on such a video downloads both: `large-v3-turbo` is 1.6 GB and `small` 0.5 GB. With longer speech `large-v3-turbo` tells the language itself. On CUDA `large-v3` does both.

**Choosing a model.** `--model NAME` picks another model for one run (`small`, `large-v3-turbo`, `large-v3` and the other faster-whisper names). From 0.7.0 MCP `analyze_video` takes `model` for one run, and the `WATCHREEL_MODEL` environment variable picks one for every run, the MCP server's included, so it can be set in the `env` of a client's server config, for example `claude mcp add watchreel -e WATCHREEL_MODEL=small -- watchreel mcp`.

**When the Apple GPU fails.** CTranslate2 marks its MPS backend experimental. From 0.7.0, when recognition fails there with an error that names MPS, Metal or memory, it runs again on the CPU with the CPU's default model, or the model you chose, and the report says so in a warning. Before 0.7.0 only CUDA errors were retried this way.

**Speed.** On an M5 Pro with the models downloaded, the speech stage of a 1:51 Russian voiceover took about 21 s on the Apple GPU and 68 s on the CPU with `large-v3-turbo` in 0.7.0, against about 17 s and 58 s with `small` in 0.6.0. `small` made more mistakes on it: it wrote «питью» for «пятью» and «гадятся» for «годятся», which `large-v3-turbo` got right. When `large-v3-turbo` also told the language of each piece itself, the speech stage took 236 s on the CPU, which is why `small` does it. A whole run on a 56-second YouTube Short in reel mode, the video download included, took 16 to 17 s on the Apple GPU with 0.8.0, and 21 to 22 s with `--ocr` (OCR itself 4.5 s); 0.7.0, which always read the text on screen, took 22 to 24 s.

### GPU for on-screen text (optional)

OCR runs on ONNX Runtime. The default `onnxruntime` package is CPU-only. To run OCR on an NVIDIA GPU, replace it with `onnxruntime-gpu` in the same environment:

```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]"    # pulls the CUDA and cuDNN libraries from PyPI (~2.5 GB)
```

watchreel then uses the CUDA provider and falls back to CPU if it is missing or fails; `ocr.device` in the report says which one ran. On a 43-second 1080×1920 TikTok (40 frames) OCR took 33 s on CPU and 6 s on an RTX 5060 Ti.

## Command line

```bash
watchreel https://www.youtube.com/watch?v=... --format md
watchreel https://www.tiktok.com/@user/video/... --mode reel --format md
watchreel clip.mp4 --out analysis/ --ocr      # also read the text on screen (0.8.0 or newer)
watchreel https://www.youtube.com/watch?v=... --transcript-only --format md   # only what is said
watchreel https://www.instagram.com/reel/... --cookies cookies.txt
watchreel https://www.youtube.com/@channel/shorts --batch 10 --format md
watchreel https://www.youtube.com/watch?v=... --speakers --format md      # podcast: who speaks when
```

```
watchreel <url|path> [--out DIR] [--format json|md] [--mode full|reel] [--batch N] [--transcript-only] [--ocr | --no-ocr] [--ocr-cjk]
                    [--speakers] [--num-speakers N] [--no-frames] [--subtitles manual|any|off] [--no-subtitles] [--max-frames N]
                    [--cookies FILE] [--device auto|cuda|mps|cpu] [--model NAME] [-q]
watchreel --version
watchreel doctor [--json]   # check this machine
watchreel mcp               # MCP server on stdio
```

The report is printed to stdout and written to `report.json` and `report.md` (and, when there is speech, subtitles in `transcript.srt`) in the output directory (default `./watchreel-out/<slug>-<hash>/`, where the hash comes from the full URL or absolute path, so two files with the same name do not share a folder), together with the downloaded media and `frames/`.

`--batch N` takes a profile, channel or playlist URL and analyzes its first N videos (1 to 50) in the site's order, which on a profile is usually the newest first; the mode defaults to `reel`. Each video gets its own folder inside the output directory, as a single run would write it, and the output directory gets `summary.md` and `summary.json`: one row per video with its date, length, views, likes, views divided by the batch median (`x median`) and, in reel mode, the speech and on-screen text of the first 3 s, cuts per 10 s, words per minute, on-screen text share, word-by-word captions, the speech and on-screen text of the last 5 s (from 0.7.0; calls to action before) and loop. From 0.8.0 the on-screen text columns are in the table only with `--ocr` (MCP `analyze_batch(ocr=true)`); without it `summary.md` says the text was not read, and `summary.json` has `"ocr": false` with the text cells null. Rows also carry the video's age in days: views of a video younger than 7 days are still growing. The summary is rewritten after every video, so a run that is stopped or times out keeps what it finished. A video that fails is listed with its error and the others go on; the run fails only when none could be analyzed, with the error kind they share. A YouTube channel's main page lists tabs, not videos: pass a tab such as `@channel/shorts` or `@channel/videos`. Instagram profiles do not work, because yt-dlp marks its Instagram profile extractor as broken; TikTok profiles, YouTube tabs and playlists do. Three YouTube Shorts of 37 to 56 s took 66 s on an M5 Pro with `large-v3-turbo` and 0.7.0, which also read the text on screen.

`--ocr` reads the text on screen on the key frames into `ocr.items` (see [How it decides](#how-it-decides)). From 0.8.0 it is off by default: the key frames are still kept, and the agent looks at the ones it needs. Up to 0.7.0 the text was always read and `--no-ocr` skipped it; `--no-ocr` still works and changes nothing. Do not pass `--ocr` to 0.7.0 or older: they take it as `--ocr-cjk`, a second OCR pass. In `report.md` a run without OCR says the text was not read, and the reel line of accounts and links says the screen was not checked. Without OCR `ocr.engine` is null, `ocr.items` is empty, and in reel mode `hook.first_frame_text`, `on_screen_text_share` and `word_captions` are null and no mentions come from the screen. On six YouTube Shorts of 46 s to 2:54 in reel mode with 0.7.0, 40 key frames each, OCR on the CPU of an M5 Pro took 5 to 35 s of runs of 24 to 57 s, more where more text is on screen. `--ocr-cjk` reads Chinese and Japanese too, with a second pass, and turns OCR on by itself.

`--transcript-only` is the light run: the transcript with its audio classes, the report and `transcript.srt`, with no key frames and no on-screen text (the same as `--no-frames` from 0.8.0, `--no-ocr --no-frames` before; it does not go with `--ocr`). On a 56-second YouTube Short it took 12 to 14 s with 0.8.0, against 16 to 17 s for `--mode reel` and 21 to 22 s for `--mode reel --ocr`, on an M5 Pro with `large-v3-turbo`. It does not go with `--mode reel`, which measures key frames; with `--batch` the mode then defaults to `full`.

`--speakers` finds who speaks when (see [Speakers](#speakers)); `--num-speakers 2` when the number of speakers is known (it implies `--speakers`).

`--subtitles` says where the transcript of a link comes from (see [How it decides](#how-it-decides)):

| Value | Transcript |
|---|---|
| `manual` (default) | the platform's manual subtitles in the video's original language; otherwise local recognition; the platform's automatic captions only if local recognition fails |
| `any` | manual subtitles, else automatic captions in the original language, else local recognition. Faster, but automatic captions are not checked and assume one language |
| `off` | always local recognition. `--no-subtitles` is the same |

| Exit code | Meaning |
|---|---|
| 0 | ok |
| 2 | bad arguments |
| 3 | file not found, or URL not supported |
| 4 | the post needs a login: pass `--cookies FILE` |
| 5 | download failed |
| 6 | missing dependency (FFmpeg, `--device cuda` without a GPU for speech, or `--device mps` without CTranslate2's Metal backend) |
| 7 | the media could not be decoded |

## MCP server

`watchreel mcp` is a stdio MCP server built on the official Python SDK. Tools:

| Tool | Returns |
|---|---|
| `analyze_video(source, mode="full"\|"reel", out_dir?, cookies?, device?, model? (0.7.0), ocr? (off by default from 0.8.0), ocr_cjk?, transcript_only?, speakers?, num_speakers?, subtitles="manual"\|"any"\|"off", max_frames?, timeout_s?)` | the Markdown summary and the paths of `report.md`, `report.json` and `frames/`; `subtitles` as `--subtitles` above |
| `analyze_batch(source, limit=10, mode="reel"\|"full", out_dir?, cookies?, device?, model? (0.7.0), ocr? (0.8.0), subtitles?, timeout_s?)` | for a profile, channel or playlist: the summary table of `--batch` and the paths of `summary.md`, `summary.json` and each video's `report.md`; `timeout_s` is for the whole batch |
| `get_frames(report_path, timestamps? \| start?, end?, count?, max_side?)` | frames as images (MCP image content), at exact times or spread over a range, up to 12 per call |
| `get_transcript(report_path, start?, end?, words?)` | a stretch of the transcript, suspect text marked, `S1:` before each line when the video was analyzed with speakers; from 0.7.0 `words=true` adds the time of each word under its line |

`analyze_video` runs the analysis in a child process. Each stage (download, audio, speech, frames, OCR, reel) is sent as a progress notification, and so is the first download of a speech model, with a heartbeat every 10 s while a stage runs. It stops with an explicit error after `timeout_s` (default 1800). Without `out_dir`, output goes to `watchreel-out/<slug>-<hash>/` in the client's first root, the user's project folder, as the command line writes it in its working directory; a client that sends no roots, or a first root that is not a writable folder, gets `~/.cache/watchreel/runs/<slug>-<hash>/` instead. If the agent runs in your home folder, that is `~/watchreel-out/`. A default `watchreel-out/` gets a `.gitignore` with `*`, here and on the command line, so downloaded media stays out of git. The tool returns the paths of `report.md`, `report.json`, `frames/` and, when there is speech, `transcript.srt`. GPU memory is released when the child process ends.

Relative paths (`source="clip.mp4"`, `out_dir="out"`) are resolved against the client's MCP roots when the client sends them: the source is looked up in every root, `out_dir` is taken from the first. Some hosts start the server in the plugin's folder rather than your project, so without roots a relative path that does not exist gives an error naming the server's working directory; pass an absolute path then.

## Reel mode

`--mode reel` (or `mode="reel"` in MCP) adds a `reel` section to the JSON and the Markdown. It contains measurements and pattern matches only; why a reel works is left to the agent (the skill has a step-by-step breakdown).

| Field | What it is |
|---|---|
| `hook` | the opening key frame and its text (`first_frame_text`, null without OCR or without frames; from 0.7.0 the text as read on that frame, so a caption joined from fragments gives only the fragment that was there), when trusted speech starts (`speech_starts`, however late; speech marked as not transcribed does not count) and the first cut (`first_cut`). Before 0.7.0 (schema 0.3) it also copied the trusted speech and on-screen text of the first 3 s, and `ending` those of the last 5 s; from 0.7.0 they are read from `transcript.segments` and `ocr.items`, and so are calls to action, which schema 0.3 listed in `cta` |
| `cuts`, `cuts_per_10s` | times of edits: ffmpeg scene score ≥ 0.15 on frames compared at 4 fps, scores within 0.5 s merged; hard cuts and short dissolves count, slow dissolves can be missed |
| `speech_words`, `words_per_minute` | words in trusted speech, counted between spaces, over the time from the first to the last speech segment. `words_per_minute` is null when the transcript's language is written without spaces between words (Chinese, Japanese, Thai, Lao, Khmer, Burmese, Cantonese, Tibetan), where that count would be far too low |
| `pauses` | gaps of 0.3 s or more in the voice between the first and the last voiced moment, from the voice detector's 32 ms frames (Silero VAD, with its own hysteresis: below 0.35 starts a gap, 0.5 or above ends it); music or noise under a gap does not fill it. `count`, `total`, `longest`, and `by_length` in bands 0.3–0.7, 0.7–1.5, 1.5–3 and 3+ s. Null without audio, and without any voice in it (music only): no voice is not the same as no pauses |
| `on_screen_text_share` | share of key frames that show text; null without OCR or without frames |
| `word_captions`, `caption_fragments` | animated word-by-word captions: 5 or more short fragments joined into caption lines. Fragments are joined only when they match the speech and come within 2 s of each other, so from 0.7.0 `word_captions` is null, not false, when that could not be seen: without OCR, without trusted speech, or when the key frames during speech are more than 2 s apart (median). With the default 40 key frames that is usual on a reel longer than about 80 s: on a 1:51 reel they were 3 s apart |
| `mentions` | @accounts, links (full URLs; bare domains with a common ending such as `nasa.gov` or `example.com`, while `.me`, `.to`, `.so`, `.co`, `.app`, `.live` and `.by` count only with `www` or a path, as in `t.me/channel`, so "Follow.me" is not a link; and spoken ones with a Latin name: "librivox dot org", «watchreel точка ру») and #hashtags in the title, the description, trusted speech and on-screen text, each once per source, with the time where it is said or shown. E-mail addresses are not accounts. A bare name that is counted as a link can also be a file name (`logo.ai`); the value is kept as read, for the reader to judge. From 0.8.0 a full URL counts only when its host ends in a top-level domain, so a line cut off at the edge of the frame (`http://www.e`) is not a link, and a site heard in the speech that is one or two letters off a site in the on-screen text, the title or the description (`lamlabs.ai` against `lumalabs.ai`) gets a warning, since the speech recognizer spells unknown names by ear; the mention keeps the spelling as heard. Links are not opened or checked |
| `loudness` | EBU R128 loudness of the whole audio track from ffmpeg's `ebur128`: integrated loudness (LUFS), loudness range (LU) and true peak (dBFS). Null without audio |
| `loop_similarity`, `loops` | how alike the first and last frame are (32×32 grayscale: the lower of pixel closeness and correlation, so two different dark frames do not match); `loops` is true at 0.9 and above |

## Speakers

`--speakers` (MCP `speakers=true`, Python `analyze(speakers=True)`) finds who speaks when and adds:

- `speakers`: the voices `S1`, `S2`, ... in the order they first speak, with `talk_time`, `share`, `turns` and `first` (when they first speak);
- `speaker` on every trusted speech segment: the voice whose turns cover most of it. A recognizer segment that spans a change of speaker goes to the one who says more of it.

`report.md` gets a **Speakers** line, and transcript lines start with the voice (`S1: ...`), split where the voice changes.

It runs [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) with two ONNX models, downloaded once into `~/.cache/watchreel/speakers/` and checked against a SHA-256: pyannote segmentation 3.0 (MIT) finds where voices start, stop and overlap, and 3D-Speaker CAM++ (trained on Chinese and English) makes a voice print of each stretch; the prints are clustered at sherpa-onnx's default threshold 0.5, or into N speakers with `--num-speakers N`. Stretches under 0.3 s are dropped and one voice's stretches less than 0.5 s apart are one turn. On an M5 Pro, 4 minutes of a podcast took 8 s on the CPU in one run. On a student interview with music under the voices and fast edits it found 5 voices where 2 or 3 people speak.

Measured once by hand (there is no speakers case in `bench/` yet): a mix that switches between two real Russian podcast voices every 10 s (all 8 turns right, each within 0.4 s), a synthetic three-voice English dialogue (three voices; two edges off by about 0.6 s) and sherpa-onnx's four-speaker Chinese sample (four voices). Voices that sound alike can be merged, a voice on a phone line or with heavy music under it can be split, and the labels are voices, not names.

## Python

```python
import watchreel

report = watchreel.analyze("https://www.youtube.com/shorts/...", device="auto", ocr=True, mode="reel")  # ocr is False by default from 0.8.0
print(report.has_speech, report.transcript.language, report.transcript.source)
trusted = [s.text for s in report.transcript.segments if not s.suspect]
print(report.reel.cuts_per_10s, report.reel.words_per_minute)
print(report.to_markdown())          # compact summary for an LLM context
data = report.to_dict()              # JSON-ready, with "schema_version"
srt = report.to_srt()                # subtitles from the trusted speech, "" when there is none

# Several videos: writes each video's reports and summary.md / summary.json into the folder.
summary = watchreel.analyze_batch("https://www.youtube.com/@channel/shorts", "out", limit=10, mode="reel")
for row in summary.rows:
    print(row.url, row.age_days, row.views, row.views_vs_median, row.cuts_per_10s)
```

The JSON schema (version 0.4) is in [`src/watchreel/schema/report.schema.json`](../src/watchreel/schema/report.schema.json).

## How it decides

- **Transcript source.** Platform subtitles are used only when they are in the video's *original* language. By default (`--subtitles manual`) that means a manual track; without one, the audio is transcribed locally, and the platform's automatic (speech-recognized) track is used only if local recognition fails (no model, a broken runtime), with a warning. Auto-translations are never used. On dubbed videos with several `-orig` tracks the original is taken from the original audio track. `transcript.source` says which one was used. When automatic captions are used (`--subtitles any`, or the fallback), a warning says their quality is not checked, that they assume one language so a second one is not detected, and how to get local recognition.

  Why: on 9 public YouTube videos that have both a manual and an automatic track (4 English, 5 Russian of which 2 are English lessons in Russian, one Short, eight of 4:47 to 13:54), with the manual track as the reference, automatic captions had 17.2 % word error rate pooled over all words (English 3.8 %, Russian 25.0 %). Local large-v3 on a GPU had 12.4 % (2.8 %, 18.0 %) and was at or below automatic captions on all 9. `small`, the CPU default before 0.7.0, had 17.3 % (3.2 %, 25.6 %): better than automatic captions on all 4 English videos, worse by 0.6–3.3 points on 3 of the 5 Russian ones. `small` ran at 9–12 times real time on four threads of an i5-12400F (a 10-minute video in about a minute; the speech stage, model loading included), so with `small` a CPU and a long video are no reason to prefer automatic captions, and there is no threshold by device or length. On the case that started this, a 35-second Russian short with English phrases, the automatic `ru-orig` track was garbled and had none of the English; local recognition found both languages (ru 0.61 / en 0.40 on a GPU) and transcribed the English phrases, on a CPU too. Where automatic captions do keep more: in a video with more than two minutes of speech mixing two languages, local recognition takes one language (see Language below); on an 11:40 English lesson in Russian, large-v3 left 14 stretches (69 s) as `(speech, not transcribed)`, 13 of them on English example sentences that the automatic captions have; the small model on a CPU wrote out some of those and left out others (18 stretches, 46 s). For such a video `--subtitles any` can be the better choice. The manual tracks of the two lessons leave those English sentences out, so their error rates there count real speech as errors for every source. Manual subtitles are often lightly edited, which puts a floor under every source (26–27 % on one Russian talk for both automatic captions and large-v3).
- **Language.** With up to two minutes of speech (reels, shorts, clips), detected on every piece of about 2 s of speech: Silero VAD phrases split at pauses of 0.15 s, phrases under 1.3 s joined with the next one, longer ones cut into equal pieces of 1.3–3 s. Pieces are short because fluent speech can run for 15 s without a pause and an edit can join two languages with no pause at all, and on a piece that holds both, Whisper names only one. If at least two languages each hold 20 % or more, the report says `mixed_language: true` and each run of pieces is transcribed in its own language: a 30-second reel switching between Russian and English every sentence keeps both. From 0.7.0 a language the check counts under 20 % gets runs of its own too when a piece names it with a probability of 0.8 or more (`mixed_language` stays false); when `small` named it (see below), the transcribing model has to name it on that piece too. Before, one English sentence in Russian speech was transcribed as Russian, and Whisper wrote it as a Russian translation or left it out with no gap to show it. English words inside a sentence of another language are not affected: a 2 s piece around them is named by the sentence's language. Where the language changes, the halves of the two pieces around the change are checked once more, so the switch is placed to about a second. A short phrase can still land in the other language's run, and Whisper then leaves it out; so every stretch the voice detector hears as speech and no segment covers is checked again: from 0.5 s, if Whisper finds the clip's other language there, and from 0.8 s in any case, it is transcribed on its own in the likelier of the clip's languages. After 0.8.0 (not released yet): word times can start the first word of the next segment too early, over the end of such a stretch, so when that word is 0.6 s or longer, the stretch is transcribed up to 0.5 s into it. A word decoded there is kept when it ends at most 0.3 s past the stretch; one that starts well inside the stretch, with at least half of it there, and runs on is cut at its end, and a last word that starts at the stretch's end and begins the first word is dropped. The next segment then starts where the kept text ends. The limits were set on one benchmark clip. The cost is one language check per 2 s of speech: about 0.15 s each on a GPU with large-v3, 0.9 s on a CPU with small. From 0.7.0, on an Apple GPU and on the CPU, `small` tells the language of the 2 s pieces even when a larger model transcribes: on a 1:51 reel on an M5 Pro, `large-v3-turbo` spent 40–55 s on its 53 pieces and `small` about 8 s. The transcribing model still tells the language of the 30 s windows, places each switch and checks the stretches left without text, a few checks a video. If `small` is not downloaded and there is no network to get it, the transcribing model tells the language. Longer videos are checked on up to six 30-second windows of real speech spread across the video; if the windows disagree, transcription runs in faster-whisper's multilingual mode, which picks a language per 30 seconds.
- **Honest speech.** The audio is split into speech / music / noise / silence from loudness, Silero VAD and spectral flatness. A segment is `suspect` when it sits on non-speech audio, loops, has a high compression ratio, matches a known recognizer artifact ("Субтитры сделал DimaTorzok", "Amara.org"), or shows two weak signals together (high `no_speech_prob`, low log-probability, a stock sign-off). `has_speech` is true only if some non-suspect speech remains. Speech is never dropped silently: where the audio sounds like speech for 2 s or more, or the voice detector hears a phrase of 0.8 s or more inside speech, and no segment has text, the report adds a segment with empty text over that stretch, a warning with the times, and a `(speech, not transcribed)` line in Markdown. An agent should tell the user that this part is missing rather than present the transcript as complete (the skill and the MCP server tell it so).
- **Word times.** From 0.7.0 each segment from local recognition has `words`: every word with the second it starts and ends and the recognizer's probability, from faster-whisper's word alignment (`word_timestamps`). The times were not checked against a reference. Punctuation stays on its word, a dash can be a word of its own, and a word the aligner could not place can have the same start and end and a very low probability (one word of about 350 on a 1:51 reel with `--model small`). Subtitles and speech nobody transcribed have `words: null`. In `report.json` the words of a segment are written on one line. Word alignment also changes the transcript a little: each segment now starts at its first word and ends at its last, and Whisper's 30 s windows are cut at word ends, so segments can be split differently. On a 1:51 Russian reel with `large-v3-turbo` the text and the segments stayed the same and their edges moved by up to 0.1 s; with `--model small` on the CPU the same reel gave 44 segments instead of 51, a few words came out differently, and SRT cue times and `words_per_minute` moved with them. Decoding that reel with turbo took about the same time with and without words on an M5 Pro's GPU (8 s) and about 5 s more on its CPU (32 s against 27 s).
- **Frames.** One decoding pass scores scene changes twice: on frames sampled at 4 fps (for cuts and dissolves) and on every frame. A picture that appears and is gone again within 0.6 s (a flash, a very short shot) is a brief event; its first frame is kept first (`reason: "brief"`, up to a quarter of the budget). Then the strongest cuts are kept and the largest gaps are filled. In reel mode, from 0.7.0, one of the frames within the budget is the end of the opening shot, 0.25 s (one sampling step) before the first cut (`reason: "opening_end"`). Text that types or fades in over the opening is complete there, while the frame at the cut can be caught mid-transition; on a Russian reel with a cut at 2.5 s the hook line was whole at 2.25 s and blurred at 2.5 s. It is skipped when the first cut comes before 0.6 s. Clips shorter than 10 s are sampled every 0.5 s. Default budget: 40 frames (`--max-frames`). A flash only one frame long is not found: ffmpeg's scene score does not see where it ends.
- **On-screen text.** [RapidOCR](https://github.com/RapidAI/RapidOCR) on ONNX Runtime with the PP-OCRv5 "eslav" recognizer, which reads Latin and Cyrillic in one pass and installs from PyPI without system packages. Word boxes on one row are joined into lines. Lines without information are dropped: hex dumps, timers, bare numbers in small type and calendar grids, rows of one- and two-character tokens, and fragments of up to 3 characters below a 0.8 score; a number standing alone in large type (at least 5 % of the frame height) is kept. Latin/Cyrillic look-alikes mixed inside one word are fixed. The same text on neighbouring frames becomes one span, with small misreads allowed; two command lines that differ in an option (`git apply --stat`, `git apply --check`) stay two spans, while lines one character apart (`tar -xzf`, `tar -tzf`) are taken for one line read twice. Short word groups that appear one after another at the same height while the same words are spoken are joined into caption lines (`parts` > 1). From 0.7.0 each span has a `box`, `[x0, y0, x1, y1]` in fractions of the frame width and height: where the text stood, averaged over the key frames it was read on, and for a joined caption the box around all its fragments. It tells a caption at the bottom from a title at the top and shows how close text comes to the edges; it is not a reading order, since text set in blocks or columns is not sorted by it. In `report.md`, lines shown over the same seconds are listed top to bottom, then left to right. `--ocr-cjk` (`ocr_cjk` in Python and MCP) adds a second pass with the PP-OCRv5 Chinese recognizer (Chinese and Japanese, a 17 MB model downloaded on first use). It is off by default: it is a whole second recognition pass (OCR two to three times slower), and on videos without CJK text it can read icons and dot patterns as Chinese characters; see [the benchmark](../bench/README.md#where-watchreel-loses).
- **Cookies.** yt-dlp is used through its Python API, which does not read yt-dlp config files. Cookies are only used when you pass `--cookies`, and the file is never written back.

On a clip with only music, the Markdown report says `**Speech:** NO SPEECH DETECTED`, and any text the recognizer produced is listed as `⚠ suspect (non_speech_audio)`.

## Tests

```bash
uv run pytest
```

Synthetic fixtures (silence, tones, noise, Cyrillic `drawtext`, cuts) are generated with FFmpeg inside the tests. The MCP tests drive the server with the SDK client, in process and as a `watchreel mcp` subprocess. Real-world runs are opt-in:

```bash
WATCHREEL_IT_SOURCES="https://youtu.be/...,/path/clip.mp4" uv run pytest tests/test_integration.py
```

More in [CONTRIBUTING.md](../CONTRIBUTING.md).
