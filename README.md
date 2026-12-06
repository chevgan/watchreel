# vidsight

Turn a video link or a local file into structured JSON for LLMs and agents:

- **speech** with an honest label for every segment (speech / music / noise / silence) and a `suspect` flag on text the recognizer probably made up;
- **language** detected from the audio, including videos that mix languages; never translated;
- **on-screen text** (Latin and Cyrillic) merged into time spans;
- **key frames** saved as files, picked at scene changes;
- **metadata**: platform, title, author, duration, date, views, likes.

Everything runs locally, on GPU or CPU, with no API keys.

## Install

Requires Python 3.10+ and FFmpeg (`ffmpeg` and `ffprobe` on `PATH`, any version from 4 to 8).

```bash
git clone <repo> && cd vidsight
uv sync            # or: pip install .
```

Speech recognition uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper). A CUDA GPU is used automatically when CTranslate2 can see one; otherwise it runs on CPU. Models are downloaded on first use into `~/.cache`.

## Command line

```bash
vidsight https://www.youtube.com/watch?v=... --format md
vidsight clip.mp4 --out analysis/ --no-ocr
vidsight https://www.instagram.com/reel/... --cookies cookies.txt
```

```
vidsight <url|path> [--out DIR] [--format json|md] [--no-ocr] [--no-frames]
                    [--no-subtitles] [--max-frames N] [--cookies FILE]
                    [--device auto|cuda|cpu] [--model NAME] [-q]
```

The report is printed to stdout and written to `report.json` and `report.md` in the output directory (default `./vidsight-out/<slug>/`), together with the downloaded media and `frames/`.

| Exit code | Meaning |
|---|---|
| 0 | ok |
| 2 | bad arguments |
| 3 | file not found, or URL not supported |
| 4 | the post needs a login: pass `--cookies FILE` |
| 5 | download failed |
| 6 | missing dependency (FFmpeg, or `--device cuda` without a GPU) |
| 7 | the media could not be decoded |

## Python

```python
import vidsight

report = vidsight.analyze("https://www.youtube.com/shorts/...", device="auto", ocr=True)
print(report.has_speech, report.transcript.language, report.transcript.source)
trusted = [s.text for s in report.transcript.segments if not s.suspect]
print(report.to_markdown())          # compact summary for an LLM context
data = report.to_dict()              # JSON-ready, with "schema_version"
```

The JSON schema is in [`src/vidsight/schema/report.schema.json`](src/vidsight/schema/report.schema.json).

## How it decides

- **Transcript source.** Platform subtitles are used only when they are in the video's *original* language: a manual track first, then the automatic (speech-recognized) track. Auto-translations are never used. On dubbed videos with several `-orig` tracks the original is taken from the original audio track. Otherwise the audio is transcribed locally. `transcript.source` says which one was used.
- **Language.** Detected on up to six 30-second windows of real speech spread across the video. If the windows disagree, transcription runs in multilingual mode so each part keeps its own language (`mixed_language: true`).
- **Honest speech.** The audio is split into speech / music / noise / silence from loudness, Silero VAD and spectral flatness. A segment is `suspect` when it sits on non-speech audio, loops, has a high compression ratio, matches a known recognizer artifact ("Субтитры сделал DimaTorzok", "Amara.org"), or shows two weak signals together (high `no_speech_prob`, low log-probability, a stock sign-off). `has_speech` is true only if some non-suspect speech remains.
- **Frames.** Scene changes are scored at 4 fps; the strongest cuts are kept, then the largest gaps are filled. Clips shorter than 10 s are sampled every 0.5 s. Default budget: 40 frames (`--max-frames`).
- **On-screen text.** [RapidOCR](https://github.com/RapidAI/RapidOCR) on ONNX Runtime with the PP-OCRv5 "eslav" recognizer, which reads Latin and Cyrillic in one pass and installs from PyPI without system packages.
- **Cookies.** yt-dlp is used through its Python API, which does not read yt-dlp config files. Cookies are only used when you pass `--cookies`, and the file is never written back.

## Example output (`--format md`, shortened)

```
# source
local · 0:40

**Speech:** yes · source: local recognition (large-v3 on cuda) · language: ru
**Audio:** speech 100%

## Transcript
[0:00–0:29] Клод теперь может смотреть видео на ютубе и учиться любому навыку. …
[0:29–0:39] Кидаешь видео Хармози про офферы, и Клод переписывает твои коммерческие предложения. И не только YouTube. …

## On-screen text (rapidocr/PP-OCRv5 eslav (Latin+Cyrillic))
[0:04–0:08] простой способ | сделать нейросеть
[0:30–0:33] Claude Code | перепиши КП как у Хормози | Update(kp-klient.md)

## Key frames (40, in out/frames)
0:00 frame_001_00000.100s.jpg · 0:01 frame_002_00000.725s.jpg · …
```

On a clip with only music, the same report says `**Speech:** NO SPEECH DETECTED`, and any text the recognizer produced is listed as `⚠ suspect (non_speech_audio)`.

## Tests

```bash
uv run pytest
```

Synthetic fixtures (silence, tones, noise, Cyrillic `drawtext`) are generated with FFmpeg inside the tests. Real-world runs are opt-in:

```bash
VIDSIGHT_IT_SOURCES="https://youtu.be/...,/path/clip.mp4" uv run pytest tests/test_integration.py
```

## License

MIT
