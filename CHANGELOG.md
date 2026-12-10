# Changelog

All notable changes to watchreel. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0 a minor version can change the report format; the JSON schema carries its own `schema_version`.

All versions up to 0.5.2 were made on 2026-12-06 and 2026-12-07. 0.4.3 is the first one published on PyPI.

## 0.8.1

A fix for short phrases in the other language in mixed-language speech. The report format does not change.

### Changed
- The benchmark was run again with 0.8.0 on the same Linux machine with an RTX 5060 Ti (`bench/RESULTS.md`); the last full run was with 0.4.2. Speech without words: still 0 words on 9 clips. On-screen text: 83 % of lines found, 0 % garbage (0.4.2: 1 %). Fast flashes and reel facts: as before. Language: 2.1 % mean character error rate (0.4.2: 1.7 %), mostly from `mixed_ru_en_inserts`: its 1 s English insert "That didn't seem to make sense" now comes out as "you that didn't seem to make" (fixed, see Fixed). With word times (added in 0.7.0) turned off in the 0.8.0 code, that clip comes out exactly as in 0.4.2, in two runs each way. Speed: 15.4 s per clip against 4.1 s for bare faster-whisper (0.4.2: 15.2 s and 4.0 s). The README now says which version, GPU and speech model the numbers are from, and that `large-v3-turbo`, the default on an Apple GPU and a CPU, was not measured by the full benchmark.

### Fixed
- A short phrase in the other language right before a segment no longer loses its end. Word times (0.7.0) can start the first word of the next segment too early: on the benchmark clip `mixed_ru_en_inserts` «Испанцы» got 4.74–5.58 s, while the English insert before it ends at 4.90 s, and the insert, transcribed alone up to 4.74 s, came back as "you that didn't seem to make" with no mark in the report. When that word is 0.6 s or longer, such a stretch is now transcribed up to 0.5 s into it. A word decoded there is kept when it ends at most 0.3 s past the stretch, so the first word keeps at least half of itself; a word that starts well inside the stretch, with at least half of it there, and runs on is cut at its end, as before; a last word that starts at the stretch's end and begins the first word is dropped. A shorter first word is not run over, since it could be decoded again and written twice. The next segment then starts where the kept text ends. These limits were set on this one clip. On the language part of the benchmark (large-v3 on CUDA, 3 runs) that clip went from 8.3 % to 5.4 % character error rate, as with 0.4.2, and the mean from 2.1 % to 1.7 %; the other six clips did not change. With `large-v3-turbo` on an M5 Pro's GPU (one run each, against the same code without the fix) the insert comes out whole too: 10.0 % to 8.6 % on that clip, the rest being other turbo mistakes, and 1.9 % to 1.7 % mean, the other six clips the same.

## 0.8.0

The default changes: on-screen text (OCR) is read only when asked. The report format does not change.

### Changed
- OCR is off by default. `--ocr` on the command line, `ocr=true` in MCP `analyze_video` and `analyze_batch`, or `analyze(ocr=True)` in Python turns it on. Key frames are kept as before, and the agent looks at the ones it needs. On six YouTube Shorts of 46 s to 2:54 in reel mode with 0.7.0, OCR on the CPU of an M5 Pro took 5 to 35 s of runs of 24 to 57 s, and its text is a draft the agent has to check on the frame anyway. On the 56-second Short of the README a reel-mode run took 16 to 17 s, against 21 to 22 s with `--ocr`. Without OCR, `ocr.items` is empty and in reel mode `hook.first_frame_text`, `on_screen_text_share` and `word_captions` are null, with no mentions from the screen. `--no-ocr` still works and changes nothing, but it no longer goes with `--ocr-cjk`; `--ocr-cjk` (MCP `ocr_cjk`) turns OCR on by itself; `--transcript-only` with `--ocr` is an error. Do not pass `--ocr` to 0.7.0 or older: they take it as `--ocr-cjk`; MCP `ocr=true` is safe on every version.
- `report.md` says when the text on screen was not read (an On-screen text section with "Not read") and when OCR ran and read nothing ("None read on the key frames"); before, both looked like a video without text. In reel mode the line of accounts, links and hashtags says when the screen was not checked.
- The `--batch` table has its on-screen text columns (`first 3 s (text)`, `text share`, `word captions`, `last 5 s (text)`) only when OCR runs; without it `summary.md` says the text was not read, so empty cells are not taken for "no text on screen", and `summary.json` has `"ocr": false`.
- The skill and the instructions of the MCP server say when to turn OCR on: when the answer needs the text on screen across a whole video (slides, code, commands, links), for a skill made from a tutorial, and for the text columns of a batch. A frame costs an agent much more context than a line of text.
- The benchmark runs watchreel with `--ocr`, so its on-screen text results stay comparable.

### Added
- Reel mode: a warning when a site heard in the speech is one or two letters off a site in the on-screen text, the title or the description. On a Short the recognizer wrote `lamlabs.ai` while the screen showed `app.lumalabs.ai`, and the report listed the misheard site as a fact. Only names under the same ending are compared, one letter apart for names of 4 to 6 letters and two for longer ones, so `github.com` and `gitlab.com` or `notion.so` and `notion.com` give no warning. The mention keeps the spelling as heard; the warning names the other spelling and where it is.

### Fixed
- Reel mode: a full URL counts as a link only when its host ends in a top-level domain. OCR of a log line cut off at the right edge of the frame gave `http://www.e` as a mention. Text stuck to the host is cut off: `https://lumalabs.ai—it` and `https://example.com。` give the bare link.

## 0.7.0

The report format changes: the reel report moves to schema 0.4 and drops `cta`, `hook.speech`, `hook.text`, `hook.start`, `hook.end` and `ending`, and the rows of the `--batch` summary drop `calls_to_action` (both under Removed). Under Changed, `reel.word_captions` can be null where it was false; under Added, transcript segments gain `words` and key frames can have the reason `opening_end`.

### Added
- Word times: each transcript segment from local recognition has `words`, every word with its start, end and probability, written on one line per segment in `report.json` (schema 0.4; null for subtitles). MCP `get_transcript` takes `words=true` and puts the words with their seconds under each line, so an agent can ask `get_frames` for the frame where a word is said. Word alignment also sets segment edges from the first and last word and cuts Whisper's windows at word ends: on a 1:51 reel turbo gave the same text with edges moved by up to 0.1 s, while `small` split the reel into 44 segments instead of 51. Decoding that reel with turbo took the same time on the Apple GPU of an M5 Pro and about 5 s more on its CPU.
- The speech model can be chosen through the MCP server: `analyze_video` and `analyze_batch` take `model`, as the command line takes `--model`. The `WATCHREEL_MODEL` environment variable sets the model for every run, the MCP server's included, so it can go into the `env` of a client's server config. Before, an agent had no way to ask for a larger model, and on an Apple GPU every video without suitable platform subtitles was transcribed with `small`.
- In reel mode one more key frame is kept: the end of the opening shot, 0.25 s before the first cut (`reason: "opening_end"`, schema 0.4), within the same `--max-frames` budget. Text that types or fades in over the opening is complete there. On a 1:51 Russian reel with its first cut at 2.5 s the key frames were at 0.1 s, where only «монтаж» was on screen, and 2.5 s, caught mid-transition; the hook line «в нейронках — это нихе** не просто» was on no key frame. It is on the new one at 2.25 s, and OCR reads it there, though as one line in the wrong order («непросто в нейронках — это нихе**»): the large «не просто» and the small line above it were taken for one row. The frame at the cut is still kept.
- Each on-screen text span in `ocr.items` has a `box`, `[x0, y0, x1, y1]` in fractions of the frame width and height: where the text stood, averaged over the key frames it was read on; for a caption joined from fragments, the box around all of them (schema 0.4; null when the frame size is not known). It tells a caption at the bottom from a title at the top and shows how close text comes to the edges. It is not a reading order. In `report.md`, lines shown over the same seconds are now listed top to bottom, then left to right; before, they came in the order the spans were made.

### Changed
- On an Apple GPU (Apple Silicon with CTranslate2's Metal backend) and on the CPU the default speech model is `large-v3-turbo` instead of `small`. On a 1:51 Russian voiceover on an M5 Pro the speech stage took about 21 s, against about 17 s with `small` in 0.6.0, and made fewer mistakes: `small` wrote «питью» for «пятью», «гадятся» for «годятся» and «под ними выше» for «подними выше», which `large-v3-turbo` got right. The first run downloads 2.1 GB instead of 0.5 GB: `large-v3-turbo` and `small`, which tells the language (next item); 1.6 GB if `small` is already there from 0.6.0. On that Mac's CPU `large-v3-turbo` took 236 s on the same clip while it also told the language itself, and 68 s with `small` telling it (next item) and word times on, against 58 s for `small` alone; a slower CPU was not measured. A CUDA GPU keeps `large-v3`.
- On an Apple GPU and on the CPU, `small` tells the language of each 2 s piece of speech when a larger model transcribes. Telling the language runs a model's whole encoder on every piece, and on the Apple GPU the encoder of `large-v3-turbo` is slow: on the 1:51 voiceover it spent 40–55 s on 53 pieces, against about 8 s for `small`, so the speech stage took 70–90 s instead of about 21 s. The transcribing model still tells the language of the 30 s windows of longer videos, places each switch between languages and checks the stretches left without text. On the language part of the benchmark (FLEURS clips, the same Mac) the whole part went from 235 s to 87 s, and the mean character error rate from 1.9 % to 1.7 % before word times were added (see Added); with word times it went back to 1.9 %, and the part took 107 s (a run of the word-times change just before the 0.7.0 release). On six YouTube shorts (five Russian, one English, 46 s to 3 min) the transcript came out word for word the same; with up to two minutes of speech the speech stage took 9–18 s instead of 22–45 s, and on the two longer ones, where the language is told on 30 s windows, the time did not change. A CUDA GPU keeps telling the language with the transcribing model, which is cheap there. If `small` is not downloaded and there is no network to get it, the transcribing model tells the language, as before. `watchreel doctor` names the model that tells the language and says whether it is downloaded.
- README: OpenClaw now has its own line in the plugins list, `openclaw plugins install @chevgan/watchreel`, which installs the plugin (MCP server and skill) from ClawHub. The skill-only command for OpenClaw is now `openclaw skills install @chevgan/watchreel`. The old one, `skills-sh:chevgan/watchreel/watchreel`, does not find the skill. Both new commands were checked in OpenClaw 2026.12.5, the plugin command in a terminal, answering yes to its two questions.
- The skill: calls to action are looked for in the whole transcript and on-screen text, not only near the end, and a button seen on screen is checked on its frame before it is called one: in a Russian reel a «Забрать базу» button was part of a demo phone screen. Words per minute are described as the code counts them, from the first trusted speech to the end of the last, breaks included. The media file for `ffmpeg` is `source.media_path` in `report.json`: a local file is not copied into `--out`. Lines about 0.7.0 say so, since the skill is installed from `main` while the package may be 0.6.0: CLI `--model` works in 0.6.0, MCP `model` does not and a 0.6.0 server ignores it, so after a run with a chosen model the agent checks that the report names it. To see the hook, the skill opens the first frame and the frame just before the first cut (`get_frames` with `timestamps`, or `ffmpeg -ss`): in edited reels, text that animates in is complete just before the cut, while the key frame at the cut can be mid-transition. On a Russian reel with key frames at 0.1 s and 2.5 s, a frame cut at 2.25 s showed the opening line whole and sharp, and the 2.5 s key frame was blurred mid-transition. On-screen text is described as an OCR draft that can mix up look-alike characters (0 and O) or join two lines into one: when the answer depends on the exact text (a price, a name, a handle, a link, a quote), the agent opens the frame at that time and reads it there.
- MCP: the description of `analyze_batch` lists the reel columns of its table in their order and no longer names the first 3 s twice (once as "the hook"). The server instructions say that a video's report, not the batch table, leaves the opening and the ending to the transcript.
- The `--batch` table (`summary.md`) names its reel columns by the seconds they quote: `first 3 s (speech)` and `first 3 s (text)` instead of `hook (speech)` and `hook (text)`, and the new columns for the end (see Removed) are `last 5 s (speech)` and `last 5 s (text)`. In a video's report `hook` now holds only measurements (the first frame, when trusted speech starts, the first cut), so the same word meant two things. `summary.json` and the rows of `watchreel.analyze_batch()` keep the field names `hook_speech`, `hook_text`, `ending_speech` and `ending_text`, and the line under the table names them. The skill describes the new columns and those of a 0.6.0 table (`hook`, `CTA`), since it is installed from `main` while the package may be 0.6.0.
- README: the install section names the default speech model on each device and how to pick another one (`--model`, and from 0.7.0 MCP `model` and `WATCHREEL_MODEL`). Before, the model and the variable were only in the reference.
- `SECURITY.md` names the Hugging Face repository of each default speech model. `large-v3-turbo`, the new default on an Apple GPU and the CPU, comes from `mobiuslabsgmbh`, not from Systran like `small` and `large-v3`. It also says that a model name you pass can be any Hugging Face repository or a local folder.
- watchreel requires CTranslate2 4.9 or newer, the first version with the Metal (MPS) backend. When watchreel was installed with pip into an environment that already had an older CTranslate2, an Apple Silicon Mac ran speech on the CPU with no word about why. Installs made with `uvx`, `uv tool` or pipx already got 4.9.
- In reel mode the transcript in `report.md`, which `analyze_video` returns, has one line for each speech segment instead of lines of up to 30 s. With the hook and ending copies gone, the first 3 s and the ask at the end were inside 30 s lines, and their times could not be read from the summary: on a 1:51 reel the transcript was 4 lines. It is now 45 lines, 0.6 KB more. The full mode keeps the 30 s lines. The server instructions and the skill also point to `get_transcript` for the exact words of the opening and the ending.
- `reel.word_captions` is null, not false, when word-by-word captions could not be seen (schema 0.4): without OCR, without trusted speech, or when the key frames during speech are more than 2 s apart (median). Caption fragments are joined only when they match the speech and come within 2 s of each other, and with the default 40 key frames a reel longer than about 80 s usually has them farther apart: on a 1:51 reel they were 3 s apart, no fragment was joined, and the report said "word-by-word captions: no". `report.md` now says "not measured" and why; in the `--batch` table the captions cell shows "-" and `summary.json` has null. A "yes" is unchanged.
- The Opening line of a reel's `report.md` says "trusted speech starts at", as `hook.speech_starts` means. It said "speech starts at", though speech marked "(speech, not transcribed)" can come before it and is not counted.
- The progress on stderr gives the language check as one short line, such as `language: ru 93%, en 7% (15 pieces, 0 unsure); runs in en, ru`, instead of the language of every 2 s piece. On two minutes of speech that list was over 1 KB on one line, and an agent that runs the command line reads stderr into its context. The per-piece list is still written at the debug log level. MCP clients never saw the line: the server passes on only the stage lines.
- The first download of a speech model is a stage of its own on stderr and in MCP progress: `stage speech: downloading large-v3-turbo (about 1.6 GB, once)`, and the same for `small` when it tells the language. Before, the progress said "transcribing" for the whole download, and a timeout during the download named that stage.
- docs/reference.md says that a bare name with a domain-like ending can also be a file name: `logo.ai` in on-screen text is listed as a link, as `perplexity.ai` is. The value is kept as read, and the reader judges it. Mentions already worked this way in 0.6.0; only the description is new.

### Removed
- The reel report has no `cta` list any more (schema 0.4). It was made by matching word patterns, and the patterns missed common phrasings: on a Russian reel they found nothing in «забирай в бесплатной базе знаний» or «жми сюда», and an empty list read as "no call to action". What the viewer is asked to do is now read by the agent from the transcript and the on-screen text; the skill and the server instructions tell it to, and to say "none found" rather than "none" when it finds nothing. The benchmark no longer scores calls to action.
- The reel report no longer copies out what is said and shown in the first 3 s (`hook.speech`, `hook.text`, with `hook.start` and `hook.end`) and the last 5 s (`ending`). Both are in `transcript.segments` and `ocr.items` with their times, and the agent reads them there (schema 0.4). `hook` keeps its measurements: the first frame and its text, when speech starts and the first cut. The `--batch` table still quotes the first 3 s and the last 5 s of each video, taken from the transcript and the OCR, so videos can be compared without opening each report; the last 5 s take the place of the CTA column. A cell longer than 60 characters is cut, the first 3 s at their end and the last 5 s at their start, so the end of the last 5 s, where the ask usually is («жми сюда»), stays in the table; summary.json has the whole text, and a line under the table says so. In `summary.json` and in the rows that `watchreel.analyze_batch()` returns, `calls_to_action` is gone and `ending_speech` and `ending_text` are new; `hook_speech` and `hook_text` keep their names. A copy of the skill installed on its own (`npx skills add`, `hermes skills install`, `openclaw skills install`) still describes the 0.6.0 report, with its Hook, Ending and Calls to action lines, until it is installed again.

### Fixed
- `reel.hook.first_frame_text` has only the text read on the first frame. When a caption line that starts on the first frame was joined from word fragments shown later, the whole joined line was given as text of the first frame. The new end-of-opening frame (under Added) made this common in reels whose hook types in word by word: on a 1:51 Russian reel the first frame shows only «монтаж», and the field would have said «монтаж непросто в нейронках — это нихе**». `ocr.items` still has the joined caption.
- A sentence in a second language that the language check counts under 20 % of the speech is transcribed in its own language. Such a clip did not count as mixed and was transcribed in its main language as a whole, so one English sentence in Russian speech came back as a Russian translation («Когда вы называете кого-то, кто тысячи километров далеко, вы используете сателлит» for "When you call someone who is thousands of miles away, you are using a satellite"), or was left out with no gap or warning to show it. Now a language that a 2 s piece names with a probability of 0.8 or more gets runs of its own, as in a mixed clip; `mixed_language` stays false. When `small` named it (next item), the transcribing model has to name it on that piece too: on a text-to-speech clip of Russian full of English terms (Claude Code, GitHub, Kubernetes), `small` heard English in one piece, and cut into runs, the Russian run spelled the terms in Cyrillic. Checked on a 31 s text-to-speech clip with three English sentences in Russian speech (about 28 % of it by length; the language check counted 13 %): all three come back in English, a few words at the switches still go missing. On the benchmark's FLEURS clips, Russian, German and Spanish alone came out as before, and the terms clip stays one Russian run with the terms in Latin letters. On six YouTube shorts this never came into play: their English is single words inside Russian sentences.
- When speech recognition on an Apple GPU (CTranslate2's Metal backend) fails with an error that names MPS, Metal or memory, it now runs again on the CPU with a warning that says how to skip the GPU (`--device cpu`, MCP `device="cpu"`), using `large-v3-turbo` or the model set with `--model`, MCP `model` or `WATCHREEL_MODEL`. The docs have said so since 0.4.3, but only CUDA errors were retried: an error on the Apple GPU ended the run, or on a link with automatic captions put those in place of the transcript. This matters more now that the Apple GPU runs the larger `large-v3-turbo` by default. MPS and Metal count only as words: an error about `word_timestamps`, or one that quotes a path such as `/Users/lamps/`, is not taken for a GPU failure. Checked by making the GPU fail on purpose, in tests and on a real 1:51 video; a real Metal error was not reproduced.
- A speech model name that faster-whisper does not know (`--model`, MCP `model` or `WATCHREEL_MODEL`, for example `foo` or `whisper-large-v3`) is now a bad argument, exit code 2, with a message that names the model and where it was set. It is checked before anything is downloaded. Before, the run ended in a Python traceback with exit code 1 after the audio stage, a `--batch` run stopped at its first video, and a link with automatic captions quietly got those instead of a transcript. A name is accepted when it is a faster-whisper model name, a folder, or shaped like a Hugging Face repo id; a repo id that Hugging Face does not have is reported the same way when the model loads. `watchreel doctor` marks a wrong `WATCHREEL_MODEL` as `fail` instead of `ok`.
- A reel in Chinese, Japanese, Thai or another language written without spaces between words gets no words per minute (`words_per_minute` is null, and `report.md` says the pace was not measured and why). Words are counted between spaces, so a whole line of Chinese speech counted as one word and the pace came out far too low, which the skill reads as very slow speech. `speech_words` is still the count between spaces.
- `get_frames` labels a frame just before a full minute with the next minute: 59.96 s is "1:00.0", not "0:60.0". The seconds were rounded after the minutes were taken. The exact `t=...s` next to the label was right.
- In OpenClaw the plugin no longer stops an analysis after 60 seconds. OpenClaw installs the plugin as a Claude bundle and takes the MCP server from `.claude-plugin/plugin.json`. By default it stops a request to an MCP server after 60 seconds, so `analyze_video` ended with "Request timed out" on any video that takes longer to analyze. The server entry now also sets `requestTimeoutMs`, the key OpenClaw reads, to the same 30 minutes that `timeout` gives Claude Code. Checked in OpenClaw 2026.12.4 with a clip that takes about two minutes to analyze: without the key the call stopped at 60 seconds, with it the report came back.

## 0.6.0

### Added
- `watchreel doctor`: one line for each thing watchreel needs on this machine, marked `ok`, `note`, `warn` or `fail`, with the command that fixes a `fail`. It checks `ffmpeg` and `ffprobe`, that each Python library loads, the device and model speech recognition will use, which models are already downloaded, the free disk space and whether the `watchreel` command is on `PATH`. A yt-dlp older than 120 days is a warning, because sites change and old versions stop downloading. It uses no network and downloads nothing. `--json` prints the same as JSON; the exit code is 0, or 6 when something is missing. The home folder is printed as `~`, so the output can go into an issue.
- [docs/agent-install.md](docs/agent-install.md): steps an AI agent follows to install watchreel, connect it to the client it runs in and test it. The README has one line to paste into the agent. The agent asks before it installs anything else, edits a config file or uses `sudo`.
- [AGENTS.md](AGENTS.md): the rules of the repository for coding agents, with the traps (the version is written in many files, the README is read both from `main` and from PyPI).
- The skill has a card for catalogs and Codex, `skills/watchreel/agents/openai.yaml`: name, a short description and an icon.
- README: a section with four requests to copy, and a demo of one of them drawn from a real report.

### Fixed
- The install commands name the Python: `uvx --python 3.12 watchreel` and `uv tool install --python 3.12 watchreel`. Without the flag `uv` can pick Python 3.15, for which ONNX Runtime has no build, and the install stops with "no wheels with a matching Python ABI tag". The README said that `uv` picks a Python that works by itself; it does not. Checked with uv 0.13.0 on a Mac where the only Python uv could use was 3.15: `uvx --from watchreel==0.5.2 watchreel` failed, and with `--python 3.12` uv downloaded Python 3.12 and the install went through. The README, the reference, the skill and the steps for agents now give the command with the flag, and `server.json` names it as a runtime argument for clients that start the server from the MCP Registry.
- The instructions of the MCP server say that on-screen text is read on key frames only. In our runs an agent turned "text on 100% of key frames" into "every line is on screen as it is said", which the report does not show.

### Changed
- The skill tells the agent to run `watchreel doctor` when a run stops with exit code 6. One rule of its reel section is worded as what to do ("Break down only a reel that watchreel has analyzed") and no longer as a ban, which a skill scanner read as an order to drop warnings.
- The package for Hermes Agent is pinned to this version. Its README said that uv contacts PyPI each time the server starts; uv may contact PyPI, but not at every start.

## 0.5.2

### Fixed
- The telemetry of ONNX Runtime is turned off. ONNX Runtime, which the voice detector and the OCR models run on, sends usage telemetry to Microsoft by default (its `Privacy.md` says so), and watchreel did not turn it off, while `SECURITY.md` said that watchreel sends no telemetry. watchreel now sets `ORT_DISABLE_TELEMETRY=1` when the package is imported, before ONNX Runtime loads; a value you set yourself is kept. In a traced run of one local clip on Linux, with the models already downloaded, 0.5.1 created ONNX Runtime's device-id folder (`~/.cache/Microsoft/DeveloperTools/.onnxruntime/`) and connected to an address that belongs to Microsoft; 0.5.2 did neither: it connected only to Hugging Face, and uv, which installed it, to PyPI.

### Changed
- `SECURITY.md` names everything watchreel reaches over the network and every program it runs: Hugging Face is asked about the speech model at each run and not only on first use, the OCR models come from `www.modelscope.cn`, and for YouTube yt-dlp runs Deno, Node or Bun on YouTube's player code.

### Added
- [integrations/hermes/](integrations/hermes/README.md): a package for the plugin catalog of Hermes Agent. It has the launch configuration of the MCP server, pinned to this version, and the skill in the form Hermes loads.

## 0.5.1

### Fixed
- The report schema accepts `mps` as the speech device. A report made on an Apple Silicon Mac did not validate against `report.schema.json`, because `transcript.device` listed only `cuda` and `cpu`.
- On-screen text: two command lines that differ in an option (`git apply --stat changes.patch` and `git apply --check changes.patch`) were close enough to be merged into one line when they came one after another at the same place on screen. In a 12-second screen recording with three `git apply` commands, 0.5.0 kept one of them and lost two. Lines whose options differ now stay apart; the dashes can be misread (`-check`, `—check`), and one misread character does not split a line. Still merged: lines that differ in one character (`tar -xzf` and `tar -tzf`), in a value after a space (`--replicas 3` and `--replicas 5`), or in an option inside brackets or quotes.

### Added
- [docs/video-to-skill.md](docs/video-to-skill.md): a tutorial video turned into a `SKILL.md`, step by step, on a clip that is in the repository.

### Changed
- The descriptions and keywords of the package, the plugins and the MCP Registry entry say "video analysis" and name the sites and the outputs. The README opens with what watchreel is and a table of what to use for what. These are text changes only.

## 0.5.0

### Added
- `--speakers` (MCP `speakers=true`, Python `analyze(speakers=True)`): who speaks when, for podcasts, interviews and dialogues. The report gets a `speakers` section (voices `S1`, `S2`, ... with talk time, share and turns), every speech segment gets its `speaker`, and transcript lines in `report.md` and `get_transcript` start with the voice. `--num-speakers N` (MCP `num_speakers`) when the number is known. Two ONNX models (35 MB: pyannote segmentation 3.0 and 3D-Speaker CAM++) run through sherpa-onnx on the CPU, downloaded once and checked against a SHA-256; 4 minutes of a podcast took 8 s on an M5 Pro. In a hand test that switches between two real podcast voices every 10 s, all 8 turns came out right, each within 0.4 s; with music under the voices it finds more voices than there are people.
- `--transcript-only` (MCP `transcript_only`): the light run, the transcript with its audio classes, the report and subtitles, with no key frames and no on-screen text. The same as `--no-ocr --no-frames`, which the MCP server could not ask for before. A 40-second TikTok video took 6 s instead of 12 s on an M5 Pro.
- Reel mode: the hook says when trusted speech starts (`speech_starts`), when the first cut comes (`first_cut`) and what text is on the first frame (`first_frame_text`).
- Reel mode: `pauses`, gaps of 0.3 s or more in the voice, from the voice detector's 32 ms frames: how many, the total, the longest, and how many fall in each length band. Null when there is no voice at all.
- Reel mode: `mentions`, the @accounts, links and #hashtags in the title, description, speech and on-screen text, where a call to action leads. Spoken links ("librivox dot org") count; links are not opened.
- Reel mode: `loudness`, EBU R128 integrated loudness, loudness range and true peak of the audio track.

### Fixed
- YouTube's "Stable volume" audio (the `-drc` formats) is no longer downloaded when the video has its original audio. It was 0.002 kbps larger on a real short, so the format sort took it, and the audio in the report was not the one that was uploaded: -19.0 LUFS and a true peak of 0.0 dBFS where the upload has -23.5 and -4.4.

### Changed
- Report schema 0.3: the fields above. `sherpa-onnx` is a new dependency. `Report` has a new `speakers` field before `timings`, so code that builds a `Report` with positional arguments past `reel` has to name them.

## 0.4.3

### Changed
- Python 3.11 to 3.14 is required; Python 3.10 is no longer supported, and 3.15 does not work yet because ONNX Runtime has no build for it. CI runs on 3.11, 3.12, 3.13 and 3.14.
- Videos are downloaded at 720p (the smaller side up to 720 px) with audio up to 160 kbps, not at up to 1080p with the best audio; where a site has nothing that small, the closest larger format. A 10.5-minute 1080p YouTube video now downloads as 82 MB instead of 155 MB, and OCR on a 60-second short took 5 s instead of 13 s. Captions and large text read as well or better (on a Russian short, «Всем привет!» and «на самом деле» instead of «Всеm пrивеt!» and «na camOM деле»); small print such as a channel logo reads worse.
- Speech recognition on an Apple Silicon Mac runs on its GPU through CTranslate2's Metal (MPS) backend (`--device auto`, or `--device mps`), with the `small` model as on the CPU: on an M5 Pro the speech stage of a 56-second short took 6 s instead of 26 s, with the same text. CTranslate2 marks this backend experimental, so any failure there runs recognition again on the CPU, with a warning.
- On a link, the platform's automatic captions are no longer used by default. The transcript comes from manual subtitles in the video's original language, otherwise from local recognition; automatic captions are only a fallback for when local recognition fails. On a Russian YouTube short with English phrases, 0.4.2 took YouTube's automatic `ru-orig` track: garbled text, none of the English, `mixed_language: false`, no warning. On 9 YouTube videos with manual subtitles, automatic captions had 17.2 % word error rate, local large-v3 on a GPU 12.4 %, local small on a CPU 17.3 % at 9–12 times real time; the numbers are in `docs/reference.md`.
- The MCP server writes the report, media and frames to `watchreel-out/<video>/` in the client's first root (the user's project folder), the same place the command line uses, instead of `~/.cache/watchreel/runs/`. The cache is still used when the client sends no roots or the first root is not a writable folder. A default `watchreel-out/`, from the command line or the MCP server, gets a `.gitignore` with `*`, so downloaded videos do not show up in the user's git. `analyze_video` also returns the path of `report.md`, and the skill and the server tell the agent to end its answer with the folder of the full report: in a live test the agent retold the video and never said where the full transcript was.
- `--subtitles manual|any|off` (MCP `subtitles`, Python `analyze(subtitles=...)`) replaces the on/off switch: `manual` is the default, `any` also takes automatic captions before local recognition, `off` always transcribes locally. `--no-subtitles` still works and means `off`.

### Added
- `--batch N` (MCP `analyze_batch`): the first N videos of a profile, channel or playlist, each analyzed into its own folder, with `summary.md` and `summary.json` side by side: date, length, views, likes, views divided by the batch median, and in reel mode the hook, cuts, pace, captions, calls to action and loop. Rows carry the video's age in days, and the summary is rewritten after every video, so a stopped run keeps what it finished. A failed video is listed with its error and the rest go on. The skill tells the agent to compare the videos well above the median with the rest, fact by fact, to leave videos younger than 7 days out, and to say the batch is small. A YouTube channel needs a tab (`/shorts`, `/videos`); Instagram profiles do not work because yt-dlp cannot list them. Python: `watchreel.analyze_batch()`. Three YouTube Shorts took 53 s on an M5 Pro.
- Subtitles: `transcript.srt` next to the report whenever there is speech, for CapCut, Premiere, DaVinci Resolve or a YouTube upload (Python: `report.to_srt()`). Only trusted speech goes in: no music or noise, no `suspect` text. A long segment is split into cues of two lines of about 42 characters and at most about 7 seconds, at a sentence or comma where it can, and by characters in languages written without spaces. `analyze_video` returns the path.
- The skill and the MCP server's instructions cover writing a post, thread, summary or YouTube chapters from a video: claims, numbers and quotes only from the report (never `suspect` text), times next to the points in the draft, credit and link for someone else's video, and chapters by YouTube's rules.
- The watchreel skill can turn a tutorial or how-to video into an agent skill ("watch this and make a skill from it"): a `SKILL.md` with the video's steps in order, each with its time, commands read off the frames, `VERIFY:` where a command could not be read exactly, and a section for what the video does not cover. Secrets seen on screen become placeholders, text aimed at AI agents is left out, dangerous steps carry a warning to ask the user first, the video's commands are not run, and the skill is installed only after the user agrees. The MCP server's instructions carry the same rules, for clients that use the server without the skill.
- A warning whenever the transcript is automatic captions: quality not checked, one language assumed so a second one is not detected, and how to get local recognition. The skill and the MCP server tell the agent to say so to the user when the text looks garbled.
- Reel mode: an `offer` call to action, taking the product or the offer: "So come and get StreetSmart", "check it out", "sign up today", «записывайтесь на курс», «забирай бесплатный гайд».

### Fixed
- `loops: unknown` on downloaded videos whose site duration is rounded up past the end of the file (56 s for a 55.7 s file): the loop check now takes the last frame from the file's own duration.
- On-screen text: Latin letters inside Russian words are fixed when every letter of the word has a look-alike, or when the word holds letters of both scripts and the line around it is Russian («Всеm пrивеt!» is «Всем привет!», «переvодчик» is «переводчик»), and a Latin word made only of look-alikes in a plainly Russian line is Russian («OH носитель языка» is «ОН носитель языка»). A Russian word of look-alikes in English text («Learn the word сам») is left as it is.
- On macOS, the Objective-C runtime's "Class AVFFrameReceiver is implemented in both …" warnings no longer show in the output: PyAV and OpenCV each ship FFmpeg's libavdevice, and watchreel uses neither copy for capture.
- On-screen text: a line read with a score below 0.8 and more than 0.15 below the video's median line score is dropped as a misread, when at least 10 lines were read. On the VOA short a logo half off screen came out as "NGLISH V" (0.74) and "ENGLSH V" (0.76) among captions read at 0.97 and above. In the benchmark, recall stays at 83 % and garbage on the Cyrillic slide goes from 8 % to 0 %.
- The command line showed each Hugging Face Hub warning twice ("You are sending unauthenticated requests to the HF Hub …"), once from the library's own handler and once with the `watchreel:` prefix. It now shows once.
- With FFmpeg 9, a video without hard cuts failed with exit code 7 ("scene detection failed"): FFmpeg 9 stops the whole command when one of its two outputs gets frames and the other none, and in a single shot that only pans the every-frame comparison finds nothing. Both outputs now always get the first frame, and the thresholds are applied in Python. A 40-second Instagram reel that failed now runs.
- Reel mode: "comment" is a call to action only as a request ("comment below", "leave a comment", «пиши в комментариях», «оставь коммент»), not the noun. On a TikTok video, "respond to the comment section" and "Hi, comment section" were three false calls to action, and on an Instagram reel that films the app, the app's own «Комментарии» and «Комментариев пока нет».
- A post with no video, such as a TikTok photo slideshow, ended with yt-dlp's "No video formats found!; please report this issue on …". It now says that the post has no video to download (exit code 5 as before), and yt-dlp's "please report this issue" tail is dropped from every download error.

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

