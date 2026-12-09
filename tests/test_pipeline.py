"""End-to-end runs on synthetic media generated with ffmpeg.

The speech tests use the small `tiny` Whisper model on CPU (downloaded once
into the Hugging Face cache). Their point is the honesty claim: on silence,
a pure tone or noise the report must not contain trusted speech.
"""

import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import pytest

from watchreel import Report, analyze
from watchreel.cli import main
from watchreel.segments import RawSegment
from watchreel.subtitles import TrackChoice

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

SCHEMA = json.loads(files("watchreel").joinpath("schema/report.schema.json").read_text(encoding="utf-8"))


def test_transcript_schema_accepts_all_speech_backends():
    from watchreel.speech import DEFAULT_MODELS

    device_schema = SCHEMA["properties"]["transcript"]["properties"]["device"]
    for device in (*DEFAULT_MODELS, None):
        jsonschema.validate(device, device_schema)


def make_video(path: Path, audio_src: str | None, seconds: int = 12) -> Path:
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=320x240:d={seconds}:r=25"]
    if audio_src:
        cmd += ["-f", "lavfi", "-i", f"{audio_src}:d={seconds}"]
    cmd += ["-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


def validate(report: Report) -> dict:
    data = json.loads(report.to_json())
    jsonschema.validate(data, SCHEMA)
    return data


AUDIO = {
    "silence": ("anullsrc=r=16000:cl=mono", "silence"),
    "tone": ("sine=frequency=440:sample_rate=16000", "music"),
    "chord": ("aevalsrc=0.2*sin(2*PI*261.6*t)+0.2*sin(2*PI*329.6*t)+0.2*sin(2*PI*392*t):s=16000", "music"),
    "noise": ("anoisesrc=color=white:amplitude=0.3:sample_rate=16000", "noise"),
}


@pytest.mark.parametrize("name", list(AUDIO))
def test_no_trusted_speech_on_non_speech_audio(tmp_path, name):
    src, expected_class = AUDIO[name]
    video = make_video(tmp_path / f"{name}.mp4", src)
    report = analyze(str(video), out_dir=tmp_path / "out", device="cpu", model="tiny", ocr=False, max_frames=4)
    data = validate(report)

    assert data["has_speech"] is False
    assert all(s["suspect"] or s["class"] != "speech" for s in data["transcript"]["segments"])
    assert data["audio"]["ratios"][expected_class] >= 0.9
    assert data["transcript"]["source"] == "whisper"
    assert "NO SPEECH DETECTED" in report.to_markdown()


def test_speech_the_recognizer_left_out_is_reported(tmp_path, monkeypatch):
    # The audio sounds like speech all through, the recognizer returns text for the first 4 s only.
    from watchreel import audio, speech
    from watchreel.report import AudioRegion
    from watchreel.segments import RawSegment

    monkeypatch.setattr(audio, "classify", lambda samples, **_: [AudioRegion(0.0, 12.0, "speech", 0.9)])
    monkeypatch.setattr(speech, "transcribe", lambda *a, **k: speech.Result(segments=[RawSegment(0.0, 4.0, "Hello there, friends.", -0.2, 0.05, 1.3)], language="en", model="tiny", device="cpu"))
    video = make_video(tmp_path / "talk.mp4", "sine=frequency=440:sample_rate=16000")
    report = analyze(str(video), out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False)
    data = validate(report)

    assert [(s["start"], s["end"], s["text"], s["class"], s["suspect"]) for s in data["transcript"]["segments"]] == [
        (0.0, 4.0, "Hello there, friends.", "speech", False),
        (4.0, 12.0, "", "speech", False),
    ]
    assert data["warnings"] == ["speech not transcribed at 4.0–12.0 s (8 s in all): the audio there sounds like speech, but the recognizer returned no text for it; the transcript is incomplete"]
    assert "[0:04–0:12] (speech, not transcribed)" in report.to_markdown()


@pytest.mark.parametrize(
    ("language", "mixed", "used", "given", "env", "warned"),
    [
        ("ru", None, "small", None, None, True),  # the default on this machine was light
        ("en", None, "small", None, None, False),  # light models do well in English
        ("en", "ru", "small", None, None, True),  # mostly English, some Russian
        ("ru", None, "large-v3-turbo", None, None, False),
        ("ru", None, "small", "small", None, False),  # the user chose it
        ("ru", None, "small", None, "small", False),  # chosen through WATCHREEL_MODEL
    ],
)
def test_a_light_default_model_outside_english_suggests_a_larger_one(tmp_path, monkeypatch, language, mixed, used, given, env, warned):
    from watchreel import audio, speech
    from watchreel.report import AudioRegion, Language

    languages = [Language(code=language, share=0.7), Language(code=mixed, share=0.3)] if mixed else []

    if env:
        monkeypatch.setenv("WATCHREEL_MODEL", env)
    else:
        monkeypatch.delenv("WATCHREEL_MODEL", raising=False)
    monkeypatch.setattr(audio, "classify", lambda samples, **_: [AudioRegion(0.0, 4.0, "speech", 0.9)])
    monkeypatch.setattr(speech, "transcribe", lambda *a, **k: speech.Result(segments=[RawSegment(0.0, 4.0, "Привет всем.", -0.2, 0.05, 1.3)], language=language, languages=languages, model=used, device="cpu"))
    video = make_video(tmp_path / "talk.mp4", "sine=frequency=440:sample_rate=16000", seconds=4)
    report = analyze(str(video), out_dir=tmp_path / "out", device="cpu", model=given, ocr=False, frames=False)

    hints = [w for w in report.warnings if "--model large-v3-turbo" in w]
    assert len(hints) == warned
    if warned:
        assert hints[0].startswith("the speech was recognized with the light small model") and 'MCP: model="large-v3-turbo"' in hints[0]
        assert "for a more accurate ru transcript" in hints[0] and hints[0].endswith("on a CPU that took about twice the length of the audio in our test")
        assert "--device cpu" not in hints[0]


def test_after_a_gpu_failure_the_rerun_advice_skips_the_gpu(tmp_path, monkeypatch):
    from watchreel import audio, speech
    from watchreel.report import AudioRegion

    monkeypatch.delenv("WATCHREEL_MODEL", raising=False)
    monkeypatch.setattr(audio, "classify", lambda samples, **_: [AudioRegion(0.0, 4.0, "speech", 0.9)])
    monkeypatch.setattr(speech, "resolve_device", lambda requested: "mps")
    # The Apple GPU failed and speech.transcribe fell back to the CPU's light model.
    monkeypatch.setattr(speech, "transcribe", lambda *a, **k: speech.Result(segments=[RawSegment(0.0, 4.0, "Привет всем.", -0.2, 0.05, 1.3)], language="ru", model="small", device="cpu"))
    video = make_video(tmp_path / "talk.mp4", "sine=frequency=440:sample_rate=16000", seconds=4)
    report = analyze(str(video), out_dir=tmp_path / "out", ocr=False, frames=False)
    hint = next(w for w in report.warnings if "--model large-v3-turbo" in w)
    assert "--model large-v3-turbo --device cpu" in hint and 'model="large-v3-turbo", device="cpu"' in hint


def test_a_short_phrase_the_recognizer_left_out_is_reported(tmp_path, monkeypatch):
    # Speech all through by the classifier; the voice detector hears a phrase at 5.0-6.2 s with no text over it.
    from watchreel import audio, speech
    from watchreel.report import AudioRegion
    from watchreel.segments import RawSegment

    monkeypatch.setattr(audio, "classify", lambda samples, **_: [AudioRegion(0.0, 12.0, "speech", 0.9)])
    segs = [RawSegment(0.0, 4.9, "Hello there, friends.", -0.2, 0.05, 1.3), RawSegment(6.3, 12.0, "And goodbye.", -0.2, 0.05, 1.3)]
    phrases = [(0.1, 4.8), (5.0, 6.2), (6.3, 11.9)]
    monkeypatch.setattr(speech, "transcribe", lambda *a, **k: speech.Result(segments=segs, language="en", model="tiny", device="cpu", phrases=phrases))
    video = make_video(tmp_path / "talk.mp4", "sine=frequency=440:sample_rate=16000")
    report = analyze(str(video), out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False)
    data = validate(report)

    assert [(s["start"], s["end"], s["text"]) for s in data["transcript"]["segments"]] == [(0.0, 4.9, "Hello there, friends."), (5.0, 6.2, ""), (6.3, 12.0, "And goodbye.")]
    assert data["warnings"][0].startswith("speech not transcribed at 5.0–6.2 s")
    assert "[0:05–0:06] (speech, not transcribed)" in report.to_markdown()


def test_video_without_audio(tmp_path):
    video = make_video(tmp_path / "mute.mp4", None, seconds=3)
    report = analyze(str(video), out_dir=tmp_path / "out", ocr=False, max_frames=3)
    data = validate(report)
    assert data["audio"]["has_audio"] is False
    assert data["transcript"]["source"] == "none"
    assert data["has_speech"] is False
    assert len(data["frames"]["items"]) == 3
    assert all(Path(f["path"]).is_file() for f in data["frames"]["items"])
    assert data["metadata"]["platform"] == "local"
    assert data["metadata"]["width"] == 320 and abs(data["metadata"]["duration"] - 3) < 0.1


def test_cli_writes_report_files(tmp_path, capsys):
    video = make_video(tmp_path / "mute.mp4", None, seconds=2)
    out = tmp_path / "out"
    assert main([str(video), "--out", str(out), "--no-ocr", "--format", "md", "-q"]) == 0
    assert capsys.readouterr().out.startswith("# ")
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == "0.4"
    assert (out / "report.md").is_file()


def test_cli_default_out_keeps_the_video_out_of_git(tmp_path, monkeypatch):
    video = make_video(tmp_path / "mute.mp4", None, seconds=2)
    monkeypatch.chdir(tmp_path)
    assert main([str(video), "--no-frames", "--no-ocr", "-q"]) == 0
    assert (tmp_path / "watchreel-out" / ".gitignore").read_text().splitlines()[-1] == "*"
    assert len(list((tmp_path / "watchreel-out").glob("mute-*/report.json"))) == 1


def test_cli_no_frames_still_reads_text(tmp_path, capsys):
    video = make_video(tmp_path / "mute.mp4", None, seconds=2)
    assert main([str(video), "--out", str(tmp_path / "o"), "--no-frames", "--no-ocr", "-q"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["frames"]["items"] == []
    assert not (tmp_path / "o" / "frames").exists()


def test_cli_missing_file_exit_code(tmp_path, capsys):
    assert main([str(tmp_path / "nope.mp4"), "--out", str(tmp_path / "o")]) == 3
    assert "no such file" in capsys.readouterr().err


def test_cli_bad_arguments_exit_code():
    with pytest.raises(SystemExit) as exc:
        main(["x.mp4", "--format", "xml"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("args", "policy"),
    [([], "manual"), (["--subtitles", "any"], "any"), (["--subtitles", "off"], "off"), (["--no-subtitles"], "off")],
)
def test_cli_subtitles_policy(tmp_path, monkeypatch, args, policy):
    from watchreel import cli

    seen = {}

    def fake_analyze(source, **kw):
        seen.update(kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "analyze", fake_analyze)
    assert main(["x.mp4", "--out", str(tmp_path), *args]) == 130
    assert seen["subtitles"] == policy


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"watchreel {version('watchreel')}"


def test_cli_shows_a_hub_warning_once():
    # huggingface_hub adds its own stderr handler when its logging module loads
    # (lazily, after watchreel set up logging) and also propagates to the root logger.
    code = (
        "from watchreel.cli import setup_logging\n"
        "setup_logging(quiet=False)\n"
        "from huggingface_hub.utils import logging as hub_logging\n"
        "hub_logging.get_logger('huggingface_hub.utils._http').warning('Warning: set a HF_TOKEN')\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stderr.count("set a HF_TOKEN") == 1


def test_full_mode_has_no_reel_section(tmp_path):
    video = make_video(tmp_path / "mute.mp4", None, seconds=2)
    data = validate(analyze(str(video), out_dir=tmp_path / "out", ocr=False, max_frames=2))
    assert data["reel"] is None


# --- URL sources: a fake download stands in for yt-dlp ----------------------

URL = "https://www.youtube.com/watch?v=xyz"
AUTO = TrackChoice(kind="auto", key="ru-orig", language="ru", ext="json3", url="u")
MANUAL = TrackChoice(kind="manual", key="ru", language="ru", ext="json3", url="u")
CUES = [(0.0, 4.0, "обувь и наелся спасибо стенки iphone")]
LOCAL = [RawSegment(0.0, 4.0, "Как я наелась, спасибо. Thank you.", -0.2, 0.05, 1.3)]


@pytest.fixture
def from_url(tmp_path, monkeypatch):
    """Make analyze() see a URL that yields the given file and subtitle track; returns the calls made."""
    from watchreel import audio, source, speech
    from watchreel.report import AudioRegion

    calls = {"download": [], "transcribe": 0}

    def setup(media: Path, track=None, cues=None, duration=None, transcribe=LOCAL):
        def download(url, out, cookies_file=None, subtitles="manual"):
            calls["download"].append(subtitles)
            info = {"id": "xyz", "title": "t", "extractor_key": "Youtube", "webpage_url": url, "duration": duration}
            return source.Download(media_path=media, info=info, cues=cues, track=track)

        def fake_transcribe(*a, **k):
            calls["transcribe"] += 1
            if isinstance(transcribe, Exception):
                raise transcribe
            return speech.Result(segments=transcribe, language="ru", model="large-v3", device="cpu")

        monkeypatch.setattr(source, "download", download)
        monkeypatch.setattr(audio, "classify", lambda samples, **_: [AudioRegion(0.0, 4.0, "speech", 0.9)])
        monkeypatch.setattr(speech, "transcribe", fake_transcribe)
        return calls

    return setup


def test_default_transcribes_locally_rather_than_use_automatic_captions(tmp_path, from_url):
    calls = from_url(make_video(tmp_path / "v.mp4", "sine=frequency=440:sample_rate=16000", seconds=4), track=AUTO, cues=CUES)
    data = validate(analyze(URL, out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False))
    assert calls == {"download": ["manual"], "transcribe": 1}
    assert data["transcript"]["source"] == "whisper" and data["transcript"]["track"] is None
    assert data["transcript"]["segments"][0]["text"] == LOCAL[0].text
    assert data["warnings"] == []


def test_default_uses_a_manual_track(tmp_path, from_url):
    calls = from_url(make_video(tmp_path / "v.mp4", "sine=frequency=440:sample_rate=16000", seconds=4), track=MANUAL, cues=CUES)
    data = validate(analyze(URL, out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False))
    assert calls["transcribe"] == 0
    assert (data["transcript"]["source"], data["transcript"]["track"]) == ("manual_subtitles", "ru")
    assert data["warnings"] == []


def test_automatic_captions_when_local_recognition_fails(tmp_path, from_url):
    video = make_video(tmp_path / "v.mp4", "sine=frequency=440:sample_rate=16000", seconds=4)
    from_url(video, track=AUTO, cues=CUES, transcribe=RuntimeError("could not download model large-v3"))
    report = analyze(URL, out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False)
    data = validate(report)
    assert (data["transcript"]["source"], data["transcript"]["track"]) == ("auto_subtitles", "ru-orig")
    assert data["transcript"]["segments"][0]["text"] == CUES[0][2]
    failed, auto = data["warnings"]
    assert failed.startswith("local speech recognition failed (could not download model large-v3)")
    assert "automatic captions" in auto and "not checked" in auto and "second language" in auto
    assert "**Warning:** local speech recognition failed" in report.to_markdown()


def test_local_recognition_failure_without_captions_is_an_error(tmp_path, from_url):
    from_url(make_video(tmp_path / "v.mp4", "sine=frequency=440:sample_rate=16000", seconds=4), transcribe=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        analyze(URL, out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False)


def test_any_uses_automatic_captions_and_says_how_to_transcribe_locally(tmp_path, from_url):
    calls = from_url(make_video(tmp_path / "v.mp4", "sine=frequency=440:sample_rate=16000", seconds=4), track=AUTO, cues=CUES)
    data = validate(analyze(URL, out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False, subtitles="any"))
    assert calls == {"download": ["any"], "transcribe": 0}
    assert data["transcript"]["source"] == "auto_subtitles"
    [warning] = data["warnings"]
    assert "automatic captions (track ru-orig)" in warning and "--subtitles manual" in warning and 'subtitles="manual"' in warning


def test_off_never_uses_subtitles(tmp_path, from_url):
    calls = from_url(make_video(tmp_path / "v.mp4", "sine=frequency=440:sample_rate=16000", seconds=4), track=MANUAL, cues=CUES)
    data = validate(analyze(URL, out_dir=tmp_path / "out", device="cpu", ocr=False, frames=False, subtitles="off"))
    assert calls == {"download": ["off"], "transcribe": 1}
    assert data["transcript"]["source"] == "whisper"


def test_bad_subtitles_policy_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="subtitles"):
        analyze(str(tmp_path / "x.mp4"), subtitles=True)


def test_loop_is_checked_on_the_file_not_the_sites_rounded_duration(tmp_path, from_url):
    # The site says 6 s; the file is 5.68 s long. A frame at 6 - 0.25 s does not exist.
    video = tmp_path / "reel.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=180x320:d=5.68:r=25", "-pix_fmt", "yuv420p", str(video)], check=True)
    from_url(video, duration=6)
    data = validate(analyze(URL, out_dir=tmp_path / "out", ocr=False, frames=False, mode="reel"))
    assert data["metadata"]["duration"] == 6
    assert data["reel"]["loops"] is not None and data["reel"]["loop_similarity"] is not None


def test_cli_reel_mode(tmp_path, capsys):
    # A cut from a test pattern to plain blue at 3 s: one cut, and the last frame is unlike the first.
    video = tmp_path / "reel.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=180x320:d=3:r=25",
            "-f", "lavfi", "-i", "color=c=blue:s=180x320:d=3:r=25",
            "-filter_complex", "[0][1]concat=n=2:v=1,format=yuv420p", str(video),
        ],
        check=True,
    )
    out = tmp_path / "out"
    assert main([str(video), "--out", str(out), "--mode", "reel", "--no-ocr", "--format", "md", "-q"]) == 0
    md = capsys.readouterr().out
    assert "## Reel" in md and "Cuts:" in md and "first frame: " in md
    # The ending and the calls to action are the reader's to find in the transcript and the OCR.
    assert "Calls to action" not in md and "Ending (" not in md and "Hook (" not in md
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    jsonschema.validate(data, SCHEMA)
    reel = data["reel"]
    assert [round(c) for c in reel["cuts"]] == [3]
    assert reel["loops"] is False and reel["loop_similarity"] < 0.9
    assert reel["hook"]["first_frame"].endswith(".jpg")
    # No audio: no pauses, no loudness.
    assert reel["pauses"] is None and reel["loudness"] is None
    assert reel["hook"]["first_cut"] == reel["cuts"][0] and reel["hook"]["first_frame_text"] is None
    assert "**Loudness:** not measured (no audio)" in md and "first cut at 3.0s" in md
    assert reel["on_screen_text_share"] is None  # OCR was off
    assert reel["words_per_minute"] is None and reel["speech_words"] == 0


def test_cli_transcript_only_is_no_ocr_and_no_frames(tmp_path, monkeypatch):
    from watchreel import cli

    seen = {}

    def fake_analyze(source, **kw):
        seen.update(kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "analyze", fake_analyze)
    assert cli.main(["clip.mp4", "--out", str(tmp_path), "--transcript-only", "-q"]) == 130
    assert seen["ocr"] is False and seen["frames"] is False and seen["mode"] == "full"


def test_cli_transcript_only_with_reel_mode_is_a_bad_argument(tmp_path, capsys):
    assert main(["clip.mp4", "--out", str(tmp_path), "--transcript-only", "--mode", "reel"]) == 2
    assert "one or the other" in capsys.readouterr().err


def test_cli_transcript_only_batch_defaults_to_full_mode(tmp_path, monkeypatch):
    from watchreel import cli

    seen = {}

    def fake_batch(source, out_dir, **kw):
        seen.update(kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "analyze_batch", fake_batch)
    assert cli.main(["https://example.com/@user", "--out", str(tmp_path), "--batch", "3", "--transcript-only", "-q"]) == 130
    assert seen["mode"] == "full" and seen["ocr"] is False and seen["frames"] is False
