"""End-to-end runs on synthetic media generated with ffmpeg.

The speech tests use the small `tiny` Whisper model on CPU (downloaded once
into the Hugging Face cache). Their point is the honesty claim: on silence,
a pure tone or noise the report must not contain trusted speech.
"""

import json
import shutil
import subprocess
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import pytest

from watchreel import Report, analyze
from watchreel.cli import main

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

SCHEMA = json.loads(files("watchreel").joinpath("schema/report.schema.json").read_text(encoding="utf-8"))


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

    monkeypatch.setattr(audio, "classify", lambda samples: [AudioRegion(0.0, 12.0, "speech", 0.9)])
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


def test_a_short_phrase_the_recognizer_left_out_is_reported(tmp_path, monkeypatch):
    # Speech all through by the classifier; the voice detector hears a phrase at 5.0-6.2 s with no text over it.
    from watchreel import audio, speech
    from watchreel.report import AudioRegion
    from watchreel.segments import RawSegment

    monkeypatch.setattr(audio, "classify", lambda samples: [AudioRegion(0.0, 12.0, "speech", 0.9)])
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
    assert data["schema_version"] == "0.2"
    assert (out / "report.md").is_file()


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


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"watchreel {version('watchreel')}"


def test_full_mode_has_no_reel_section(tmp_path):
    video = make_video(tmp_path / "mute.mp4", None, seconds=2)
    data = validate(analyze(str(video), out_dir=tmp_path / "out", ocr=False, max_frames=2))
    assert data["reel"] is None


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
    assert "## Reel" in md and "Cuts:" in md
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    jsonschema.validate(data, SCHEMA)
    reel = data["reel"]
    assert [round(c) for c in reel["cuts"]] == [3]
    assert reel["loops"] is False and reel["loop_similarity"] < 0.9
    assert reel["hook"]["first_frame"].endswith(".jpg")
    assert reel["on_screen_text_share"] is None  # OCR was off
    assert reel["words_per_minute"] is None and reel["speech_words"] == 0
