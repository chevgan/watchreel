import hashlib
import io
import tarfile

import numpy as np
import pytest

from watchreel import speakers
from watchreel.errors import MissingDependency
from watchreel.markdown import render
from watchreel.report import Report, Segment, SourceInfo, Speaker, Transcript
from watchreel.speakers import Turn, assign, summarize


def test_summary_counts_overlap_once_and_keeps_first_speaker_first():
    turns = [Turn(0.0, 10.0, "S1"), Turn(9.0, 12.0, "S2"), Turn(11.0, 20.0, "S1"), Turn(25.0, 30.0, "S2")]
    s1, s2 = summarize(turns)
    assert (s1.id, s1.talk_time, s1.turns, s1.first) == ("S1", 19.0, 2, 0.0)
    assert (s2.id, s2.talk_time, s2.turns, s2.first) == ("S2", 8.0, 2, 9.0)
    assert s1.share == round(19 / 27, 3)


def test_summary_of_nothing():
    assert summarize([]) == []


def test_each_speech_segment_goes_to_the_voice_that_covers_most_of_it():
    segs = [
        Segment(0.0, 4.0, "Hi."),
        Segment(4.0, 10.0, "A change of speaker in the middle."),  # S1 till 5, S2 from 5: S2 says more
        Segment(10.0, 11.0, "", cls="music"),
        Segment(11.0, 12.0, "Thanks for watching!", suspect=True),
        Segment(30.0, 31.0, "Nobody's turn."),
    ]
    assign(segs, [Turn(0.0, 5.0, "S1"), Turn(5.0, 12.0, "S2")])
    assert [s.speaker for s in segs] == ["S1", "S2", None, None, None]


def _model(tmp_path, payload: bytes, *, member=None, digest=None):
    data = payload
    if member:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
            info = tarfile.TarInfo(member)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
            other = tarfile.TarInfo("pkg/README.md")
            tar.addfile(other, io.BytesIO(b""))
        data = buf.getvalue()
    model = speakers._Model(file="m.onnx", url="https://example.invalid/m", sha256=digest or hashlib.sha256(data).hexdigest(), member=member)
    return model, data


def _serve(monkeypatch, data: bytes):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(speakers.urllib.request, "urlopen", urlopen)
    return calls


def test_model_is_downloaded_once_and_checked(tmp_path, monkeypatch):
    model, data = _model(tmp_path, b"onnx bytes")
    calls = _serve(monkeypatch, data)
    path = speakers.model_path(model, tmp_path)
    assert path.read_bytes() == b"onnx bytes"
    assert speakers.model_path(model, tmp_path) == path
    assert len(calls) == 1


def test_model_is_taken_out_of_an_archive(tmp_path, monkeypatch):
    model, data = _model(tmp_path, b"segmentation", member="pkg/model.onnx")
    _serve(monkeypatch, data)
    assert speakers.model_path(model, tmp_path).read_bytes() == b"segmentation"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.onnx"]


def test_a_model_with_the_wrong_checksum_is_not_kept(tmp_path, monkeypatch):
    model, data = _model(tmp_path, b"tampered", digest="0" * 64)
    _serve(monkeypatch, data)
    with pytest.raises(MissingDependency, match="unexpected checksum"):
        speakers.model_path(model, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_download_says_what_is_missing(tmp_path, monkeypatch):
    def urlopen(url, timeout):
        raise OSError("network is unreachable")

    monkeypatch.setattr(speakers.urllib.request, "urlopen", urlopen)
    model, _ = _model(tmp_path, b"x")
    with pytest.raises(MissingDependency, match="could not download the speaker model"):
        speakers.model_path(model, tmp_path)


def test_no_audio_no_turns():
    assert speakers.diarize(np.zeros(0, dtype=np.float32)) == []


def test_transcript_lines_carry_the_speaker_and_split_where_it_changes():
    report = Report(
        source=SourceInfo(input="talk.mp4", kind="file"),
        has_speech=True,
        transcript=Transcript(
            source="whisper",
            segments=[
                Segment(0.0, 2.0, "How did you start?", speaker="S1"),
                Segment(2.0, 6.0, "By accident.", speaker="S2"),
                Segment(6.0, 8.0, "Really.", speaker="S2"),
            ],
        ),
        speakers=[Speaker("S1", 2.0, 0.25, 1, 0.0), Speaker("S2", 6.0, 0.75, 1, 2.0)],
    )
    md = render(report)
    assert "**Speakers:** 2 · S1 0:02 (25%, 1 turn, first at 0:00) · S2 0:06 (75%, 1 turn, first at 0:02) (voices, not names)" in md
    assert "[0:00–0:02] S1: How did you start?" in md
    assert "[0:02–0:08] S2: By accident. Really." in md


def test_cli_rejects_a_negative_number_of_speakers(capsys):
    from watchreel.cli import main

    assert main(["clip.mp4", "--num-speakers", "0"]) == 2
    assert "--num-speakers must be 1 or more" in capsys.readouterr().err


def test_cli_speakers_flag_before_the_source_is_not_a_number():
    from watchreel.cli import build_parser

    args = build_parser().parse_args(["--speakers", "clip.mp4"])
    assert args.speakers is True and args.source == "clip.mp4" and args.num_speakers is None


def test_analyze_rejects_zero_speakers():
    from watchreel import analyze

    with pytest.raises(ValueError, match="num_speakers"):
        analyze("clip.mp4", num_speakers=0)
