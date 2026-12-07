import re

from watchreel.report import Report, Segment, SourceInfo, Transcript
from watchreel.srt import CUE_CHARS, LINE_CHARS, to_srt


def cues(srt: str) -> list[tuple[float, float, str]]:
    out = []
    for block in srt.strip().split("\n\n"):
        number, times, *lines = block.split("\n")
        start, end = (_seconds(t) for t in times.split(" --> "))
        out.append((start, end, "\n".join(lines)))
        assert number == str(len(out))
    return out


def _seconds(stamp: str) -> float:
    h, m, rest = stamp.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def test_only_trusted_speech_becomes_subtitles():
    transcript = Transcript(
        segments=[
            Segment(0.0, 2.0, "Hello there.", cls="speech"),
            Segment(2.0, 5.0, "", cls="music"),
            Segment(5.0, 7.0, "Thanks for watching!", cls="speech", suspect=True, suspect_reasons=["known phrase"]),
            Segment(7.0, 8.0, "", cls="speech"),
            Segment(8.0, 9.5, "Bye.", cls="speech"),
        ]
    )
    assert [c[2] for c in cues(to_srt(transcript))] == ["Hello there.", "Bye."]


def test_srt_format_and_stamps():
    srt = to_srt(Transcript(segments=[Segment(3661.25, 3662.5, "One hour in.")]))
    assert srt == "1\n01:01:01,250 --> 01:01:02,500\nOne hour in.\n"


def test_no_speech_gives_empty_subtitles():
    assert to_srt(Transcript(segments=[Segment(0, 10, "", cls="music")])) == ""
    assert Report(source=SourceInfo(input="x.mp4", kind="file")).to_srt() == ""


def test_long_segment_is_split_into_readable_cues():
    text = (
        "Today we are going to install the tool, set up a project and add a package. "
        "Then we run a script with its dependencies in the header, and finally we try a command "
        "line tool without installing it, which is the part most people skip."
    )
    result = cues(to_srt(Transcript(segments=[Segment(10.0, 40.0, text)])))
    assert len(result) >= 5
    assert result[0][0] == 10.0 and result[-1][1] == 40.0
    for (start, end, body), nxt in zip(result, result[1:] + [None]):
        lines = body.split("\n")
        assert len(lines) <= 2 and len(body.replace("\n", " ")) <= CUE_CHARS
        assert all(len(line) <= LINE_CHARS + 10 for line in lines)
        assert end - start <= 7.5
        if nxt:
            assert abs(nxt[0] - end) < 0.002
    # Nothing lost or reordered.
    assert " ".join(c[2].replace("\n", " ") for c in result) == text
    # Breaks fall after punctuation where the text has it near the limit.
    assert sum(bool(re.search(r"[.,]$", c[2])) for c in result) >= 2


def test_text_without_spaces_is_split_too():
    # Chinese or Japanese speech has no spaces between words.
    text = "今天我们来学习如何安装这个工具然后创建一个新项目并添加依赖包" * 3
    result = cues(to_srt(Transcript(segments=[Segment(0, 20, text)])))
    assert len(result) >= 3 and "".join(c[2].replace("\n", "") for c in result) == text
    assert all(end - start <= 7.5 for start, end, _ in result)
    assert all(len(line) <= LINE_CHARS for c in result for line in c[2].split("\n"))


def test_short_tail_is_not_left_on_its_own():
    text = "Всем привет! Сегодня покажу, как за пять минут поставить uv и создать первый проект на Python."
    result = cues(to_srt(Transcript(segments=[Segment(0, 6, text)])))
    assert all(len(c[2]) >= 12 for c in result)


def test_cli_writes_subtitles_only_when_there_is_speech(tmp_path, monkeypatch):
    from watchreel import cli

    speech = Transcript(segments=[Segment(0.5, 2.0, "Hello there.")])

    def fake_analyze(source, *, out_dir, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        return Report(source=SourceInfo(input=source, kind="file"), transcript=speech if "talk" in source else Transcript())

    monkeypatch.setattr(cli, "analyze", fake_analyze)
    out = tmp_path / "o"
    assert cli.main(["talk.mp4", "--out", str(out), "-q"]) == 0
    assert (out / "transcript.srt").read_text() == "1\n00:00:00,500 --> 00:00:02,000\nHello there.\n"
    # A second run into the same folder with no speech removes the stale file.
    assert cli.main(["music.mp4", "--out", str(out), "-q"]) == 0
    assert not (out / "transcript.srt").exists()
