import json
from datetime import date
from pathlib import Path

import pytest

from watchreel import batch
from watchreel.errors import (
    DownloadFailed,
    MissingDependency,
    NeedsCookies,
    SourceNotFound,
)
from watchreel.report import (
    Metadata,
    Ocr,
    OcrSpan,
    Reel,
    Report,
    Segment,
    SourceInfo,
    Transcript,
)


def fake_report(url, views, *, loops=True):
    reel = Reel(duration=30.0, cuts_per_10s=2.5, words_per_minute=170.0, on_screen_text_share=0.8, word_captions=True, loops=loops)
    segments = [Segment(0.2, 2.5, "Stop scrolling!"), Segment(3.5, 20.0, "The middle."), Segment(25.5, 28.0, "Забирай гайд, жми сюда"), Segment(28.0, 29.0, "made up", suspect=True)]
    spans = [OcrSpan(0.0, 2.0, "3 tips", 0.9, 1), OcrSpan(10.0, 12.0, "middle text", 0.9, 1), OcrSpan(27.0, 30.0, "Забрать базу", 0.9, 1)]
    return Report(
        source=SourceInfo(input=url, kind="url"),
        metadata=Metadata(url=url, title=f"Video {url[-1]}", upload_date="2026-12-01", duration=30.0, view_count=views, like_count=views // 10),
        has_speech=True,
        transcript=Transcript(source="whisper", segments=segments),
        ocr=Ocr(engine="rapidocr", device="cpu", items=spans),
        reel=reel,
    )


@pytest.fixture
def three_videos(monkeypatch):
    urls = ["https://example.com/v/1", "https://example.com/v/2", "https://example.com/v/3"]
    views = {urls[0]: 1000, urls[1]: 5000, urls[2]: 2000}
    monkeypatch.setattr(batch, "list_videos", lambda url, limit, cookies=None: urls[:limit])

    def fake_analyze(url, *, out_dir, mode, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        if url.endswith("/3") and kw.get("fail"):
            raise DownloadFailed("boom")
        return fake_report(url, views[url])

    from watchreel import pipeline

    monkeypatch.setattr(pipeline, "analyze", fake_analyze)
    return urls


def test_batch_rows_compare_views_with_the_median(tmp_path, three_videos):
    summary = batch.analyze_batch("https://example.com/@someone", tmp_path, limit=3, today=date(2026, 12, 7), ocr=True)
    assert summary.median_views == 2000
    assert [r.views_vs_median for r in summary.rows] == [0.5, 2.5, 1.0]
    row = summary.rows[1]
    assert row.hook_speech == "Stop scrolling!" and row.hook_text == "3 tips" and row.loops is True
    # The opening and the ending are quoted from the transcript and the OCR (suspect speech left out),
    # in place of a call-to-action column: the reader tells what is asked.
    assert row.ending_speech == "Забирай гайд, жми сюда" and row.ending_text == "Забрать базу"
    # Each video gets the same files as a single run.
    assert (tmp_path / batch.source.run_key(three_videos[0]) / "report.md").is_file()
    md = summary.to_markdown()
    assert "| 2 | [Video 2](https://example.com/v/2) | 2026-12-01 | 6 | 0:30 | 5000 | 2.5 | 500 | Stop scrolling! |" in md
    # The columns say which seconds they quote: "hook" in a report means the measured opening, not words.
    assert "| likes | first 3 s (speech) | first 3 s (text) | cuts/10s |" in md
    assert "| last 5 s (speech) | last 5 s (text) | loops |" in md and "| Забирай гайд, жми сюда | Забрать базу | yes |" in md
    assert json.loads(summary.to_json())["rows"][0]["url"] == three_videos[0]
    # The summary on disk is the same, and lists report.json paths the MCP tools accept.
    assert json.loads((tmp_path / "summary.json").read_text())["median_views"] == 2000
    assert f"{tmp_path / batch.source.run_key(three_videos[0])}/report.json" in md


def test_a_failed_video_is_listed_and_the_rest_go_on(tmp_path, three_videos):
    summary = batch.analyze_batch("https://example.com/@someone", tmp_path, limit=3, fail=True)
    assert len(summary.rows) == 2 and summary.failed[0].url == three_videos[2] and summary.failed[0].exit_code == 5
    assert "## Failed" in summary.to_markdown()


def test_summary_is_written_after_every_video(tmp_path, monkeypatch):
    # A run stopped in the middle keeps the videos it finished.
    monkeypatch.setattr(batch, "list_videos", lambda url, limit, cookies=None: ["https://example.com/v/1", "https://example.com/v/2"])

    def analyze_then_stop(url, *, out_dir, mode, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        if url.endswith("/2"):
            raise KeyboardInterrupt
        return fake_report(url, 100)

    from watchreel import pipeline

    monkeypatch.setattr(pipeline, "analyze", analyze_then_stop)
    with pytest.raises(KeyboardInterrupt):
        batch.analyze_batch("https://example.com/@someone", tmp_path, limit=2)
    assert [r["url"] for r in json.loads((tmp_path / "summary.json").read_text())["rows"]] == ["https://example.com/v/1"]


def test_without_ocr_the_table_has_no_text_columns(tmp_path, three_videos):
    # OCR is off by default from 0.8.0: empty text cells would read as "nothing on screen".
    summary = batch.analyze_batch("https://example.com/@someone", tmp_path, limit=3, today=date(2026, 12, 7))
    md = summary.to_markdown()
    assert summary.ocr is False and "On-screen text was not read (run with --ocr" in md
    assert "| likes | first 3 s (speech) | cuts/10s | wpm | last 5 s (speech) | loops |" in md
    assert "(text)" not in md and "text share" not in md
    assert "summary.json has the full text (hook_speech, ending_speech)." in md


def test_millions_of_views_and_no_views_read_plainly(tmp_path):
    summary = batch.Summary(source="s", mode="reel", requested=2, found=2, rows=[batch.Row("u1", "f1", views=1800000), batch.Row("u2", "f2", views=1800001)])
    batch._update_median(summary)
    assert "Median views: 1800000." in summary.to_markdown()
    empty = batch.Summary(source="s", mode="full", requested=1, found=1, rows=[batch.Row("u", "f")])
    batch._update_median(empty)
    assert empty.median_views is None and "cannot be compared by views" in empty.to_markdown()


def test_all_failed_keeps_the_error_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "list_videos", lambda url, limit, cookies=None: ["https://example.com/v/1", "https://example.com/v/2"])

    def no_ffmpeg(url, **kw):
        raise MissingDependency("ffmpeg not found")

    from watchreel import pipeline

    monkeypatch.setattr(pipeline, "analyze", no_ffmpeg)
    with pytest.raises(MissingDependency, match="none of the 2 videos"):
        batch.analyze_batch("https://example.com/@someone", tmp_path, limit=2)


def test_all_failed_raises_the_first_error(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "list_videos", lambda url, limit, cookies=None: ["https://example.com/v/1"])

    def needs_login(url, **kw):
        raise NeedsCookies("this post needs cookies")

    from watchreel import pipeline

    monkeypatch.setattr(pipeline, "analyze", needs_login)
    with pytest.raises(NeedsCookies, match="none of the 1 videos"):
        batch.analyze_batch("https://example.com/@someone", tmp_path, limit=1)


def test_a_wrong_model_stops_the_batch_before_any_video(tmp_path, monkeypatch, three_videos):
    from watchreel.errors import BadArguments

    listed = []
    monkeypatch.setattr(batch, "list_videos", lambda url, limit, cookies=None: listed.append(url) or three_videos)
    with pytest.raises(BadArguments):
        batch.analyze_batch("https://example.com/@someone", tmp_path, limit=3, model="foo")
    assert listed == [] and not (tmp_path / "summary.json").exists()


def test_limit_is_checked(tmp_path):
    with pytest.raises(ValueError):
        batch.analyze_batch("https://example.com/@someone", tmp_path, limit=0)


def test_a_single_video_is_not_a_batch(monkeypatch):
    class FakeYDL:
        def __init__(self, opts):
            self.params = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            return {"_type": "video", "id": "x"}

    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    with pytest.raises(SourceNotFound, match="run without --batch"):
        batch.list_videos("https://example.com/v/1", 5)


def fake_ydl(monkeypatch, info, cookiejar_error=None):
    class FakeYDL:
        def __init__(self, opts):
            self.params = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        @property
        def cookiejar(self):
            if cookiejar_error:
                raise cookiejar_error
            return {}

        def extract_info(self, url, download):
            return info

    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)


def test_a_channel_page_with_tabs_asks_for_a_tab(monkeypatch):
    # yt-dlp lists a YouTube channel's main page as its tabs, each a playlist without a "url".
    tabs = [{"_type": "playlist", "webpage_url": "https://www.youtube.com/@x/videos"}, {"_type": "playlist", "webpage_url": "https://www.youtube.com/@x/shorts"}]
    fake_ydl(monkeypatch, {"_type": "playlist", "entries": tabs})
    with pytest.raises(SourceNotFound, match="https://www.youtube.com/@x/shorts"):
        batch.list_videos("https://www.youtube.com/@x", 5)


def test_a_broken_cookies_file_is_a_clear_error(tmp_path, monkeypatch):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("not cookies")
    fake_ydl(monkeypatch, {"_type": "playlist", "entries": []}, cookiejar_error=ValueError("bad format"))
    with pytest.raises(DownloadFailed, match="could not read cookies file"):
        batch.list_videos("https://e.com/@x", 5, str(cookies))


def test_list_videos_keeps_order_drops_duplicates_and_caps(monkeypatch):
    entries = [{"url": "https://e.com/1"}, None, {"url": "https://e.com/1"}, {"webpage_url": "https://e.com/2"}, {"url": "not-a-url"}, {"url": "https://e.com/3"}]

    class FakeYDL:
        def __init__(self, opts):
            assert opts["extract_flat"] == "in_playlist" and opts["playlistend"] == 2
            self.params = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            assert download is False
            return {"_type": "playlist", "entries": entries}

    import yt_dlp

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    assert batch.list_videos("https://e.com/@x", 2) == ["https://e.com/1", "https://e.com/2"]


def test_cli_batch_writes_the_summary(tmp_path, three_videos, capsys):
    from watchreel.cli import main

    assert main(["https://example.com/@someone", "--batch", "2", "--out", str(tmp_path / "o"), "--format", "md", "-q"]) == 0
    assert "Median views: 3000" in capsys.readouterr().out
    data = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert data["mode"] == "reel" and len(data["rows"]) == 2
    assert main(["https://example.com/@someone", "--batch", "0"]) == 2


def test_quoted_seconds_take_trusted_speech_only_and_need_a_duration():
    r = fake_report("https://example.com/v/1", 100)
    r.transcript.segments = [Segment(0.5, 2.0, "la la", cls="music"), Segment(3.0, 4.0, "starts at the edge"), Segment(1.0, 2.5, "Hi.")]
    r.ocr.items = [OcrSpan(3.0, 4.0, "touches the edge", 0.9, 1)]
    row = batch._row(r, "https://example.com/v/1", Path("f"), date(2026, 12, 7))
    assert row.hook_speech == "Hi." and row.hook_text == "touches the edge"
    r.metadata.duration = None
    row = batch._row(r, "https://example.com/v/1", Path("f"), date(2026, 12, 7))
    assert row.hook_speech == "Hi." and row.ending_speech is None and row.ending_text is None


def test_long_cells_keep_the_start_of_the_hook_and_the_end_of_the_ending():
    # The ask is usually at the very end ("жми сюда"): cutting an ending from the back loses it.
    r = fake_report("https://example.com/v/1", 100)
    hook = "Еще 5 инсайтов из моей практики, которые никто не рассказывает про это дело"
    ending = "Еще 5 инсайтов из моей практики забирай в бесплатной базе знаний. Для этого жми сюда, сюда и сюда."
    r.transcript.segments = [Segment(0.0, 2.9, hook), Segment(25.5, 29.5, ending)]
    row = batch._row(r, "https://example.com/v/1", Path("f"), date(2026, 12, 7))
    assert row.ending_speech == ending
    md = batch.Summary(source="s", mode="reel", requested=1, found=1, rows=[row], ocr=True).to_markdown()
    assert "| " + hook[:59] + "… |" in md
    assert "| …" + ending[-59:] + " |" in md and ending[-59:].endswith("жми сюда, сюда и сюда.")
    assert "the last 5 s their end. summary.json has the full text (hook_speech, hook_text, ending_speech, ending_text)." in md


def test_a_numpy_number_in_a_row_is_written_as_a_number():
    import numpy as np

    from watchreel.batch import _cell

    assert _cell(np.float64(111.2)) == "111.2"
    assert _cell([]) == "-"
