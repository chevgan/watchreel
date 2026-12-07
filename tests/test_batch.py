import json

import pytest

from watchreel import batch
from watchreel.errors import DownloadFailed, NeedsCookies, SourceNotFound
from watchreel.report import Cta, Hook, Metadata, Reel, Report, Said, SourceInfo


def fake_report(url, views, *, cta=("follow",), loops=True):
    reel = Reel(duration=30.0, hook=Hook(0.0, 3.0, speech=[Said(0.2, 2.5, "Stop scrolling!")], text=["3 tips"]), cuts_per_10s=2.5, words_per_minute=170.0, on_screen_text_share=0.8, word_captions=True, cta=[Cta(25.0, "speech", k, "follow me") for k in cta], loops=loops)
    return Report(source=SourceInfo(input=url, kind="url"), metadata=Metadata(url=url, title=f"Video {url[-1]}", upload_date="2026-12-01", duration=30.0, view_count=views, like_count=views // 10), has_speech=True, reel=reel)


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
    summary = batch.analyze_batch("https://example.com/@someone", tmp_path, limit=3)
    assert summary.median_views == 2000
    assert [r.views_vs_median for r in summary.rows] == [0.5, 2.5, 1.0]
    row = summary.rows[1]
    assert row.hook_speech == "Stop scrolling!" and row.hook_text == "3 tips" and row.calls_to_action == ["follow"] and row.loops is True
    # Each video gets the same files as a single run.
    assert (tmp_path / batch.source.run_key(three_videos[0]) / "report.md").is_file()
    md = summary.to_markdown()
    assert "| 2 | [Video 2](https://example.com/v/2) | 2026-12-01 | 0:30 | 5000 | 2.5 | 500 | Stop scrolling! |" in md
    assert json.loads(summary.to_json())["rows"][0]["url"] == three_videos[0]


def test_a_failed_video_is_listed_and_the_rest_go_on(tmp_path, three_videos):
    summary = batch.analyze_batch("https://example.com/@someone", tmp_path, limit=3, fail=True)
    assert len(summary.rows) == 2 and summary.failed[0].url == three_videos[2] and summary.failed[0].exit_code == 5
    assert "## Failed" in summary.to_markdown()


def test_all_failed_raises_the_first_error(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "list_videos", lambda url, limit, cookies=None: ["https://example.com/v/1"])

    def needs_login(url, **kw):
        raise NeedsCookies("this post needs cookies")

    from watchreel import pipeline

    monkeypatch.setattr(pipeline, "analyze", needs_login)
    with pytest.raises(NeedsCookies, match="none of the 1 videos"):
        batch.analyze_batch("https://example.com/@someone", tmp_path, limit=1)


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
