import pytest

from watchreel.errors import DownloadFailed, MissingDependency, NeedsCookies, SourceNotFound
from watchreel.source import explain_download_error, is_url, metadata_from_info, platform_of, run_key, slug_for
from watchreel.speech import resolve_device, summarize_languages


def test_is_url_and_slug():
    assert is_url("https://www.instagram.com/reel/DfeCnF1O6U_/")
    assert not is_url("/tmp/video.mp4") and not is_url("C:\\video.mp4")
    assert slug_for("https://www.instagram.com/reel/DfeCnF1O6U_/") == "instagram_com_reel_DfeCnF1O6U_"
    assert slug_for("https://youtu.be/abc?t=5") == "youtu_be_abc_t_5"
    assert slug_for("/x/y/My clip.mp4") == "My_clip"


def test_run_key_tells_apart_files_with_the_same_name(tmp_path, monkeypatch):
    # Two different reel.mp4 must not share a default output folder.
    a, b = run_key("/one/reel.mp4"), run_key("/two/reel.mp4")
    assert a != b and a.startswith("reel-") and b.startswith("reel-")
    # The key follows the file, not how its path was spelled.
    monkeypatch.chdir(tmp_path)
    assert run_key("reel.mp4") == run_key(str(tmp_path / "reel.mp4"))
    assert run_key("https://youtu.be/abc") != run_key("https://youtu.be/abd")
    assert run_key("https://youtu.be/abc").startswith("youtu_be_abc-")


def test_instagram_login_wall_asks_for_cookies():
    msg = "ERROR: [Instagram] DfeCnF1O6U_: Requested content is not available, rate-limit reached or login required. Use --cookies, --cookies-from-browser"
    err = explain_download_error(msg, cookies_given=False)
    assert isinstance(err, NeedsCookies) and err.exit_code == 4
    assert str(err).startswith("this post needs cookies: pass --cookies FILE")


def test_rejected_cookies_are_reported_as_such():
    err = explain_download_error("ERROR: [twitter] 1: NSFW tweet requires authentication", cookies_given=True)
    assert isinstance(err, NeedsCookies) and "not accepted" in str(err)


def test_other_download_errors():
    assert isinstance(explain_download_error("ERROR: Unsupported URL: https://example.com", False), SourceNotFound)
    err = explain_download_error("ERROR: [youtube] x: Video unavailable. This video has been removed", False)
    assert isinstance(err, DownloadFailed) and err.exit_code == 5


def test_metadata_mapping():
    info = {
        "extractor_key": "Youtube", "webpage_url": "https://www.youtube.com/watch?v=x", "id": "x",
        "title": "T", "uploader": "U", "channel": "C", "duration": 61.5, "upload_date": "20261201",
        "view_count": 10, "like_count": 2, "width": 1920, "height": 1080, "fps": 30,
    }
    m = metadata_from_info(info)
    assert (m.platform, m.upload_date, m.view_count, m.like_count, m.channel) == ("youtube", "2026-12-01", 10, 2, "C")
    assert platform_of({"extractor_key": "Twitter"}) == "x"
    assert platform_of({"extractor_key": "TikTok"}) == "tiktok"
    assert platform_of({"extractor_key": "Generic", "webpage_url": "https://www.example.org/a.mp4"}) == "example.org"
    assert metadata_from_info({"timestamp": 0}).upload_date == "1970-01-01"


def test_device_choice():
    assert resolve_device("auto", cuda_count=1) == "cuda"
    assert resolve_device("auto", cuda_count=0) == "cpu"
    assert resolve_device("cpu", cuda_count=2) == "cpu"
    with pytest.raises(MissingDependency):
        resolve_device("cuda", cuda_count=0)


def test_language_summary():
    langs, mixed = summarize_languages([("ru", 0.99), ("ru", 0.97), ("en", 0.9), ("ru", 0.98)])
    assert langs[0].code == "ru" and mixed is True
    langs, mixed = summarize_languages([("ru", 0.99), ("ru", 0.97), ("ru", 0.9), ("ru", 0.8), ("ru", 0.9), ("en", 0.5)])
    assert mixed is False
    assert summarize_languages([]) == ([], False)
    assert summarize_languages([("es", 0.9)])[1] is False
