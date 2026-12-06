from itertools import pairwise

import pytest

from watchreel.errors import (
    DownloadFailed,
    MissingDependency,
    NeedsCookies,
    SourceNotFound,
)
from watchreel.source import (
    explain_download_error,
    is_url,
    metadata_from_info,
    platform_of,
    run_key,
    slug_for,
)
from watchreel.speech import (
    language_runs,
    phrase_pieces,
    resolve_device,
    split_at_switches,
    summarize_languages,
)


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


def test_language_summary_of_phrases_weighs_length():
    # A 30 s clip, Russian and English sentence by sentence: weights are probability x seconds.
    langs, mixed = summarize_languages([("ru", 8.7), ("en", 2.8), ("en", 1.4), ("ru", 3.8), ("en", 2.3)])
    assert [x.code for x in langs] == ["ru", "en"] and mixed is True
    # One English term in a Russian reel is not a language switch.
    langs, mixed = summarize_languages([("ru", 8.4), ("ru", 10.9), ("en", 1.2), ("ru", 9.5)])
    assert mixed is False and langs[0].code == "ru"


def test_language_runs_cover_the_audio_and_keep_unsure_phrases_with_a_neighbour():
    phrases = [(100, 900, "ru"), (1000, 1100, None), (1300, 1500, "en"), (1600, 1700, "en"), (2000, 2600, "ru"), (2700, 2800, "uk")]
    runs = language_runs(phrases, 3000, {"ru", "en"})
    assert runs == [(0, 1200, "ru"), (1200, 1850, "en"), (1850, 3000, "ru")]
    # Leading unsure phrases belong to the first run, which starts at 0.
    assert language_runs([(0, 50, None), (100, 200, "es")], 300, {"es"}) == [(0, 300, "es")]
    assert language_runs([(0, 50, None)], 300, {"es"}) == []


def test_phrases_are_cut_into_pieces_of_about_two_seconds():
    sr = 16000
    # 14.3 s of speech without a pause: seven pieces of about 2 s that cover it exactly.
    pieces = phrase_pieces([(0, int(14.3 * sr))])
    assert len(pieces) == 7 and pieces[0][0] == 0 and pieces[-1][1] == int(14.3 * sr)
    assert all(b == c for (_, b), (c, _) in pairwise(pieces))
    assert all(1.9 * sr < b - a < 2.1 * sr for a, b in pieces)
    # Short phrases stay whole; pieces never get shorter than 2/3 of the size.
    assert phrase_pieces([(0, int(2.9 * sr)), (5 * sr, int(5.5 * sr))]) == [(0, int(2.9 * sr)), (5 * sr, int(5.5 * sr))]
    assert phrase_pieces([(0, int(3.1 * sr))]) == [(0, int(1.55 * sr)), (int(1.55 * sr), int(3.1 * sr))]


def test_short_phrases_are_joined_to_tell_their_language():
    sr = 16000
    # "You type," "are you an idiot?" "They get," then a long sentence: 0.7, 1.0 and 0.6 s with short pauses.
    phrases = [(0, int(0.7 * sr)), (int(0.7 * sr), int(1.7 * sr)), (int(1.9 * sr), int(2.5 * sr)), (int(2.6 * sr), int(4.5 * sr))]
    assert phrase_pieces(phrases) == [(0, int(1.7 * sr)), (int(1.9 * sr), int(4.5 * sr))]
    # Not across a pause of a second or more.
    assert phrase_pieces([(0, int(0.7 * sr)), (int(2.0 * sr), int(4.0 * sr))]) == [(0, int(0.7 * sr)), (int(2.0 * sr), int(4.0 * sr))]


def test_language_switch_is_placed_inside_the_piece_that_holds_it():
    # Russian until 26.0 s, English after; the piece 25.4-27.1 holds both and was named ru.
    truth = lambda a, b: "ru" if b <= 260 else "en" if a >= 260 else None  # times in 0.1 s
    pieces = [(227, 254, "ru"), (254, 271, "ru"), (272, 289, "en"), (291, 317, "en")]
    assert split_at_switches(pieces, truth) == [(227, 254, "ru"), (254, 262, "ru"), (262, 271, "en"), (272, 289, "en"), (291, 317, "en")]
    # English until 17.0 s; the piece 16.2-17.8 holds both and was named ru: its first half is English.
    truth = lambda a, b: "en" if b <= 170 else "ru" if a >= 170 else None
    pieces = [(145, 162, "en"), (162, 178, "ru"), (178, 226, "ru")]
    assert split_at_switches(pieces, truth) == [(145, 162, "en"), (162, 170, "en"), (170, 178, "ru"), (178, 226, "ru")]
    # A switch right at the edge of two pieces stays where it is; unsure pieces are skipped.
    truth = lambda a, b: "ru" if b <= 89 else "en" if a >= 89 else None
    pieces = [(74, 89, "ru"), (89, 95, None), (95, 108, "en")]
    assert split_at_switches(pieces, truth) == pieces
