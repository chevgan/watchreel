from watchreel.subtitles import (
    SUBTITLES,
    choose_track,
    original_language,
    parse_json3,
    parse_vtt,
    use_track,
)


def fmt(ext="json3"):
    return [{"ext": "vtt", "url": "u.vtt"}, {"ext": ext, "url": "u." + ext}]


def test_manual_track_in_original_language_wins():
    pick = choose_track({"en": fmt(), "ru": fmt()}, {"ru-orig": fmt()}, "ru")
    assert (pick.kind, pick.key, pick.language) == ("manual", "ru", "ru")


def test_manual_regional_variant_matches_base_language():
    pick = choose_track({"en-GB": fmt(), "de": fmt()}, {}, "en")
    assert pick.key == "en-GB"


def test_manual_translation_is_skipped_for_auto_original():
    # Only an English manual track exists, but the video speaks Russian:
    # the English one is a translation, so use Russian auto captions.
    pick = choose_track({"en": fmt()}, {"en": fmt(), "ru-orig": fmt(), "ru": fmt()}, "ru")
    assert (pick.kind, pick.key) == ("auto", "ru-orig")


def test_auto_translations_are_never_picked():
    # YouTube lists every auto-translation; none of them is the original.
    auto = {"en": fmt(), "de": fmt(), "fr": fmt(), "es-orig": fmt()}
    pick = choose_track({}, auto, "es")
    assert pick.key == "es-orig"


def test_dubbed_video_with_several_orig_tracks_uses_original_audio_language():
    # Multi-audio (dubbed) video: one "-orig" track per audio language.
    # Alphabetical first would be "de-orig"; the original is Spanish.
    auto = {"de-orig": fmt(), "en-orig": fmt(), "es-orig": fmt(), "de": fmt()}
    pick = choose_track({}, auto, "es")
    assert pick.key == "es-orig"


def test_several_orig_tracks_and_unknown_language_gives_up():
    auto = {"de-orig": fmt(), "en-orig": fmt()}
    assert choose_track({}, auto, None) is None


def test_unknown_language_single_orig_track_is_used():
    pick = choose_track({}, {"pt-orig": fmt(), "en": fmt()}, None)
    assert (pick.key, pick.language) == ("pt-orig", "pt")


def test_unknown_language_single_manual_track_is_used():
    pick = choose_track({"eng-US": fmt("vtt")}, {}, None)
    assert (pick.kind, pick.key, pick.language) == ("manual", "eng-US", "en")


def test_unknown_language_several_manual_tracks_gives_up():
    assert choose_track({"en": fmt(), "ru": fmt()}, {}, None) is None


def test_live_chat_is_not_a_subtitle_track():
    assert choose_track({"live_chat": fmt("json")}, {}, None) is None


def test_auto_without_orig_suffix_on_other_sites():
    pick = choose_track({}, {"en": fmt("vtt")}, "en")
    assert (pick.kind, pick.key) == ("auto", "en")


def test_prefers_json3_then_vtt():
    pick = choose_track({"ru": [{"ext": "srv1", "url": "a"}, {"ext": "vtt", "url": "b"}, {"ext": "json3", "url": "c"}]}, {}, "ru")
    assert pick.url == "c" and pick.ext == "json3"
    pick = choose_track({"ru": [{"ext": "srv1", "url": "a"}, {"ext": "vtt", "url": "b"}]}, {}, "ru")
    assert pick.url == "b"


def test_track_without_parseable_format_is_skipped():
    pick = choose_track({"ru": [{"ext": "srv1", "url": "a"}]}, {"ru-orig": fmt("vtt")}, "ru")
    assert (pick.kind, pick.key) == ("auto", "ru-orig")


def test_original_language_from_audio_formats():
    info = {
        "language": "en",
        "formats": [
            {"acodec": "opus", "vcodec": "none", "language": "en", "format_note": "English, dubbed-auto", "language_preference": -1},
            {"acodec": "opus", "vcodec": "none", "language": "es-US", "format_note": "Spanish (US) original (default)", "language_preference": 10},
        ],
    }
    assert original_language(info) == "es"


def test_original_language_falls_back_to_info_language():
    assert original_language({"language": "ru-RU", "formats": [{"acodec": "aac"}]}) == "ru"
    assert original_language({}) is None


def test_parse_json3_skips_empty_events_and_clips_overlaps():
    data = {
        "events": [
            {"tStartMs": 0, "dDurationMs": 5000, "segs": [{"utf8": "привет "}, {"utf8": "мир"}]},
            {"tStartMs": 3000, "dDurationMs": 100, "aAppend": 1, "segs": [{"utf8": "\n"}]},
            {"tStartMs": 4000, "dDurationMs": 2000, "segs": [{"utf8": "hello"}]},
            {"tStartMs": 7000, "dDurationMs": 1000},
        ]
    }
    cues = parse_json3(data)
    assert cues == [(0.0, 4.0, "привет мир"), (4.0, 6.0, "hello")]


def test_parse_vtt_strips_tags_and_rolling_duplicates():
    vtt = """WEBVTT
Kind: captions

00:00:00.000 --> 00:00:02.000 align:start position:0%
first<00:00:00.500><c> line</c>

00:00:02.000 --> 00:00:04.000
first line
second line

1:02:03.500 --> 1:02:04.000
<i>third</i>
"""
    cues = parse_vtt(vtt)
    assert cues == [(0.0, 2.0, "first line"), (2.0, 4.0, "second line"), (3723.5, 3724.0, "third")]


def test_parse_srt():
    srt = "1\n00:00:01,000 --> 00:00:02,500\nHi there\n\n2\n00:00:03,000 --> 00:00:04,000\nBye\n"
    assert parse_vtt(srt) == [(1.0, 2.5, "Hi there"), (3.0, 4.0, "Bye")]


# --- which track replaces local recognition, by --subtitles policy ----------


def test_default_policy_uses_a_manual_track_in_the_original_language():
    pick = choose_track({"ru": fmt()}, {"ru-orig": fmt()}, "ru")
    assert use_track(pick, "manual") and use_track(pick, "any")


def test_default_policy_does_not_use_automatic_captions():
    # The julish.english short: Russian with English phrases, only YouTube's ru-orig
    # auto track. Its text was garbage and the English was gone; transcribe locally.
    pick = choose_track({}, {"ru-orig": fmt(), "en": fmt()}, "ru")
    assert (pick.kind, pick.key) == ("auto", "ru-orig")
    assert not use_track(pick, "manual")


def test_any_policy_uses_automatic_captions_in_the_original_language():
    pick = choose_track({"en": fmt()}, {"ru-orig": fmt()}, "ru")
    assert use_track(pick, "any")


def test_off_policy_uses_no_track():
    for pick in (choose_track({"ru": fmt()}, {}, "ru"), choose_track({}, {"ru-orig": fmt()}, "ru")):
        assert not use_track(pick, "off")


def test_no_track_is_never_used():
    for policy in SUBTITLES:
        assert not use_track(None, policy)
