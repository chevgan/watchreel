import shutil
import subprocess

import pytest

from watchreel.reel import build, count_cuts, find_mentions, misheard_sites
from watchreel.report import (
    Frame,
    Frames,
    Metadata,
    Ocr,
    OcrSpan,
    Report,
    Segment,
    SourceInfo,
    Transcript,
)


def make_report(duration=30.0, segments=(), spans=(), frame_times=()):
    return Report(
        source=SourceInfo(input="clip.mp4", kind="file"),
        metadata=Metadata(duration=duration),
        transcript=Transcript(source="whisper", segments=list(segments)),
        ocr=Ocr(engine="x", device="cpu", items=list(spans)),
        frames=Frames(dir="f", items=[Frame(t=t, path=f"f/frame_{i:03d}.jpg", reason="start" if i == 0 else "interval") for i, t in enumerate(frame_times)]),
    )


def seg(start, end, text, **kw):
    return Segment(start=start, end=end, text=text, **kw)


def span(start, end, text, parts=1):
    return OcrSpan(start=start, end=end, text=text, confidence=0.9, frames=1, parts=parts)


def test_hook_has_the_first_frame_and_no_copy_of_the_transcript():
    r = make_report(
        segments=[seg(0.2, 2.5, "Stop scrolling."), seg(2.8, 6.0, "Here is why.")],
        spans=[span(0.1, 2.0, "3 MISTAKES")],
        frame_times=[0.1, 1.0, 5.0],
    )
    reel = build(r, scenes=[], loop_similarity=None)
    assert reel.hook.first_frame == "f/frame_000.jpg"
    # What is said and shown in the first and last seconds is read from the transcript and the OCR.
    assert set(vars(reel.hook)) == {"first_frame", "first_frame_text", "speech_starts", "first_cut"}


def test_suspect_speech_is_left_out_of_speech_start_and_pace():
    r = make_report(segments=[seg(0.0, 2.0, "Thank you.", suspect=True, suspect_reasons=["non_speech_audio"]), seg(10.0, 40.0, " ".join(["word"] * 75))], duration=40.0)
    reel = build(r, scenes=[], loop_similarity=None)
    assert reel.hook.speech_starts == 10.0
    assert reel.speech_words == 75
    assert reel.words_per_minute == 150.0


def test_no_speech_gives_no_pace():
    reel = build(make_report(), scenes=[], loop_similarity=None)
    assert reel.speech_words == 0 and reel.words_per_minute is None
    r = make_report()
    r.reel = reel
    assert "**Speech pace:** no trusted speech" in r.to_markdown()


def test_pace_is_not_measured_for_languages_written_without_spaces():
    # Words are counted between spaces; Chinese has none, so 23 characters of speech would be one "word".
    r = make_report(segments=[seg(0.0, 4.0, "我们今天来聊一聊怎么剪辑短视频"), seg(4.2, 8.0, "第一步是先把素材整理好")])
    r.transcript.language = "zh"
    reel = build(r, scenes=[], loop_similarity=None)
    assert reel.words_per_minute is None and reel.hook.speech_starts == 0.0
    r.reel = reel
    md = r.to_markdown()
    assert "**Speech pace:** not measured: zh is written without spaces between words" in md
    assert "no trusted speech" not in md
    # The check goes by the language: tagged English, the same text gets a pace.
    r.transcript.language = "ja-JP"
    assert build(r, scenes=[], loop_similarity=None).words_per_minute is None
    r.transcript.language = "en"
    assert build(r, scenes=[], loop_similarity=None).words_per_minute == 15.0


def test_word_captions_are_not_measured_when_key_frames_are_too_far_apart():
    # Fragments are joined only within ocr.CAPTION_GAP_S (2 s). With the default 40 key frames a 100 s
    # reel has one every 2.5 s, so captions are read as single lines: that is no evidence of "no".
    speech = [seg(t, t + 2.4, f"word{t} word{t + 1}") for t in range(0, 100, 3)]
    sparse = [i * 2.5 for i in range(40)]
    r = make_report(duration=100.0, segments=speech, spans=[span(t, t, f"word{round(t)}") for t in sparse], frame_times=sparse)
    r.reel = build(r, scenes=[], loop_similarity=None)
    assert r.reel.caption_fragments == 0 and r.reel.word_captions is None
    assert "word-by-word captions: not measured (key frames about 2.5 s apart during speech" in r.to_markdown()
    # Frames 1 s apart could have joined fragments: none joined is a real "no".
    dense = [i * 1.0 for i in range(100)]
    r = make_report(duration=100.0, segments=speech, spans=[span(t, t, "logo") for t in dense], frame_times=dense)
    r.reel = build(r, scenes=[], loop_similarity=None)
    assert r.reel.word_captions is False and "word-by-word captions: no" in r.to_markdown()
    # Joined fragments are evidence whatever the gap.
    r = make_report(duration=100.0, segments=speech, spans=[span(0.0, 5.0, "word0 word1 word3 word4", parts=5)], frame_times=sparse)
    assert build(r, scenes=[], loop_similarity=None).word_captions is True
    # No OCR, or no trusted speech to match captions with: not measured either.
    r = make_report(duration=100.0, segments=speech, frame_times=dense)
    r.ocr = Ocr()
    r.reel = build(r, scenes=[], loop_similarity=None)
    assert r.reel.word_captions is None and "word-by-word captions: not measured (no OCR or no frames)" in r.to_markdown()
    r = make_report(duration=100.0, frame_times=dense)
    r.reel = build(r, scenes=[], loop_similarity=None)
    assert r.reel.word_captions is None and "not measured (no trusted speech to match captions with)" in r.to_markdown()


def test_cuts_ignore_weak_scores_and_merge_close_ones():
    # 0.18 is a dissolve or a motion-graphics transition: still an edit.
    scenes = [(1.0, 0.9), (1.25, 0.5), (4.0, 0.12), (10.0, 0.45), (20.0, 0.18)]
    assert count_cuts(scenes) == [1.0, 10.0, 20.0]
    reel = build(make_report(duration=30.0), scenes=scenes, loop_similarity=None)
    assert reel.cuts == [1.0, 10.0, 20.0]
    assert reel.cuts_per_10s == 1.0


def test_text_share_and_word_captions():
    r = make_report(
        duration=10.0,
        spans=[span(0.0, 4.0, "Well, maybe not just yet. Meteorologists look at", parts=6), span(8.0, 8.0, "logo")],
        frame_times=[0.0, 2.0, 4.0, 6.0, 8.0],
    )
    reel = build(r, scenes=[], loop_similarity=None)
    assert reel.on_screen_text_share == 0.8
    assert reel.caption_fragments == 6
    assert reel.word_captions is True


def test_loop_and_no_ending_or_calls_to_action():
    r = make_report(duration=30.0, segments=[seg(20.0, 24.0, "middle"), seg(26.0, 29.5, "Follow for part two!")], spans=[span(27.0, 29.0, "LINK IN BIO")])
    reel = build(r, scenes=[], loop_similarity=0.95)
    assert reel.loops is True and reel.loop_similarity == 0.95
    # The ending and what the viewer is asked to do are the reader's to find in the transcript and the OCR.
    assert not hasattr(reel, "ending") and not hasattr(reel, "cta")


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
def test_frame_similarity_tells_loop_from_cut(tmp_path):
    from watchreel.media import frame_similarity

    loop = tmp_path / "loop.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x240:d=4:r=25", "-pix_fmt", "yuv420p", str(loop)], check=True)
    cut = tmp_path / "cut.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x240:d=2:r=25",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:d=2:r=25",
            "-filter_complex", "[0][1]concat=n=2:v=1,format=yuv420p", str(cut),
        ],
        check=True,
    )
    assert frame_similarity(loop, 0.1, 3.9) > 0.95
    assert frame_similarity(cut, 0.1, 3.9) < 0.8


@needs_ffmpeg
def test_dark_frames_with_different_content_are_not_a_loop(tmp_path):
    from watchreel.media import frame_similarity

    video = tmp_path / "dark.mp4"
    dark = "lutyuv=y=val/5"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=s=320x240:d=2:r=25,{dark}",
            "-f", "lavfi", "-i", f"smptebars=s=320x240:d=2:r=25,{dark}",
            "-filter_complex", "[0][1]concat=n=2:v=1,format=yuv420p", str(video),
        ],
        check=True,
    )
    assert frame_similarity(video, 0.1, 3.9) < 0.9


def test_opening_facts_of_the_hook():
    r = make_report(
        segments=[seg(4.2, 6.0, "Late start.")],
        spans=[span(0.0, 1.5, "WAIT"), span(0.0, 0.5, "FOR IT"), span(2.0, 3.0, "later")],
        frame_times=[0.0, 2.0],
    )
    reel = build(r, scenes=[(1.2, 0.5), (5.0, 0.6)], loop_similarity=None)
    assert reel.hook.speech_starts == 4.2
    assert reel.hook.first_cut == 1.2
    assert reel.hook.first_frame_text == ["WAIT", "FOR IT"]
    # The Markdown says "trusted", as the field does: untranscribed speech before it is not counted.
    r.reel = reel
    assert "**Opening:** trusted speech starts at 4.2s · first cut at 1.2s" in r.to_markdown()


def test_opening_text_is_unknown_without_ocr_and_absent_facts_are_none():
    r = make_report(frame_times=[0.0])
    r.ocr = Ocr()
    reel = build(r, scenes=[], loop_similarity=None)
    assert reel.hook.first_frame_text is None
    assert reel.hook.speech_starts is None and reel.hook.first_cut is None


def test_pauses_are_counted_by_length():
    reel = build(make_report(), scenes=[], loop_similarity=None, pauses=[(1.0, 1.4), (3.0, 4.0), (6.0, 6.5), (8.0, 12.5)])
    p = reel.pauses
    assert p.count == 4 and p.total == 6.4
    assert (p.longest.start, p.longest.end) == (8.0, 12.5)
    assert p.by_length == {"0.3-0.7": 2, "0.7-1.5": 1, "1.5-3": 0, "3+": 1}


def test_no_audio_means_no_pauses_and_no_loudness():
    reel = build(make_report(), scenes=[], loop_similarity=None)
    assert reel.pauses is None and reel.loudness is None


def test_loudness_lands_in_the_reel():
    level = {"integrated_lufs": -14.2, "range_lu": 5.1, "true_peak_dbfs": -0.8}
    reel = build(make_report(), scenes=[], loop_similarity=None, pauses=[], loudness=level)
    assert reel.loudness.integrated_lufs == -14.2 and reel.loudness.true_peak_dbfs == -0.8
    assert reel.pauses.count == 0 and reel.pauses.longest is None


@pytest.mark.parametrize(
    ("text", "spoken", "found"),
    [
        ("Follow @nasa_hq. More on https://t.me/chan_x!", False, [("account", "@nasa_hq"), ("url", "https://t.me/chan_x")]),
        ("#space #ИИ #1", False, [("hashtag", "#space"), ("hashtag", "#ИИ")]),
        ("see watchreel.dev/docs and nasa.gov.", False, [("url", "watchreel.dev/docs"), ("url", "nasa.gov")]),
        ("write to me@example.com", False, []),
        ("built with Node.js and report.md", False, []),
        ("please visit librivox dot org", True, [("url", "librivox.org")]),
        ("заходи на watchreel точка ру", True, [("url", "watchreel.ru")]),
        ("please visit librivox dot org", False, []),
        ("Tap the red dot to start recording", True, []),
        ("the dot com bubble", True, []),
        ("Follow.me and Ok.so, Stand.by, Go.live", False, []),
        ("Use the pink dot app icon", True, []),
        ("join t.me/my_channel or www.example.co", False, [("url", "t.me/my_channel"), ("url", "www.example.co")]),
        # A log line cut off at the edge of the frame is not a link.
        ('GET /index.html HTTP/1.1" 200 15234 "http://www.e', False, []),
        ("see http://www.example.c and https://", False, []),
        ("https://regex101.com/r/abc, https://кто.рф/x, http://xn--80ak6aa92e.com", False, [("url", "https://regex101.com/r/abc"), ("url", "https://кто.рф/x"), ("url", "http://xn--80ak6aa92e.com")]),
        # Punctuation that is not ASCII right after the host is not part of the link.
        ("链接：https://example.com。欢迎", False, [("url", "https://example.com")]),
        ("Try https://lumalabs.ai—it is free, see https://example.com…", False, [("url", "https://lumalabs.ai"), ("url", "https://example.com")]),
        ("https://example.com:8080/a?b=1 and http://192.168.1.1", False, [("url", "https://example.com:8080/a?b=1")]),
    ],
)
def test_find_mentions(text, spoken, found):
    assert find_mentions(text, spoken) == found


def test_mentions_come_from_every_source_once():
    r = make_report(segments=[seg(5.0, 7.0, "Visit example dot com"), seg(8.0, 9.0, "again example.com")], spans=[span(2.0, 3.0, "@me")])
    r.metadata.title = "Tips #shorts"
    r.metadata.description = "Links: example.com @me #shorts"
    reel = build(r, scenes=[], loop_similarity=None)
    got = [(m.source, m.value, m.t) for m in reel.mentions]
    assert got == [
        ("title", "#shorts", None),
        ("description", "example.com", None),
        ("description", "@me", None),
        ("description", "#shorts", None),
        ("speech", "example.com", 5.0),
        ("text", "@me", 2.0),
    ]


def test_a_site_misheard_in_the_speech_gets_a_warning():
    r = make_report(
        segments=[seg(3.0, 6.0, "sign up on lamlabs.ai today"), seg(7.0, 9.0, "and see regex101.com")],
        spans=[span(2.0, 8.0, "app.lumalabs.ai/dream-machine"), span(7.0, 9.0, "regex101.com")],
    )
    r.metadata.description = "Free plan: lumalabs.com"
    reel = build(r, scenes=[], loop_similarity=None)
    assert [m.value for m in reel.mentions if m.source == "speech"] == ["lamlabs.ai", "regex101.com"]
    warnings = misheard_sites(reel.mentions)
    assert len(warnings) == 1
    assert '"lamlabs.ai" heard in the speech at 3.0 s looks like "lumalabs.ai" in the on-screen text' in warnings[0]


def test_a_misheard_site_under_a_two_part_ending_gets_a_warning():
    r = make_report(segments=[seg(1.0, 2.0, "go to lamlabs.co.uk")], spans=[span(1.0, 2.0, "www.lumalabs.co.uk")])
    (warning,) = misheard_sites(build(r, scenes=[], loop_similarity=None).mentions)
    assert '"lamlabs.co.uk" heard in the speech at 1.0 s looks like "lumalabs.co.uk"' in warning


@pytest.mark.parametrize(
    ("heard", "shown"),
    [
        ("example.com", "example.com"),  # the same site
        ("x.com", "t.me/x"),  # short names: two letters off is another site
        ("google.com", "github.com"),  # more than two letters off
        ("ab.io", "ac.io"),
        ("github.com", "gitlab.com"),  # two real sites, six letters, two letters apart
        ("notion.so", "notion.com"),  # the same name under another ending is another site
        ("bbc.co.uk", "abc.co.uk"),  # names under a two-part ending: three letters, no budget
    ],
)
def test_no_warning_for_the_same_or_another_site(heard, shown):
    r = make_report(segments=[seg(1.0, 2.0, f"go to {heard}")], spans=[span(1.0, 2.0, shown)])
    assert misheard_sites(build(r, scenes=[], loop_similarity=None).mentions) == []


@needs_ffmpeg
def test_loudness_of_a_tone(tmp_path):
    from watchreel.media import loudness

    audio = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=5", str(audio)], check=True)
    level = loudness(audio)
    assert -30 < level["integrated_lufs"] < -10
    assert level["true_peak_dbfs"] < 0


def test_parse_loudness_reads_silence_as_unknown():
    log = "[Parsed_ebur128_0 @ 0x1] Summary:\n\n  Integrated loudness:\n    I:         -70.0 LUFS\n  Loudness range:\n    LRA:         0.0 LU\n  True peak:\n    Peak:      -inf dBFS\n"
    from watchreel.media import parse_loudness

    assert parse_loudness(log) == {"integrated_lufs": -70.0, "range_lu": 0.0, "true_peak_dbfs": None}


def test_voice_pauses_need_a_clear_gap_between_voiced_frames():
    import numpy as np

    from watchreel.audio import voice_pauses

    frame = 512 / 16000
    probs = np.array([0.0] * 10 + [0.9] * 20 + [0.2] * 5 + [0.9] * 5 + [0.1] * 20 + [0.45] * 3 + [0.9] * 5 + [0.0] * 30, dtype=np.float32)
    # Silence before the first and after the last voice is not a pause; 5 frames (0.16 s) is too short.
    assert voice_pauses(probs) == [(round(40 * frame, 2), round(63 * frame, 2))]
    # Music only: no voice at all is not "no pauses".
    assert voice_pauses(np.full(100, 0.1, dtype=np.float32)) is None


def test_reel_markdown_gives_each_speech_segment_its_own_line():
    # The opening (first 3 s) and the ending (the ask) must be readable with their times,
    # which a merged 30 s line hides. A normal report still merges.
    segments = [seg(0.0, 3.0, "Stop scrolling."), seg(3.0, 5.5, "Here is why."), seg(5.6, 24.0, "The middle."), seg(25.0, 29.5, "Link in bio.")]
    r = make_report(segments=segments)
    merged = r.to_markdown().split("## Transcript\n")[1].splitlines()
    assert merged[0] == "[0:00–0:30] Stop scrolling. Here is why. The middle. Link in bio."
    r.reel = build(r, [], None)
    lines = r.to_markdown().split("## Transcript\n")[1].splitlines()
    assert lines[:4] == ["[0:00–0:03] Stop scrolling.", "[0:03–0:06] Here is why.", "[0:06–0:24] The middle.", "[0:25–0:30] Link in bio."]


def test_markdown_says_when_on_screen_text_was_not_read():
    # From 0.8.0 OCR runs only when asked: "not read" must not look like "no text on screen".
    r = make_report(segments=[seg(1.0, 2.0, "hello")], frame_times=[0.1, 1.0])
    r.reel = build(r, scenes=[], loop_similarity=None)
    assert "None read on the key frames." in r.to_markdown()
    r.ocr = Ocr()
    r.reel = build(r, scenes=[], loop_similarity=None)
    md = r.to_markdown()
    assert "## On-screen text\nNot read (run with --ocr, MCP ocr=true)" in md
    assert "- **Accounts, links, hashtags:** none found in the title, description and speech (on-screen text not read)" in md
    assert "- **On-screen text:** not measured" in md
