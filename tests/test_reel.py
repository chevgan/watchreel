import shutil
import subprocess

import pytest

from watchreel.reel import build, count_cuts, find_cta, find_mentions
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


def test_hook_window_has_opening_speech_text_and_first_frame():
    r = make_report(
        segments=[seg(0.2, 2.5, "Stop scrolling."), seg(2.8, 6.0, "Here is why."), seg(7.0, 9.0, "Later.")],
        spans=[span(0.1, 2.0, "3 MISTAKES"), span(5.0, 6.0, "later text")],
        frame_times=[0.1, 1.0, 5.0],
    )
    reel = build(r, scenes=[], loop_similarity=None)
    assert [s.text for s in reel.hook.speech] == ["Stop scrolling.", "Here is why."]
    assert reel.hook.text == ["3 MISTAKES"]
    assert reel.hook.first_frame == "f/frame_000.jpg"


def test_suspect_speech_is_left_out_of_windows_and_pace():
    r = make_report(segments=[seg(0.0, 2.0, "Thank you.", suspect=True, suspect_reasons=["non_speech_audio"]), seg(10.0, 40.0, " ".join(["word"] * 75))], duration=40.0)
    reel = build(r, scenes=[], loop_similarity=None)
    assert reel.hook.speech == []
    assert reel.speech_words == 75
    assert reel.words_per_minute == 150.0


def test_no_speech_gives_no_pace():
    reel = build(make_report(), scenes=[], loop_similarity=None)
    assert reel.speech_words == 0 and reel.words_per_minute is None


def test_call_to_action_split_between_subtitle_cues_is_found():
    # The auto-subtitle cues of a real YouTube short cut the sentence in two.
    r = make_report(
        duration=62.0,
        segments=[seg(56.0, 58.0, ">> Good thing he doesn't have one. Want to"), seg(58.0, 60.0, "make videos like this? Everything I use"), seg(60.0, 64.0, "is on my Telegram. Link in bio.")],
    )
    cta = [(c.t, c.kind, c.phrase, c.in_ending) for c in build(r, scenes=[], loop_similarity=None).cta]
    assert (58.0, "channel", "Everything I use is on my Telegram", True) in cta
    assert (60.0, "link", "Link in bio", True) in cta
    # Another real short: "залетай в" | "чёрный ящик" in two cues.
    r = make_report(duration=113.0, segments=[seg(110.0, 112.0, "Хочешь делать такие ролики - залетай в"), seg(112.0, 115.0, "чёрный ящик.")])
    assert [(c.kind, c.phrase) for c in build(r, scenes=[], loop_similarity=None).cta] == [("channel", "залетай в чёрный ящик")]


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


def test_ending_window_and_loop():
    r = make_report(duration=30.0, segments=[seg(20.0, 24.0, "middle"), seg(26.0, 29.5, "Follow for part two!")], spans=[span(27.0, 29.0, "LINK IN BIO")])
    reel = build(r, scenes=[], loop_similarity=0.95)
    assert (reel.ending.start, reel.ending.end) == (25.0, 30.0)
    assert [s.text for s in reel.ending.speech] == ["Follow for part two!"]
    assert reel.ending.text == ["LINK IN BIO"]
    assert reel.loops is True and reel.loop_similarity == 0.95
    kinds = {(c.kind, c.source) for c in reel.cta}
    assert ("follow", "speech") in kinds and ("link", "text") in kinds
    assert all(c.in_ending for c in reel.cta)


@pytest.mark.parametrize(
    ("text", "kind", "code_word"),
    [
        ("Comment GUIDE and I'll send it to you", "code_word", "GUIDE"),
        ("Let me know in the comments", "comment", None),
        ("Comment below what you think", "comment", None),
        ("Leave a comment if this helped", "comment", None),
        ("Drop a comment and tell me", "comment", None),
        ("link in bio", "link", None),
        ("Subscribe for more", "subscribe", None),
        ("Пиши в комментариях, что думаешь", "comment", None),
        ("Оставь коммент, если было полезно", "comment", None),
        ("Жду вас в комментах", "comment", None),
        ("Подписывайся!", "subscribe", None),
        ("Напиши «ИИ» в комментариях", "code_word", "ИИ"),
        ("Пиши кодовое слово БОТ в директ", "code_word", "БОТ"),
        ("Пиши YouTube в комментариях, пришлю скилл", "code_word", "YouTube"),
        ("Comment guide below and I'll DM you", "code_word", "guide"),
        ("Ссылка в профиле", "link", None),
        ("Сохрани, чтобы не потерять", "save", None),
        # Endings of real reels that v0.3 missed.
        ("Хочешь делать такие ролики - залетай в чёрный ящик.", "channel", None),
        ("Want to make videos like this? Everything I use is on my Telegram. Link in bio.", "channel", None),
        ("Want to make videos like this? Everything I use is on my Telegram. Link in bio.", "link", None),
        ("Заходи в мой телеграм, там все промпты", "channel", None),
        ("Переходи в телеграм-канал, ссылка в описании", "channel", None),
        ("Все промпты лежат в моём телеграме", "channel", None),
        ("Подробности в нашем закрытом канале", "channel", None),
        ("Вступай в клуб, пока открыт набор", "channel", None),
        ("Join my Discord for the templates", "channel", None),
        ("Join us on Telegram", "channel", None),
        ("All the prompts are in my newsletter", "channel", None),
        ("Head over to my channel for part two", "channel", None),
        ("Переходи по ссылке в профиле", "link", None),
        ("For more information or to volunteer, please visit librivox dot org", "link", None),
        ("Visit our website for the full recipe", "link", None),
        ("Заходи на мой сайт", "link", None),
        ("Подписывайся на мой канал", "subscribe", None),
        # The ending of a real reel that 0.4.3 missed (YouTube dxyXE2eu-AA).
        ("Because books don't teach you everything. So come and get StreetSmart.", "offer", None),
        ("Check it out, link in bio", "offer", None),
        ("Sign up today and get the first lesson free", "offer", None),
        ("Записывайтесь на курс, пока есть места", "offer", None),
        ("Забирай бесплатный гайд по нейросетям", "offer", None),
    ],
)
def test_cta_phrases(text, kind, code_word):
    found = find_cta(text)
    assert any(k == kind and w == code_word for k, _, w in found), found


@pytest.mark.parametrize(
    "text",
    [
        "We follow the data.",
        "Это подписание договора было в 2019",
        "The comet passed by",
        # Instructions and plain speech that use the same verbs and nouns.
        "Заходи в настройки телеграма и включи тёмную тему",
        "Переходи к следующему шагу",
        "Он вступил в партию в 1990 году",
        "Потом заходи в браузер и открывай сайт",
        "Я рассказывал об этом в канале на прошлой неделе",
        "Все мы были в моём возрасте",
        "I joined the army at eighteen",
        "Welcome, join the club",
        "We need to join the tables first",
        "Everything is on the table",
        "All the code is in my head",
        "Go to settings and turn it off",
        "The channel is two meters deep",
        "We visited Paris last year and I want to visit Rome next",
        "Visit the doctor if it hurts",
        "I could not get it to work",
        "Попробуй сделать то же самое в Excel",
        "Забирай детей из школы в три",
        "We checked the logs out of curiosity",
        # The noun, not a request (TikTok 7714103616696667423).
        "Who's most likely to respond to the comment section?",
        "Hi, comment section.",
        "I read every comment you leave",
        "No comment on that one",
        # Instagram's own comment screen, recorded in a reel (DfeCnF1O6U_).
        "Комментарии",
        "Комментариев пока нет",
        "Он оставил комментарий под постом",
    ],
)
def test_cta_ignores_plain_text(text):
    assert find_cta(text) == []


def test_pronoun_is_not_a_code_word():
    assert [k for k, _, _ in find_cta("Напиши мне в директ")] == ["dm"]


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
