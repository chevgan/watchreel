import numpy as np

from watchreel.audio import (
    class_shares,
    label_window,
    merge_windows,
    ratios,
    spectral_flatness,
)
from watchreel.report import Audio, AudioRegion, Report, Segment, SourceInfo, Transcript
from watchreel.segments import (
    RawSegment,
    annotation_class,
    assess_all,
    has_inner_loop,
    has_speech,
    mark_untranscribed,
    untranscribed_phrases,
    untranscribed_speech,
)

SPEECH_THEN_MUSIC = [AudioRegion(0, 10, "speech", 0.9), AudioRegion(10, 20, "music", 0.8), AudioRegion(20, 25, "silence", 1.0)]


def raw(start, end, text, **kw):
    kw.setdefault("avg_logprob", -0.2)
    kw.setdefault("no_speech_prob", 0.05)
    kw.setdefault("compression_ratio", 1.4)
    return RawSegment(start, end, text, **kw)


def test_clean_speech_segment_is_trusted():
    [seg] = assess_all([raw(1, 4, "Привет, это Claude Code.")], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.cls == "speech" and not seg.suspect and seg.suspect_reasons == []
    assert 0.85 < seg.confidence <= 0.9
    assert seg.text_confidence == round(np.exp(-0.2), 3)


def test_text_over_music_is_suspect():
    [seg] = assess_all([raw(11, 15, "Thank you for watching!")], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.cls == "music" and seg.suspect
    assert "non_speech_audio" in seg.suspect_reasons


def test_text_over_silence_is_suspect():
    [seg] = assess_all([raw(20.5, 24, "Продолжение следует...")], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.cls == "silence" and seg.suspect
    assert {"non_speech_audio", "sign_off_phrase"} <= set(seg.suspect_reasons)


def test_known_artifact_is_suspect_even_over_speech():
    [seg] = assess_all([raw(2, 5, "Субтитры сделал DimaTorzok")], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.suspect and seg.suspect_reasons == ["known_artifact"]


def test_sign_off_alone_over_speech_is_not_suspect():
    [seg] = assess_all([raw(2, 5, "Спасибо за просмотр!")], SPEECH_THEN_MUSIC, from_asr=True)
    assert not seg.suspect


def test_two_weak_signals_make_suspect():
    [seg] = assess_all([raw(2, 5, "что-то", no_speech_prob=0.8, avg_logprob=-1.5)], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.suspect and set(seg.suspect_reasons) == {"no_speech_prob", "low_text_confidence"}


def test_high_compression_ratio_is_suspect():
    [seg] = assess_all([raw(2, 5, "la la la", compression_ratio=3.1)], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.suspect and "compression_ratio" in seg.suspect_reasons


def test_repetition_loop_across_segments():
    segs = assess_all([raw(i, i + 1, "I'm going to go.") for i in range(4)], SPEECH_THEN_MUSIC, from_asr=True)
    assert [s.suspect for s in segs] == [False, False, True, True]
    assert "repetition" in segs[2].suspect_reasons


def test_repetition_inside_segment():
    assert has_inner_loop("да да да да")
    assert has_inner_loop("go to the go to the go to the go to the store")
    assert not has_inner_loop("да да да нет")
    [seg] = assess_all([raw(1, 5, "the end the end the end the end")], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.suspect


def test_subtitles_are_not_flagged_but_still_classified():
    [seg] = assess_all([raw(11, 15, "la la la", compression_ratio=5)], SPEECH_THEN_MUSIC, from_asr=False)
    assert seg.cls == "music" and not seg.suspect


def test_annotation_markers():
    assert annotation_class("[Music]") == "music"
    assert annotation_class("[Музыка]") == "music"
    assert annotation_class("♪♪") == "music"
    assert annotation_class("[Applause]") == "noise"
    assert annotation_class("hello [laughs]") is None
    [seg] = assess_all([raw(11, 15, "[Music]")], SPEECH_THEN_MUSIC, from_asr=True)
    assert seg.cls == "music" and not seg.suspect


def test_has_speech():
    segs = assess_all([raw(11, 15, "Thank you."), raw(20, 24, "you")], SPEECH_THEN_MUSIC, from_asr=True)
    assert not has_speech(segs)
    segs = assess_all([raw(1, 4, "Real words here")], SPEECH_THEN_MUSIC, from_asr=True)
    assert has_speech(segs)


def test_speech_without_text_is_found():
    # Luna's clip on v0.4: speech all through 0-34 s, text only on the Russian parts.
    timeline = [AudioRegion(0, 34.01, "speech", 0.78)]
    segs = assess_all([raw(0, 8.8, "Его зовут Илья Суцкевер."), raw(16.46, 25.98, "12-й год."), raw(30.0, 33.54, "You open telegram.")], timeline, from_asr=True)
    assert untranscribed_speech(segs, timeline) == [(8.8, 16.46), (25.98, 30.0)]
    # A short pause between sentences and the 0.5 s tail are not lost speech.
    assert untranscribed_speech(segs, timeline, min_s=5.0) == [(8.8, 16.46)]


def test_only_speech_regions_count_as_untranscribed():
    # 10-20 s is music and 20-25 s silence: nothing to transcribe there.
    segs = assess_all([raw(1, 9.5, "Real words here")], SPEECH_THEN_MUSIC, from_asr=True)
    assert untranscribed_speech(segs, SPEECH_THEN_MUSIC) == []
    assert untranscribed_speech([], SPEECH_THEN_MUSIC) == [(0, 10)]
    assert untranscribed_speech([], []) == []


def test_suspect_text_covers_its_time_and_empty_text_does_not():
    timeline = [AudioRegion(0, 10, "speech", 0.9)]
    looped = assess_all([raw(0, 10, "да да да да да да")], timeline, from_asr=True)
    assert looped[0].suspect and untranscribed_speech(looped, timeline) == []
    assert untranscribed_speech([Segment(0, 10, "  ")], timeline) == [(0, 10)]


def test_untranscribed_speech_gets_an_empty_segment_in_time_order():
    timeline = [AudioRegion(0, 20, "speech", 0.8)]
    segs = assess_all([raw(0, 5, "Первая фраза."), raw(12, 20, "Last one.")], timeline, from_asr=True)
    marked, gaps = mark_untranscribed(segs, timeline)
    assert gaps == [(5, 12)]
    assert [(s.start, s.end, s.text) for s in marked] == [(0, 5, "Первая фраза."), (5, 12, ""), (12, 20, "Last one.")]
    gap = marked[1]
    assert gap.cls == "speech" and not gap.suspect and gap.confidence == 0.8
    assert not has_speech([gap])
    assert mark_untranscribed(segs[:1], [AudioRegion(0, 5, "speech", 0.8)]) == (segs[:1], [])


def test_a_short_phrase_left_without_text_is_found():
    # o1TNt71Bk8M on 0.4.1: "No worries." (12.4-13.6 s) between two Russian sentences got no text;
    # the classifier calls 13.5-14.5 s music, so it saw only 1.26 s of speech with no text.
    timeline = [AudioRegion(9.5, 13.5, "speech", 0.84), AudioRegion(13.5, 14.5, "music", 0.6), AudioRegion(14.5, 17, "speech", 0.9)]
    segs = assess_all([raw(9.74, 12.24, "Не беспокойся об этом."), raw(14.24, 16.94, "Никаких беспокойств.")], timeline, from_asr=True)
    phrases = [(9.7, 12.2), (12.24, 13.76), (14.2, 17.0)]
    assert untranscribed_speech(segs, timeline) == []
    assert untranscribed_phrases(segs, phrases, timeline) == [(12.24, 13.76)]
    marked, gaps = mark_untranscribed(segs, timeline, phrases)
    assert gaps == [(12.24, 13.76)] and [s.text for s in marked] == ["Не беспокойся об этом.", "", "Никаких беспокойств."]


def test_timestamp_drift_and_voice_over_music_are_not_lost_speech():
    timeline = [AudioRegion(0, 6, "speech", 0.9), AudioRegion(6, 10, "music", 0.9)]
    segs = assess_all([raw(0.0, 5.12, "Most people never learn this simple trick save this video for later")], timeline, from_asr=True)
    # The voice detector hears the last word until 5.73 s: 0.61 s past the segment end.
    assert untranscribed_phrases(segs, [(0.2, 5.73)], timeline) == []
    # It also hears a voice in the music at 6.5-8 s; the classifier says music.
    assert untranscribed_phrases(segs, [(0.2, 5.0), (6.5, 8.0)], timeline) == []
    # A long gap and a short one are both marked, once each.
    long_gap = [AudioRegion(0, 20, "speech", 0.8)]
    segs = assess_all([raw(0, 5, "Первая фраза."), raw(12, 15, "Вторая."), raw(16.2, 20, "Last one.")], long_gap, from_asr=True)
    _, gaps = mark_untranscribed(segs, long_gap, [(0, 4.9), (5.5, 11.0), (15.0, 16.2)])
    assert gaps == [(5, 12), (15.0, 16.2)]


def test_markdown_says_speech_was_not_transcribed():
    timeline = [AudioRegion(0, 20, "speech", 0.8)]
    segs, _ = mark_untranscribed(assess_all([raw(0, 5, "Первая фраза."), raw(12, 20, "Last one.")], timeline, from_asr=True), timeline)
    report = Report(source=SourceInfo(input="clip.mp4", kind="file"), has_speech=True, transcript=Transcript(source="whisper", language="ru", segments=segs), audio=Audio(True, {"speech": 1.0}, timeline))
    lines = report.to_markdown().split("## Transcript\n")[1].splitlines()
    assert lines[:3] == ["[0:00–0:05] Первая фраза.", "[0:05–0:12] (speech, not transcribed)", "[0:12–0:20] Last one."]


def test_class_shares_and_ratios():
    shares = class_shares(SPEECH_THEN_MUSIC, 8, 12)
    assert shares == {"speech": 0.5, "music": 0.5}
    assert ratios(SPEECH_THEN_MUSIC) == {"speech": 0.4, "music": 0.4, "noise": 0.0, "silence": 0.2}


def test_window_labels():
    assert label_window({"db": -70, "flatness": 0.5, "vad": 0.0})[0] == "silence"
    assert label_window({"db": -20, "flatness": 0.5, "vad": 0.9})[0] == "speech"
    assert label_window({"db": -20, "flatness": 0.02, "vad": 0.05})[0] == "music"
    assert label_window({"db": -20, "flatness": 0.7, "vad": 0.05})[0] == "noise"


def test_merge_windows_absorbs_short_blips():
    labels = [("speech", 0.9)] * 6 + [("silence", 1.0)] + [("speech", 0.9)] * 4 + [("music", 0.7)] * 6
    regions = merge_windows(labels, duration=8.5)
    assert [(r.cls, r.start, r.end) for r in regions] == [("speech", 0.0, 5.5), ("music", 5.5, 8.5)]
    assert regions[0].confidence < 0.9  # the absorbed blip counts against it


def test_spectral_flatness_tone_vs_noise():
    t = np.arange(8000) / 16000
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    noise = np.random.default_rng(0).normal(0, 0.3, 8000)
    assert spectral_flatness(tone) < 0.05
    assert spectral_flatness(noise) > 0.4
