import numpy as np

from watchreel.audio import class_shares, label_window, merge_windows, ratios, spectral_flatness
from watchreel.report import AudioRegion
from watchreel.segments import RawSegment, annotation_class, assess_all, has_inner_loop, has_speech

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
