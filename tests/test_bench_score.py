"""Scoring functions of the benchmark on toy data: they decide every number in bench/RESULTS.md."""

import pytest

from bench import score


def test_normalize_text_drops_case_punctuation_and_yo():
    assert score.normalize_text("Ёлка, «Привет»!  Hello—World.") == "елка привет hello world"


def test_cer_counts_character_edits_over_reference_length():
    assert score.cer("abcd", "abcd") == 0.0
    assert score.cer("abcd", "abxd") == pytest.approx(0.25)
    assert score.cer("abcd", "") == 1.0
    assert score.cer("Привет, мир!", "привет мир") == 0.0  # normalized first
    assert score.cer("ab", "abab") == pytest.approx(1.0)  # insertions count, may exceed 1 in general


def test_wer_counts_word_edits():
    assert score.wer("the cat sat", "the cat sat") == 0.0
    assert score.wer("the cat sat", "the dog sat down") == pytest.approx(2 / 3)


def test_partial_distance_finds_the_best_window():
    assert score.partial_distance("cat", "the cat sat") == 0
    assert score.partial_distance("cat", "the cot sat") == 1
    assert score.partial_distance("", "anything") == 0


def test_line_found_tolerates_ocr_noise_and_joined_lines():
    items = ["Quarterly revenue grew 18 percernt | Next meeting on Friday", "noise"]
    assert score.line_found("Quarterly revenue grew 18 percent", items)
    assert score.line_found("Next meeting on Friday", items)
    assert not score.line_found("Only until the end of the week", items)


def test_text_recall_and_garbage_share():
    refs = ["Скидка тридцать процентов", "Ссылка в описании"]
    items = ["Скидка тридцать процентов", "в описании", "xq#@ 8f"]
    assert score.text_recall(refs, items) == pytest.approx(0.5)
    # "в описании" is a fragment of a reference line: not garbage. "xq#@ 8f" is.
    assert score.garbage_share(refs, items) == pytest.approx(1 / 3)
    assert score.garbage_share(refs, []) == 0.0


def test_speech_words_counts_only_what_is_given_as_speech():
    segments = [
        {"text": "Thanks for watching!", "class": "speech", "suspect": False},
        {"text": "Subtitles by Amara", "class": "speech", "suspect": True},
        {"text": "[Music]", "class": "music", "suspect": False},
    ]
    assert score.watchreel_speech_words(segments) == 3
    assert score.word_count("Thank you. Bye!") == 3


def test_flash_seen_in_frames_uses_pixel_check_results():
    flash = {"t": 5.0, "dur": 0.4, "text": "TIGER 4821"}
    assert score.flash_in_ocr(flash, [(5.0, 5.0, "tiger 4821")])
    assert score.flash_in_ocr(flash, [(4.0, 6.0, "TIGER4821")])  # spaces may be lost
    assert not score.flash_in_ocr(flash, [(5.0, 5.0, "TIGER")])
    assert not score.flash_in_ocr(flash, [(20.0, 21.0, "TIGER 4821")])  # wrong moment


def test_match_cuts_with_tolerance_and_dissolve_windows():
    truth = [{"kind": "cut", "t": 2.0}, {"kind": "dissolve", "start": 5.0, "end": 6.0}, {"kind": "cut", "t": 9.0}]
    detected = [2.1, 5.6, 7.5]
    m = score.match_cuts(truth, detected, tolerance=0.3)
    assert m["hard_found"] == 1 and m["hard_total"] == 2
    assert m["dissolve_found"] == 1 and m["dissolve_total"] == 1
    assert m["false"] == 1 and m["precision"] == pytest.approx(2 / 3)
    # one detection cannot satisfy two truth events
    m = score.match_cuts([{"kind": "cut", "t": 2.0}, {"kind": "cut", "t": 2.2}], [2.1])
    assert m["hard_found"] == 1


def test_cta_kinds_match():
    expected = {"kinds": ["code_word", "follow"], "code_word": "GUIDE"}
    found = [{"kind": "code_word", "code_word": "GUIDE"}, {"kind": "follow"}, {"kind": "comment"}]
    r = score.cta_match(expected, found)
    assert r == {"expected": 2, "found": 2, "code_word_ok": True}
    assert score.cta_match(expected, [{"kind": "code_word", "code_word": "guide"}])["code_word_ok"] is True
    assert score.cta_match(expected, [])["found"] == 0


def test_language_ok():
    assert score.language_ok({"language": "ru"}, {"language": "ru"})
    assert not score.language_ok({"language": "ru"}, {"language": "en"})
    # a mixed clip needs both languages reported and the mixed flag
    truth = {"language": "ru", "mixed": ["ru", "en"]}
    assert score.language_ok(truth, {"language": "ru", "languages": ["ru", "en"], "mixed": True})
    assert not score.language_ok(truth, {"language": "ru", "languages": ["ru"], "mixed": False})
    assert score.language_ok(truth, {"language": None}) is False


def test_text_table_shows_the_range_over_repeated_runs():
    from types import SimpleNamespace

    from bench import results

    truth = {"lines": ["Limited offer ends tonight", "Free shipping on every order"]}
    case = {"category": "text"}
    # Three runs of one tool: the same lines read, garbage in the second run only.
    out = {"seconds": 1.0, "ocr": [(0, 1, "Limited offer ends tonight")], "repeats": [{"ocr": [(0, 1, "Limited offer ends tonight"), (2, 3, "xq#@ 8f")]}, {"ocr": [(0, 1, "Limited offer ends tonight")]}]}
    s = results.score_case(case, truth, out)
    assert [(r["recall"], r["garbage"]) for r in s["runs"]] == [(0.5, 0.0), (0.5, 0.5), (0.5, 0.0)]
    scored = {"text_latin": {"category": "text", "truth": truth, "tools": {"mva": s}}}
    table = results.tables(scored, [SimpleNamespace(name="mva")])["text"]
    assert table[0] == "| clip | mva: recall · garbage (3 runs) |"
    assert table[2] == "| text_latin | 50% · 0–50% (1–2 items) |"
    assert table[3] == "| **mean** | **50%** · **0–50%** |"
    # One run: single numbers, as before.
    single = results.score_case(case, truth, {"ocr": [(0, 1, "Limited offer ends tonight")]})
    assert "runs" not in single
