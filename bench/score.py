"""Metrics. Pure functions on plain data, so every number in RESULTS.md can be checked by hand.

Text is compared after `normalize_text` (casefold, "ё" as "е", punctuation
removed, spaces collapsed). Nothing here calls a model.
"""

from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    return len(normalize_text(text).split())


def _edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate: edits (spaces included) over reference length, after normalization."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    return _edit_distance(ref, hyp) / len(ref) if ref else float(bool(hyp))


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_text(reference).split(), normalize_text(hypothesis).split()
    return _edit_distance(ref, hyp) / len(ref) if ref else float(bool(hyp))


def partial_distance(needle: str, hay: str) -> int:
    """Fewest edits that turn `needle` into some substring of `hay` (free start and end in `hay`)."""
    prev = [0] * (len(hay) + 1)
    for i, x in enumerate(needle, 1):
        cur = [i]
        for j, y in enumerate(hay, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return min(prev)


LINE_TOLERANCE = 0.2  # share of a line's characters OCR may get wrong and still count


def _contains(hay: str, needle: str, tolerance: float = LINE_TOLERANCE) -> bool:
    n, h = normalize_text(needle), normalize_text(hay)
    return bool(n) and partial_distance(n, h) <= tolerance * len(n)


def line_found(reference: str, items: list[str]) -> bool:
    """A reference line counts as read if some OCR item contains it, up to 20 % of its characters wrong."""
    return any(_contains(item, reference) for item in items)


def text_recall(references: list[str], items: list[str]) -> float:
    return sum(line_found(r, items) for r in references) / len(references) if references else 0.0


def garbage_share(references: list[str], items: list[str]) -> float:
    """Share of OCR items that are neither a reference line nor a piece of one (2+ characters).

    A caption fragment ("в описании" of "Ссылка в описании") is not garbage; a
    misread of the background is.
    """
    items = [i for i in items if len(normalize_text(i).replace(" ", "")) >= 2]
    if not items:
        return 0.0
    garbage = 0
    for item in items:
        if any(_contains(item, r) or _contains(r, item) for r in references):
            continue
        garbage += 1
    return garbage / len(items)


def watchreel_speech_words(segments: list[dict]) -> int:
    """Words watchreel gives as trusted speech: class speech and not suspect."""
    return sum(word_count(s["text"]) for s in segments if s.get("class") == "speech" and not s.get("suspect"))


FLASH_SLACK_S = 1.0  # tools that round OCR times to whole seconds still get credit


def flash_in_ocr(flash: dict, items: list[tuple[float, float, str]], slack: float = FLASH_SLACK_S) -> bool:
    """The flashed text was read (spaces ignored) by OCR at about the moment it was on screen."""
    want = normalize_text(flash["text"]).replace(" ", "")
    lo, hi = flash["t"] - slack, flash["t"] + flash["dur"] + slack
    return any(s <= hi and e >= lo and want in normalize_text(text).replace(" ", "") for s, e, text in items)


def match_cuts(truth: list[dict], detected: list[float], tolerance: float = 0.3) -> dict:
    """Match detected cut times to known edits; each detection explains at most one edit.

    Hard cuts match within `tolerance` s; a dissolve matches anywhere in its
    window widened by `tolerance`.
    """
    free = sorted(detected)
    out = {"hard_found": 0, "hard_total": 0, "dissolve_found": 0, "dissolve_total": 0}
    for event in sorted(truth, key=lambda e: e.get("t", e.get("start"))):
        lo, hi = (event["t"] - tolerance, event["t"] + tolerance) if event["kind"] == "cut" else (event["start"] - tolerance, event["end"] + tolerance)
        key = "hard" if event["kind"] == "cut" else "dissolve"
        out[f"{key}_total"] += 1
        hit = next((d for d in free if lo <= d <= hi), None)
        if hit is not None:
            free.remove(hit)
            out[f"{key}_found"] += 1
    matched = len(detected) - len(free)
    out["false"] = len(free)
    out["precision"] = matched / len(detected) if detected else None
    return out


def cta_match(expected: dict, found: list[dict]) -> dict:
    kinds = {f["kind"] for f in found}
    words = {(f.get("code_word") or "").casefold() for f in found if f["kind"] == "code_word"}
    want = expected.get("code_word")
    return {
        "expected": len(expected["kinds"]),
        "found": sum(k in kinds for k in expected["kinds"]),
        "code_word_ok": None if not want else want.casefold() in words,
    }


def language_ok(truth: dict, got: dict) -> bool:
    """Main language right; for a mixed clip also every language listed and the mix flagged."""
    if got.get("language") != truth["language"]:
        return False
    if truth.get("mixed"):
        return bool(got.get("mixed")) and set(truth["mixed"]) <= set(got.get("languages") or [])
    return True
