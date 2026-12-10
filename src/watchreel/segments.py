"""Honest transcript segments: what each one sounds like and whether to trust it.

Whisper is known to write fluent text over music and silence ("Thanks for
watching!", "Субтитры сделал DimaTorzok") and to loop on one phrase. Every
segment is therefore labeled with the audio class under it and checked
against several independent signals. Segments that look invented are kept
in the report but flagged ``suspect`` with the reasons, so a consumer can
drop them instead of quoting them as speech.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .audio import class_shares, region_confidence
from .report import AudioRegion, Segment, Word

MIN_SPEECH_SHARE = 0.3
NO_SPEECH_PROB = 0.6
COMPRESSION_RATIO = 2.4
LOW_LOGPROB = -1.0
LOOP_REPEATS = 3  # identical consecutive segments
INNER_REPEATS = 4  # same n-gram back to back inside one segment
# Speech with no text over it for at least this long is reported as untranscribed.
# Measured on 130 saved reports (benchmark clips, reels, a 28-minute talk): no
# correct transcript leaves 1.5 s or more of speech uncovered (pauses between
# sentences and timestamp drift are shorter), while every such stretch probed on
# a lossy transcript held a whole lost sentence. 2 s keeps a margin above that.
UNTRANSCRIBED_MIN_S = 2.0
# The same for a phrase the voice detector hears (Silero VAD, its own edges), when the
# classifier's speech around it is otherwise covered. Measured on the 161 saved reports
# with a Whisper transcript and the media at hand: on the 143 correct transcripts the
# longest such stretch is 0.61 s (a segment that ends before its last word does);
# stretches of 0.84 s or more appear only on transcripts known to have lost words.
# There most hold the lost words, but not all: of 8 short ones probed on a dubbed talk,
# 5 held words missing from the transcript and 2 were a segment ending 0.9 s early.
UNTRANSCRIBED_PHRASE_MIN_S = 0.8

# Text that only ever shows up as a recognizer artifact (subtitle credits
# memorized from training data). Matched as a substring of normalized text.
ARTIFACT_PHRASES = (
    "dimatorzok",
    "субтитры сделал",
    "субтитры создавал",
    "субтитры подготовил",
    "редактор субтитров",
    "корректор а егорова",
    "amara org",
    "subtitles by the amara",
    "untertitel im auftrag",
    "untertitel der amara",
    "sous titrage societe radio canada",
)

# Common sign-offs Whisper produces on silence or music, but a person can
# also really say them. Matched against the whole segment; a weak signal.
SIGN_OFF_PHRASES = {
    "продолжение следует",
    "спасибо за просмотр",
    "спасибо",
    "подписывайтесь на канал",
    "thanks for watching",
    "thank you for watching",
    "thank you",
    "thank you so much for watching",
    "please subscribe",
    "you",
    "bye",
}

_MUSIC_WORDS = ("music", "музык", "♪", "♫", "песня", "singing", "song")


@dataclass
class RawSegment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    # (start, end, text, probability) of each word, from local recognition only.
    words: list[tuple[float, float, str, float]] | None = None


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def annotation_class(text: str) -> str | None:
    """'[Music]', '(музыка)', '♪♪' -> 'music'; '[Applause]' -> 'noise'; speech -> None."""
    stripped = text.strip()
    if not stripped:
        return None
    if re.fullmatch(r"[♪♫\s]+", stripped):
        return "music"
    if re.fullmatch(r"[\[(（【][^\])）】]{1,40}[\])）】]", stripped):
        low = stripped.casefold()
        return "music" if any(w in low for w in _MUSIC_WORDS) else "noise"
    return None


def has_inner_loop(norm: str, repeats: int = INNER_REPEATS) -> bool:
    words = norm.split()
    for n in range(1, 5):
        for i in range(len(words) - n * repeats + 1):
            gram = words[i : i + n]
            if all(words[i + k * n : i + (k + 1) * n] == gram for k in range(1, repeats)):
                return True
    return False


def assess(seg: RawSegment, timeline: list[AudioRegion], recent: list[str], from_asr: bool) -> Segment:
    """Label one segment and decide whether it is suspect.

    `recent` holds the normalized text of the preceding segments (oldest
    first). `from_asr` is False for human or platform subtitles, which are
    not checked for hallucination.
    """
    text = seg.text.strip()
    norm = normalize(text)
    out = Segment(start=round(seg.start, 2), end=round(seg.end, 2), text=text)
    if seg.words is not None:
        out.words = [Word(round(a, 2), round(b, 2), w.strip(), round(p, 3)) for a, b, w, p in seg.words if w.strip()]
    if seg.avg_logprob is not None:
        out.text_confidence = round(math.exp(seg.avg_logprob), 3)

    marker = annotation_class(text)
    shares = class_shares(timeline, seg.start, seg.end) if timeline else {}
    if marker:
        out.cls = marker
        out.confidence = 0.8
    elif shares:
        out.cls = max(shares, key=lambda c: shares[c])
        out.confidence = round(shares[out.cls] * region_confidence(timeline, seg.start, seg.end, out.cls), 3)
    else:
        out.cls, out.confidence = "speech", 0.5  # no audio analysis to check against

    if not from_asr or marker:
        return out

    strong, weak = [], []
    if shares and shares.get("speech", 0.0) < MIN_SPEECH_SHARE:
        strong.append("non_speech_audio")
    if seg.compression_ratio is not None and seg.compression_ratio > COMPRESSION_RATIO:
        strong.append("compression_ratio")
    if has_inner_loop(norm) or (len(recent) >= LOOP_REPEATS - 1 and all(r == norm for r in recent[-(LOOP_REPEATS - 1) :])):
        strong.append("repetition")
    if any(p in norm for p in ARTIFACT_PHRASES):
        strong.append("known_artifact")
    if norm in SIGN_OFF_PHRASES:
        weak.append("sign_off_phrase")
    if seg.no_speech_prob is not None and seg.no_speech_prob > NO_SPEECH_PROB:
        weak.append("no_speech_prob")
    if seg.avg_logprob is not None and seg.avg_logprob < LOW_LOGPROB:
        weak.append("low_text_confidence")
    if not norm:
        strong.append("empty")

    if strong or len(weak) >= 2:
        out.suspect = True
        out.suspect_reasons = strong + weak
    return out


def assess_all(raw: list[RawSegment], timeline: list[AudioRegion], from_asr: bool) -> list[Segment]:
    out, recent = [], []
    for seg in raw:
        out.append(assess(seg, timeline, recent, from_asr))
        recent.append(normalize(seg.text))
    return out


def has_speech(segments: list[Segment]) -> bool:
    return any(s.cls == "speech" and not s.suspect and s.text for s in segments)


def _uncovered(spans: list[tuple[float, float]], covered: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of each span that no covered interval overlaps (`covered` sorted by start)."""
    out = []
    for a, b in spans:
        t = a
        for start, end in covered:
            if end <= t or start >= b:
                continue
            if start > t:
                out.append((t, start))
            t = max(t, end)
        if b > t:
            out.append((t, b))
    return out


def _covered(segments: list[Segment] | list[RawSegment]) -> list[tuple[float, float]]:
    # Any segment with text covers its time, suspect or not: that time is
    # already reported, with its doubts.
    return sorted((s.start, s.end) for s in segments if s.text.strip())


def untranscribed_speech(segments: list[Segment], timeline: list[AudioRegion], min_s: float = UNTRANSCRIBED_MIN_S) -> list[tuple[float, float]]:
    """Stretches of at least `min_s` that sound like speech and have no text over them."""
    speech = [(r.start, r.end) for r in timeline if r.cls == "speech"]
    return [(a, b) for a, b in _uncovered(speech, _covered(segments)) if b - a >= min_s]


def untranscribed_phrases(
    segments: list[Segment] | list[RawSegment], phrases: list[tuple[float, float]], timeline: list[AudioRegion], min_s: float = UNTRANSCRIBED_PHRASE_MIN_S
) -> list[tuple[float, float]]:
    """Parts of voice-detector phrases with no text over them and at least `min_s` of classifier speech.

    The classifier works on half-second windows and calls a short phrase
    between two others part of one long stretch of speech, so a lost phrase of
    a second never shows up as a gap there. Silero VAD phrases have the
    phrase's own edges; requiring classifier speech under them keeps a voice
    the detector hears in music from counting.
    """
    speech = [(r.start, r.end) for r in timeline if r.cls == "speech"]
    out = []
    for a, b in _uncovered(phrases, _covered(segments)):
        if sum(max(0.0, min(b, d) - max(a, c)) for c, d in speech) >= min_s:
            out.append((a, b))
    return out


def mark_untranscribed(
    segments: list[Segment], timeline: list[AudioRegion], phrases: list[tuple[float, float]] | None = None
) -> tuple[list[Segment], list[tuple[float, float]]]:
    """Add an empty-text speech segment over every stretch of speech nobody transcribed.

    `phrases` are the voice detector's phrases in seconds, when there are any.
    """
    gaps: list[tuple[float, float]] = []
    for a, b in sorted(untranscribed_speech(segments, timeline) + untranscribed_phrases(segments, phrases or [], timeline)):
        if gaps and a <= gaps[-1][1]:
            gaps[-1] = (gaps[-1][0], max(gaps[-1][1], b))
        else:
            gaps.append((a, b))
    marks = [Segment(start=round(a, 2), end=round(b, 2), text="", cls="speech", confidence=round(region_confidence(timeline, a, b, "speech"), 3)) for a, b in gaps]
    return sorted(segments + marks, key=lambda s: s.start), gaps
