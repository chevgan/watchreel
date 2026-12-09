"""Reel mode: deterministic facts about a short vertical video.

Only measurements and pattern matches: the hook window, cuts, speech pace,
how much of the time there is text on screen, word-by-word captions, the
ending, the @accounts, links and hashtags, and whether the video loops. What
the viewer is asked to do, and why a reel works, is for the reader (an agent
with the watchreel skill) to tell from the ending and the transcript; nothing
here calls a model.
"""

from __future__ import annotations

import re

from .report import (
    Hook,
    Loudness,
    Mention,
    Pauses,
    Reel,
    ReelWindow,
    Report,
    Said,
    Span,
)

HOOK_S = 3.0
ENDING_S = 5.0
CUT_MIN_SCORE = 0.15  # ffmpeg scene score (frames compared at 4 fps) that counts as an edit; dissolves score 0.15-0.25
CUT_MERGE_S = 0.5  # scores this close together are one cut (a fast pan scores on several frames)
WORD_CAPTION_MIN_FRAGMENTS = 5
LOOP_SIMILARITY = 0.9
PAUSE_BUCKETS = (("0.3-0.7", 0.7), ("0.7-1.5", 1.5), ("1.5-3", 3.0), ("3+", float("inf")))

# @accounts, links and hashtags: where a video sends the viewer.
# Any of these after a dot in a full URL or a domain with a path ("t.me/channel", "bit.ly/x");
# a bare domain or a spoken one only with the _BARE_TLD, so "Follow.me", "Ok.so", "Stand.by",
# "Go.live" and "the red dot to start" are not links.
_TLD = r"(?:com|org|net|io|ru|kz|by|ua|me|co|tv|app|dev|ai|gg|ly|link|info|shop|store|site|online|xyz|so|to|uk|de|eu|us|fm|pro|gov|edu|tech|live)"
_BARE_TLD = r"(?:com|org|net|io|ru|kz|ua|tv|dev|ai|gg|info|shop|store|site|online|xyz|uk|eu|fm|pro|gov|edu|tech)"
_ACCOUNT = re.compile(r"(?<![\w.@/])@([A-Za-z0-9_](?:[A-Za-z0-9_.]{0,28}[A-Za-z0-9_])?)")
_URL = re.compile(
    rf"(?i)\bhttps?://[^\s<>\"'«»]+"
    rf"|(?<![\w@.-])(?:www\.)(?:[a-z0-9-]+\.)+{_TLD}\b(?:/[^\s<>\"'«»]*)?"
    rf"|(?<![\w@.-])(?:[a-z0-9-]+\.)+{_TLD}/[^\s<>\"'«»]*"
    rf"|(?<![\w@.-])(?:[a-z0-9-]+\.)+{_BARE_TLD}\b(?![\w-]|\.\w)"
)
_HASHTAG = re.compile(r"(?<![\w&#/])#(\w*[^\W\d_]\w*)")
# A Latin name before "dot" / «точка»: "librivox dot org", «watchreel точка ру»; not "the dot com bubble".
_SPOKEN_DOT = re.compile(rf"(?i)\b(?!(?:the|a|an|this|that|my|your|our|his|her|its|their|red|blue|green|black|white|pink|little)\b)([a-z0-9-]+)\s+(?:dot|точка)\s+({_BARE_TLD}|ру|ком|орг|кз)\b")
_SPOKEN_TLD = {"ру": "ru", "ком": "com", "орг": "org", "кз": "kz"}

def find_mentions(text: str, spoken: bool = False) -> list[tuple[str, str]]:
    """(kind, value) of every @account, link and #hashtag in `text`; `spoken` also reads "name dot com"."""
    if spoken:
        text = _SPOKEN_DOT.sub(lambda m: f"{m.group(1)}.{_SPOKEN_TLD.get(m.group(2).lower(), m.group(2))}", text)
    found = [(m.start(), "account", "@" + m.group(1)) for m in _ACCOUNT.finditer(text)]
    found += [(m.start(), "url", m.group(0).rstrip(".,;:!?)]}")) for m in _URL.finditer(text)]
    found += [(m.start(), "hashtag", "#" + m.group(1)) for m in _HASHTAG.finditer(text)]
    return [(kind, value) for _, kind, value in sorted(found)]


def _mentions(report: Report, said: list[Said]) -> list[Mention]:
    out: list[Mention] = []
    seen: set[tuple[str, str, str]] = set()

    def add(text: str | None, source: str, t: float | None, spoken: bool = False) -> None:
        for kind, value in find_mentions(text or "", spoken):
            key = (kind, value.casefold(), source)
            if key not in seen:
                seen.add(key)
                out.append(Mention(kind=kind, value=value, source=source, t=t))

    add(report.metadata.title, "title", None)
    add(report.metadata.description, "description", None)
    for s in said:
        add(s.text, "speech", s.start, spoken=True)
    for span in report.ocr.items:
        add(span.text, "text", span.start)
    return out


def pause_stats(pauses: list[tuple[float, float]]) -> Pauses:
    by_length = {name: 0 for name, _ in PAUSE_BUCKETS}
    for a, b in pauses:
        by_length[next(name for name, top in PAUSE_BUCKETS if b - a < top)] += 1
    longest = max(pauses, key=lambda p: p[1] - p[0], default=None)
    return Pauses(
        count=len(pauses),
        total=round(sum(b - a for a, b in pauses), 2),
        longest=Span(*longest) if longest else None,
        by_length=by_length,
    )


def count_cuts(scenes: list[tuple[float, float]], min_score: float = CUT_MIN_SCORE, merge_s: float = CUT_MERGE_S) -> list[float]:
    cuts: list[float] = []
    for t, score in sorted(scenes):
        if score < min_score:
            continue
        if cuts and t - cuts[-1] < merge_s:
            continue
        cuts.append(round(t, 2))
    return cuts


def build(
    report: Report,
    scenes: list[tuple[float, float]],
    loop_similarity: float | None,
    pauses: list[tuple[float, float]] | None = None,
    loudness: dict | None = None,
) -> Reel:
    """The reel section. `pauses` come from audio.voice_pauses (None: no audio or no voice) and `loudness` from media.loudness."""
    duration = report.metadata.duration or 0.0
    said = [Said(s.start, s.end, s.text) for s in report.transcript.segments if s.cls == "speech" and not s.suspect and s.text]
    spans = report.ocr.items

    def window(cls, start: float, end: float, **kw):
        return cls(
            start=round(start, 2),
            end=round(end, 2),
            speech=[s for s in said if s.start < end and s.end > start],
            text=[s.text for s in spans if s.start <= end and s.end >= start],
            **kw,
        )

    frames = report.frames.items
    first = next((f for f in frames if f.reason == "start"), frames[0] if frames else None)
    cuts = count_cuts(scenes)
    first_text = None
    if first and report.ocr.engine:
        first_text = [s.text for s in spans if s.start <= first.t + 0.01 <= s.end + 0.02]
    hook = window(
        Hook,
        0.0,
        min(HOOK_S, duration) if duration else HOOK_S,
        first_frame=first.path if first else None,
        first_frame_text=first_text,
        speech_starts=said[0].start if said else None,
        first_cut=cuts[0] if cuts else None,
    )
    ending = window(ReelWindow, max(0.0, duration - ENDING_S), duration)

    words = sum(len(s.text.split()) for s in said)
    talk_s = said[-1].end - said[0].start if said else 0.0

    text_share = None
    if frames and report.ocr.engine:
        with_text = sum(1 for f in frames if any(s.start - 0.01 <= f.t <= s.end + 0.01 for s in spans))
        text_share = round(with_text / len(frames), 2)
    fragments = sum(s.parts for s in spans if s.parts > 1)

    return Reel(
        duration=report.metadata.duration,
        hook=hook,
        ending=ending,
        cuts=cuts,
        cuts_per_10s=round(len(cuts) / duration * 10, 2) if duration else None,
        speech_words=words,
        words_per_minute=round(words / talk_s * 60, 1) if words and talk_s > 0 else None,
        on_screen_text_share=text_share,
        caption_fragments=fragments,
        word_captions=fragments >= WORD_CAPTION_MIN_FRAGMENTS,
        loop_similarity=loop_similarity,
        loops=None if loop_similarity is None else loop_similarity >= LOOP_SIMILARITY,
        pauses=None if pauses is None else pause_stats(pauses),
        loudness=Loudness(**loudness) if loudness else None,
        mentions=_mentions(report, said),
    )
