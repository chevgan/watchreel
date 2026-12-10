"""Subtitles from the transcript: ``transcript.srt`` for video editors and players.

Only speech goes in. Music and noise segments, text marked ``suspect`` (the
recognizer probably made it up) and speech that came out without text are
left out, so the subtitles never show words nobody said.

A long segment is split at word boundaries into cues of two lines of about
42 characters and about 7 seconds at most, preferring a break after a sentence
or a comma; the segment's time is shared out by the length of the text. Word
times (``Segment.words``) are not used: subtitles from the platform have none,
so one method covers both sources.
"""

from __future__ import annotations

import re

from .report import Segment, Transcript

LINE_CHARS = 42
CUE_CHARS = 2 * LINE_CHARS
CUE_SECONDS = 7.0


def subtitle_segments(transcript: Transcript) -> list[Segment]:
    return [s for s in transcript.segments if s.cls == "speech" and not s.suspect and s.text.strip() and s.end > s.start]


def _split_text(text: str, pieces: int) -> list[str]:
    """Split text at word boundaries into chunks of about len(text) / pieces characters, at most CUE_CHARS.

    A chunk ends early after a sentence mark or a comma once it is half full.
    A "word" longer than the limit (Chinese, Japanese or Thai, written
    without spaces) is cut into pieces of the limit.
    """
    limit = max(1, min(CUE_CHARS, -(-len(text) // max(pieces, 1))))
    words = [w[i : i + limit] for w in text.split() for i in range(0, len(w), limit)]
    chunks: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if current and len(candidate) > limit:
            chunks.append(current)
            candidate = word
        if len(candidate) >= limit / 2 and re.search(r"[.!?…,;:]$", word):
            chunks.append(candidate)
            candidate = ""
        current = candidate
    if current:
        chunks.append(current)
    return chunks


def _wrap(text: str) -> str:
    """At most two lines, broken at the space nearest the middle."""
    if len(text) <= LINE_CHARS:
        return text
    middle = len(text) // 2
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if not spaces:
        return f"{text[:middle]}\n{text[middle:]}"
    cut = min(spaces, key=lambda i: abs(i - middle))
    return f"{text[:cut]}\n{text[cut + 1 :]}"


def _cues(segment: Segment) -> list[tuple[float, float, str]]:
    text = " ".join(segment.text.split())
    duration = segment.end - segment.start
    # Enough pieces for both limits, so the chunks come out about the same size.
    pieces = max(-(-int(duration * 1000) // int(CUE_SECONDS * 1000)), -(-len(text) // CUE_CHARS))
    chunks = _split_text(text, pieces)
    total = sum(len(c) for c in chunks)
    cues, t = [], segment.start
    for i, chunk in enumerate(chunks):
        end = segment.end if i == len(chunks) - 1 else t + duration * len(chunk) / total
        cues.append((t, end, _wrap(chunk)))
        t = end
    return cues


def _stamp(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(transcript: Transcript) -> str:
    """SubRip text for the transcript, or an empty string when there is no speech to show."""
    blocks = []
    for segment in subtitle_segments(transcript):
        for start, end, text in _cues(segment):
            blocks.append(f"{len(blocks) + 1}\n{_stamp(start)} --> {_stamp(end)}\n{text}\n")
    return "\n".join(blocks)
