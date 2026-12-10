"""Reel mode: deterministic facts about a short vertical video.

Only measurements and pattern matches: how the video opens (when speech
starts, the first cut, text on the first frame), cuts, speech pace, how much
of the time there is text on screen, word-by-word captions, the @accounts,
links and hashtags, pauses, loudness and whether the video loops. What is said
and shown at any moment is in the transcript and the OCR; what the viewer is
asked to do, and why a reel works, is for the reader (an agent with the
watchreel skill) to tell from them. Nothing here calls a model.
"""

from __future__ import annotations

import re
from itertools import pairwise
from statistics import median

from .ocr import CAPTION_GAP_S
from .report import (
    Hook,
    Loudness,
    Mention,
    OcrSpan,
    Pauses,
    Reel,
    Report,
    Segment,
    Span,
)

CUT_MIN_SCORE = 0.15  # ffmpeg scene score (frames compared at 4 fps) that counts as an edit; dissolves score 0.15-0.25
CUT_MERGE_S = 0.5  # scores this close together are one cut (a fast pan scores on several frames)
WORD_CAPTION_MIN_FRAGMENTS = 5
LOOP_SIMILARITY = 0.9
PAUSE_BUCKETS = (("0.3-0.7", 0.7), ("0.7-1.5", 1.5), ("1.5-3", 3.0), ("3+", float("inf")))
# Written without spaces between words: counting space-separated tokens gives about one "word" a line.
NO_SPACE_LANGUAGES = frozenset({"zh", "ja", "th", "lo", "km", "my", "yue", "bo"})


def written_without_spaces(language: str | None) -> bool:
    return bool(language) and language.replace("_", "-").split("-")[0].lower() in NO_SPACE_LANGUAGES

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

# The host of a full URL, and the port: the URL pattern takes everything up to a space, so it can end in
# punctuation that is not ASCII ("https://example.com。", "https://lumalabs.ai—it").
_HOST = re.compile(r"(?:[^@/?#]*@)?([\w-]+(?:\.[\w-]+)*)\.?(:\d+)?")


def _full_url(url: str) -> str | None:
    """A full URL cut after its host when other text sticks to it; None when the host has no top-level domain.

    "http://www.e", a log line cut off at the edge of the frame, has none.
    """
    scheme, sep, rest = url.partition("://")
    if not sep:
        return url  # the other patterns already end in a known top-level domain
    m = _HOST.match(rest)
    if not m:
        return None
    labels = m.group(1).split(".")
    tld = labels[-1]
    if len(labels) < 2 or not (tld.lower().startswith("xn--") or (len(tld) >= 2 and tld.isalpha())):
        return None
    if m.end() < len(rest) and rest[m.end()] not in "/?#":
        return url[: len(scheme) + 3 + m.end()]
    return url


def find_mentions(text: str, spoken: bool = False) -> list[tuple[str, str]]:
    """(kind, value) of every @account, link and #hashtag in `text`; `spoken` also reads "name dot com"."""
    if spoken:
        text = _SPOKEN_DOT.sub(lambda m: f"{m.group(1)}.{_SPOKEN_TLD.get(m.group(2).lower(), m.group(2))}", text)
    found = [(m.start(), "account", "@" + m.group(1)) for m in _ACCOUNT.finditer(text)]
    urls = ((m.start(), _full_url(m.group(0).rstrip(".,;:!?)]}"))) for m in _URL.finditer(text))
    found += [(start, "url", url) for start, url in urls if url]
    found += [(m.start(), "hashtag", "#" + m.group(1)) for m in _HASHTAG.finditer(text)]
    return [(kind, value) for _, kind, value in sorted(found)]


def _mentions(report: Report, said: list[Segment]) -> list[Mention]:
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


_SOURCE_NAMES = {"text": "the on-screen text", "description": "the description", "title": "the title"}


_SECOND_LEVEL = frozenset({"co", "com", "net", "org", "gov", "ac", "edu"})


def _site(url: str) -> tuple[str, str]:
    """(name, suffix) of a link's site: "https://app.lumalabs.ai/x" -> ("lumalabs", "ai"), "www.bbc.co.uk" -> ("bbc", "co.uk")."""
    host = url.split("://", 1)[-1].split("/", 1)[0].split("?", 1)[0].split(":", 1)[0].lower().rstrip(".")
    labels = host.split(".")
    keep = 3 if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL and len(labels[-1]) == 2 else 2
    labels = labels[-keep:]
    return labels[0], ".".join(labels[1:])


def _edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def misheard_sites(mentions: list[Mention]) -> list[str]:
    """Warnings for a site heard in the speech that is one or two letters off a site in the text, title or description.

    The speech recognizer spells a site it does not know by ear ("lamlabs.ai" for "lumalabs.ai"); the
    on-screen text and the description usually have it right. Only names under the same ending are
    compared: "notion.so" and "notion.com" are two sites. The mention itself is kept as heard.
    """
    seen = [(_site(m.value), m) for m in mentions if m.kind == "url" and m.source != "speech"]
    known = {site for site, _ in seen}
    out: list[str] = []
    for m in mentions:
        if m.kind != "url" or m.source != "speech":
            continue
        heard = _site(m.value)
        if heard in known:
            continue
        close = []
        for (name, suffix), other in seen:
            if suffix != heard[1]:
                continue
            # One letter off for names of 4 to 6 letters, two for longer ones: "github" and "gitlab" are two sites.
            shorter = min(len(name), len(heard[0]))
            budget = 0 if shorter < 4 else 1 if shorter < 7 else 2
            distance = _edit_distance(heard[0], name)
            if 0 < distance <= budget:
                close.append((distance, f"{name}.{suffix}", other))
        if close:
            _, site, other = min(close, key=lambda c: c[0])
            t = f" at {m.t:.1f} s" if m.t is not None else ""
            out.append(f'"{m.value}" heard in the speech{t} looks like "{site}" in {_SOURCE_NAMES[other.source]}: the speech recognizer may have misspelled it')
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


def trusted_speech(report: Report) -> list[Segment]:
    return [s for s in report.transcript.segments if s.cls == "speech" and not s.suspect and s.text]


def frame_gap_in_speech(report: Report) -> float | None:
    """Median gap between key frames from the first to the last trusted speech; None with fewer than two frames there."""
    said = trusted_speech(report)
    if not said:
        return None
    times = sorted(f.t for f in report.frames.items if said[0].start <= f.t <= said[-1].end)
    return round(median(b - a for a, b in pairwise(times)), 2) if len(times) > 1 else None


def build(
    report: Report,
    scenes: list[tuple[float, float]],
    loop_similarity: float | None,
    pauses: list[tuple[float, float]] | None = None,
    loudness: dict | None = None,
    ocr_as_read: list[OcrSpan] | None = None,
) -> Reel:
    """The reel section. `pauses` come from audio.voice_pauses (None: no audio or no voice) and `loudness` from media.loudness.

    `ocr_as_read` are the OCR spans before word fragments were joined into
    captions (`ocr.merge` without speech). The first frame's text is taken
    from them when given: a joined caption starts with its first fragment,
    and the words added later were not on the first frame.
    """
    duration = report.metadata.duration or 0.0
    said = trusted_speech(report)
    spans = report.ocr.items

    frames = report.frames.items
    first = next((f for f in frames if f.reason == "start"), frames[0] if frames else None)
    cuts = count_cuts(scenes)
    first_text = None
    if first and report.ocr.engine:
        first_text = [s.text for s in (spans if ocr_as_read is None else ocr_as_read) if s.start <= first.t + 0.01 <= s.end + 0.02]
    hook = Hook(
        first_frame=first.path if first else None,
        first_frame_text=first_text,
        speech_starts=said[0].start if said else None,
        first_cut=cuts[0] if cuts else None,
    )

    words = sum(len(s.text.split()) for s in said)
    talk_s = said[-1].end - said[0].start if said else 0.0
    pace_measured = words and talk_s > 0 and not written_without_spaces(report.transcript.language)

    text_share = None
    if frames and report.ocr.engine:
        with_text = sum(1 for f in frames if any(s.start - 0.01 <= f.t <= s.end + 0.01 for s in spans))
        text_share = round(with_text / len(frames), 2)
    fragments = sum(s.parts for s in spans if s.parts > 1)
    # Fragments are joined only when they come within CAPTION_GAP_S of each other and match the speech,
    # so "no" needs OCR, trusted speech and key frames that close together; else it is not measured.
    if fragments >= WORD_CAPTION_MIN_FRAGMENTS:
        word_captions: bool | None = True
    else:
        gap = frame_gap_in_speech(report) if report.ocr.engine else None
        word_captions = None if gap is None or gap > CAPTION_GAP_S else False

    return Reel(
        duration=report.metadata.duration,
        hook=hook,
        cuts=cuts,
        cuts_per_10s=round(len(cuts) / duration * 10, 2) if duration else None,
        speech_words=words,
        words_per_minute=round(words / talk_s * 60, 1) if pace_measured else None,
        on_screen_text_share=text_share,
        caption_fragments=fragments,
        word_captions=word_captions,
        loop_similarity=loop_similarity,
        loops=None if loop_similarity is None else loop_similarity >= LOOP_SIMILARITY,
        pauses=None if pauses is None else pause_stats(pauses),
        loudness=Loudness(**loudness) if loudness else None,
        mentions=_mentions(report, said),
    )
