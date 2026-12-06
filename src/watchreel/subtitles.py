"""Subtitle track choice and parsing.

The rule that matters: subtitles are only trusted when they are in the
*original* language of the video. YouTube lists every auto-translation as
an "automatic caption" and dubbed videos carry one ``<lang>-orig`` track per
audio language, so "first English track" or "first -orig track" both pick
the wrong text. When the original track cannot be identified, we return
nothing and let local speech recognition do the work.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from itertools import pairwise

# Formats we can parse, best first.
PARSEABLE = ("json3", "vtt", "srt")

NOT_SUBTITLES = {"live_chat", "rechat", "danmaku", "comments"}

# ISO 639-2/3 -> 639-1 for the codes platforms actually emit (TikTok uses "eng-US").
_THREE_TO_TWO = {
    "ara": "ar", "ben": "bn", "ces": "cs", "cmn": "zh", "deu": "de", "ell": "el",
    "eng": "en", "fas": "fa", "fil": "tl", "fin": "fi", "fra": "fr", "heb": "he",
    "hin": "hi", "hun": "hu", "ind": "id", "ita": "it", "jpn": "ja", "kaz": "kk",
    "kor": "ko", "msa": "ms", "nld": "nl", "nor": "no", "pol": "pl", "por": "pt",
    "ron": "ro", "rus": "ru", "spa": "es", "swe": "sv", "tha": "th", "tur": "tr",
    "ukr": "uk", "urd": "ur", "vie": "vi", "yue": "zh", "zho": "zh",
}


def base_language(code: str | None) -> str | None:
    """'en-US' -> 'en', 'eng-US' -> 'en', 'pt-orig' -> 'pt'."""
    if not code:
        return None
    head = re.split(r"[-_]", code.strip())[0].lower()
    if not head or head in ("und", "unknown", "none"):
        return None
    return _THREE_TO_TWO.get(head, head)


@dataclass(frozen=True)
class TrackChoice:
    kind: str  # "manual" | "auto"
    key: str  # the key in yt-dlp's subtitles / automatic_captions dict
    language: str
    ext: str
    url: str


def original_language(info: dict) -> str | None:
    """Best guess of the language spoken in the original audio track."""
    audio = [f for f in info.get("formats") or [] if f.get("acodec") not in (None, "none") and f.get("language")]
    for f in audio:
        if "original" in (f.get("format_note") or "").lower():
            return base_language(f["language"])
    # yt-dlp gives the original audio track language_preference 10.
    preferred = [f for f in audio if (f.get("language_preference") or -1) >= 10]
    if preferred:
        return base_language(preferred[0]["language"])
    return base_language(info.get("language"))


def _best_format(formats: list[dict]) -> dict | None:
    by_ext = {f.get("ext"): f for f in formats or [] if f.get("url")}
    for ext in PARSEABLE:
        if ext in by_ext:
            return by_ext[ext]
    return None


def _candidates(tracks: dict) -> list[tuple[str, dict]]:
    out = []
    for key, formats in (tracks or {}).items():
        if key in NOT_SUBTITLES:
            continue
        fmt = _best_format(formats)
        if fmt is not None:
            out.append((key, fmt))
    return out


def _choice(kind: str, key: str, fmt: dict, language: str) -> TrackChoice:
    return TrackChoice(kind=kind, key=key, language=language, ext=fmt["ext"], url=fmt["url"])


def choose_track(subtitles: dict, automatic_captions: dict, original_lang: str | None) -> TrackChoice | None:
    """Pick the subtitle track in the video's original language, or None.

    Order: manual track in the original language, then the automatic
    (speech-recognized, not translated) track in the original language.
    """
    manual = _candidates(subtitles)
    auto = _candidates(automatic_captions)

    if original_lang:
        same = [(k, f) for k, f in manual if base_language(k) == original_lang]
        if same:
            # Exact code first ("en" before "en-GB"), then shortest key.
            key, fmt = min(same, key=lambda kf: (kf[0] != original_lang, len(kf[0]), kf[0]))
            return _choice("manual", key, fmt, original_lang)
        for wanted in (f"{original_lang}-orig", original_lang):
            for key, fmt in auto:
                if key == wanted:
                    return _choice("auto", key, fmt, original_lang)
        return None

    # Original language unknown: only accept a track that cannot be a translation.
    if len(manual) == 1:
        key, fmt = manual[0]
        lang = base_language(key)
        if lang:
            return _choice("manual", key, fmt, lang)
    if not manual:
        origs = [(k, f) for k, f in auto if k.endswith("-orig")]
        if len(origs) == 1:
            key, fmt = origs[0]
            return _choice("auto", key, fmt, base_language(key) or key)
    return None


# What --subtitles accepts. "manual": a manual track in the original language,
# otherwise local recognition, and automatic captions only when local recognition
# fails. "any": automatic captions in the original language too. "off": always
# local recognition.
SUBTITLES = ("manual", "any", "off")


def use_track(track: TrackChoice | None, policy: str) -> bool:
    """Whether `track` replaces local speech recognition under the --subtitles `policy`.

    Automatic captions are not used by default: on a Russian short with
    English phrases YouTube's ``ru-orig`` track was garbled and had none of
    the English, while local recognition got both languages right.
    """
    if track is None or policy == "off":
        return False
    return track.kind == "manual" or policy == "any"


# --- parsing ---------------------------------------------------------------

Cue = tuple[float, float, str]


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]*>", "", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def parse_json3(data: dict) -> list[Cue]:
    """Parse YouTube's json3 caption format."""
    raw = []
    for ev in data.get("events") or []:
        segs = ev.get("segs")
        if not segs:
            continue
        text = _clean("".join(s.get("utf8", "") for s in segs))
        if not text:
            continue
        start = ev.get("tStartMs", 0) / 1000.0
        end = start + ev.get("dDurationMs", 0) / 1000.0
        raw.append([start, end, text])
    # Auto captions overlap (a line stays up while the next one is typed in).
    for cur, nxt in pairwise(raw):
        if nxt[0] > cur[0]:
            cur[1] = min(cur[1], nxt[0])
    return [(round(s, 3), round(e, 3), t) for s, e, t in raw]


_TS = re.compile(r"((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})")


def _seconds(ts: str) -> float:
    parts = ts.replace(",", ".").split(":")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return round(total, 3)


def parse_vtt(text: str) -> list[Cue]:
    """Parse WebVTT or SRT. Drops lines repeated from the previous cue
    (YouTube's rolling auto-caption style)."""
    cues: list[Cue] = []
    prev_lines: list[str] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = _TS.search(line)
            if not m:
                continue
            body = [_clean(x) for x in lines[i + 1 :]]
            body = [x for x in body if x]
            fresh = [x for x in body if x not in prev_lines]
            prev_lines = body
            if fresh:
                cues.append((_seconds(m.group(1)), _seconds(m.group(2)), " ".join(fresh)))
            break
    return cues
