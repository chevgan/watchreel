"""Compact Markdown view of a report, sized for an LLM context window."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .audio import PAUSE_MIN_S

if TYPE_CHECKING:
    from .report import OcrSpan, Reel, Report, Segment

CHUNK_S = 30.0  # merge trusted speech into lines of up to this long (not in reel mode: one line per segment)
GAP_S = 2.0
NON_SPEECH_MIN_S = 3.0
_ICON = {"music": "♪ music", "noise": "noise", "silence": "silence"}


def ts(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = round(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _num(n: int | None) -> str | None:
    if n is None:
        return None
    for unit, size in (("M", 1_000_000), ("K", 1_000)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)


def render(r: Report) -> str:
    m, tr = r.metadata, r.transcript
    out = [f"# {m.title or r.source.input}"]
    facts = [m.platform, m.uploader, ts(m.duration) if m.duration else None, m.upload_date]
    if m.view_count is not None:
        facts.append(f"{_num(m.view_count)} views")
    if m.like_count is not None:
        facts.append(f"{_num(m.like_count)} likes")
    out.append(" · ".join(str(f) for f in facts if f))
    if m.url:
        out.append(m.url)
    out.append("")

    if tr.source == "none":
        speech = "no transcript"
    elif tr.source == "whisper":
        speech = f"local recognition ({tr.model} on {tr.device})"
    else:
        speech = f"{tr.source.replace('_', ' ')} (track {tr.track})"
    lang = tr.language or "unknown"
    if tr.mixed_language:
        lang += " — mixed: " + ", ".join(f"{x.code} {round(x.share * 100)}%" for x in tr.languages)
    out.append(f"**Speech:** {'yes' if r.has_speech else 'NO SPEECH DETECTED'} · source: {speech} · language: {lang}")
    if r.audio.has_audio:
        out.append("**Audio:** " + " · ".join(f"{k} {round(v * 100)}%" for k, v in r.audio.ratios.items() if v))
    else:
        out.append("**Audio:** no audio track")
    if r.speakers is not None:
        voices = " · ".join(f"{v.id} {ts(v.talk_time)} ({round(v.share * 100)}%, {v.turns} turn{'' if v.turns == 1 else 's'}, first at {ts(v.first)})" for v in r.speakers)
        out.append(f"**Speakers:** {len(r.speakers)}" + (f" · {voices}" if voices else "") + " (voices, not names)")
    suspect = [s for s in tr.segments if s.suspect]
    if suspect:
        out.append(f"**Suspect segments:** {len(suspect)} (probably invented by the recognizer; not speech)")
    for w in r.warnings:
        out.append(f"**Warning:** {w}")

    lines = _transcript_lines(r)
    if r.reel:
        out += ["", "## Reel"] + _reel_lines(r, r.reel)
    if lines:
        out += ["", "## Transcript"] + lines

    if r.ocr.items:
        out += ["", f"## On-screen text ({r.ocr.engine}{', on ' + r.ocr.device if r.ocr.device else ''})"]
        # Lines visible over the same interval belong to one screen: one line each, top to bottom, then left to right.
        groups: dict[tuple[str, str], list[OcrSpan]] = {}
        for span in r.ocr.items:
            groups.setdefault((ts(span.start), ts(span.end)), []).append(span)
        for (start, end), spans in groups.items():
            when = start if start == end else f"{start}–{end}"
            out.append(f"[{when}] " + " | ".join(f"(caption) {s.text}" if s.parts > 1 else s.text for s in _screen_order(spans)))

    elif r.frames.items and r.ocr.engine:
        out += ["", f"## On-screen text ({r.ocr.engine})", "None read on the key frames."]
    elif r.frames.items:
        # From 0.8.0 OCR runs only when asked: without this line "not read" looks like "no text on screen".
        out += ["", "## On-screen text", "Not read (run with --ocr, MCP ocr=true): look at the key frames for what is written."]

    if r.frames.items:
        out += ["", f"## Key frames ({len(r.frames.items)}, in {r.frames.dir})"]
        out.append(" · ".join(f"{ts(f.t)} {f.path.rsplit('/', 1)[-1]}" for f in r.frames.items))
    return "\n".join(out).rstrip() + "\n"


def _screen_order(spans: list[OcrSpan]) -> list[OcrSpan]:
    """Rows top to bottom, each left to right; spans without a box last, as they came.

    A span whose vertical middle lies within a row's top and bottom is on that
    row, so labels set side by side a pixel or two apart in height stay in order.
    """
    rows: list[tuple[float, float, list[OcrSpan]]] = []
    for span in sorted((s for s in spans if s.box), key=lambda s: s.box[1] + s.box[3]):
        middle = (span.box[1] + span.box[3]) / 2
        if rows and rows[-1][0] <= middle <= rows[-1][1]:
            top, bottom, row = rows[-1]
            rows[-1] = (min(top, span.box[1]), max(bottom, span.box[3]), [*row, span])
        else:
            rows.append((span.box[1], span.box[3], [span]))
    return [s for _, _, row in rows for s in sorted(row, key=lambda s: s.box[0])] + [s for s in spans if not s.box]


def _reel_lines(r: Report, reel: Reel) -> list[str]:
    from .reel import written_without_spaces

    language = r.transcript.language
    out = []
    if reel.loops is None:
        loop = "unknown"
    else:
        loop = f"{'yes' if reel.loops else 'no'} (first/last frame similarity {reel.loop_similarity})"
    out.append(f"- **Duration:** {ts(reel.duration)} · loops: {loop}")
    h = reel.hook
    starts = f"trusted speech starts at {_sec(h.speech_starts)}" if h.speech_starts is not None else "no trusted speech"
    cut = f"first cut at {_sec(h.first_cut)}" if h.first_cut is not None else "no cuts"
    if h.first_frame_text is None:
        first_text = "not measured (no OCR or no frames)"
    else:
        first_text = " | ".join(h.first_frame_text) or "none"
    out.append(f"- **Opening:** {starts} · {cut} · text on the first frame: {first_text} · first frame: {h.first_frame or 'none'}")
    cuts = f"{len(reel.cuts)}" + (f" ({reel.cuts_per_10s} per 10 s)" if reel.cuts_per_10s is not None else "")
    if reel.cuts:
        cuts += " at " + ", ".join(f"{c:.1f}s" for c in reel.cuts)
    out.append(f"- **Cuts:** {cuts}")
    if reel.words_per_minute:
        pace = f"{reel.words_per_minute} words/min ({reel.speech_words} words)"
    elif reel.hook.speech_starts is None:
        pace = "no trusted speech"
    elif written_without_spaces(language):
        pace = f"not measured: {language} is written without spaces between words"
    else:
        pace = "not measured"
    out.append(f"- **Speech pace:** {pace}")
    out.append(f"- **Pauses in the voice:** {_pauses(reel)}")
    share = "not measured (no OCR or frames)" if reel.on_screen_text_share is None else f"on {round(reel.on_screen_text_share * 100)}% of key frames"
    if reel.word_captions:
        captions = f"yes ({reel.caption_fragments} word fragments joined)"
    elif reel.word_captions is False:
        captions = "no"
    else:
        captions = f"not measured ({_why_captions_unmeasured(r)})"
    out.append(f"- **On-screen text:** {share} · word-by-word captions: {captions}")
    unread = "" if r.ocr.engine else " (on-screen text not read)"
    if reel.mentions:
        items = [f"{m.value} ({m.source}{' ' + ts(m.t) if m.t is not None else ''})" for m in reel.mentions]
        out.append("- **Accounts, links, hashtags:** " + " · ".join(items) + unread)
    else:
        out.append("- **Accounts, links, hashtags:** none found" + (" in the title, description and speech" + unread if unread else ""))
    out.append(f"- **Loudness:** {_loudness(reel)}")
    return out


def _why_captions_unmeasured(r: Report) -> str:
    from .ocr import CAPTION_GAP_S
    from .reel import frame_gap_in_speech

    if not r.ocr.engine or not r.frames.items:
        return "no OCR or no frames"
    if r.reel and r.reel.hook.speech_starts is None:
        return "no trusted speech to match captions with"
    gap = frame_gap_in_speech(r)
    if gap is None:
        return "fewer than two key frames during speech"
    return f"key frames about {gap:g} s apart during speech; fragments are joined only {CAPTION_GAP_S:g} s apart or closer"


def _sec(t: float) -> str:
    return f"{t:.1f}s"


def _pauses(reel: Reel) -> str:
    p = reel.pauses
    if p is None:
        return "not measured (no audio or no voice)"
    if not p.count:
        return f"none of {PAUSE_MIN_S} s or longer"
    longest = f"longest {_sec(p.longest.start)}–{_sec(p.longest.end)} ({p.longest.end - p.longest.start:.1f} s)" if p.longest else ""
    lengths = ", ".join(f"{k} s: {v}" for k, v in p.by_length.items() if v)
    return f"{p.count} ({p.total:.1f} s in all) · {longest} · by length: {lengths}"


def _loudness(reel: Reel) -> str:
    v = reel.loudness
    if v is None:
        return "not measured (no audio)"
    parts = [
        f"{v.integrated_lufs} LUFS integrated" if v.integrated_lufs is not None else "integrated unknown",
        f"range {v.range_lu} LU" if v.range_lu is not None else None,
        f"true peak {v.true_peak_dbfs} dBFS" if v.true_peak_dbfs is not None else None,
    ]
    return ", ".join(x for x in parts if x)


def _transcript_lines(r: Report) -> list[str]:
    # A reel is read for its first 3 s and its last seconds (the ask), which a 30 s line hides.
    merge = r.reel is None
    events: list[tuple[float, str]] = []
    chunk: list[Segment] = []

    def flush() -> None:
        if chunk:
            who = f"{chunk[0].speaker}: " if chunk[0].speaker else ""
            events.append((chunk[0].start, f"[{ts(chunk[0].start)}–{ts(chunk[-1].end)}] {who}" + " ".join(s.text for s in chunk)))
            chunk.clear()

    for seg in r.transcript.segments:
        if seg.suspect:
            flush()
            events.append((seg.start, f"[{ts(seg.start)}–{ts(seg.end)}] ⚠ suspect ({', '.join(seg.suspect_reasons)}): \"{seg.text}\""))
            continue
        if seg.cls != "speech":
            flush()
            events.append((seg.start, f"[{ts(seg.start)}–{ts(seg.end)}] ({seg.cls}) {seg.text}"))
            continue
        if not seg.text:
            flush()
            events.append((seg.start, f"[{ts(seg.start)}–{ts(seg.end)}] (speech, not transcribed)"))
            continue
        if chunk and (not merge or seg.end - chunk[0].start > CHUNK_S or seg.start - chunk[-1].end > GAP_S or seg.speaker != chunk[-1].speaker):
            flush()
        chunk.append(seg)
    flush()

    for region in r.audio.timeline:
        if region.cls != "speech" and region.end - region.start >= NON_SPEECH_MIN_S:
            events.append((region.start, f"[{ts(region.start)}–{ts(region.end)}] ({_ICON[region.cls]}, no speech)"))
    events.sort(key=lambda e: e[0])
    return [text for _, text in events]
