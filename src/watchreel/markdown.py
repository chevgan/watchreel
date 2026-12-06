"""Compact Markdown view of a report, sized for an LLM context window."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .report import Report, Segment

CHUNK_S = 30.0  # merge trusted speech into lines of up to this long
GAP_S = 2.0
NON_SPEECH_MIN_S = 3.0
_ICON = {"music": "♪ music", "noise": "noise", "silence": "silence"}


def ts(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(round(seconds))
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
    suspect = [s for s in tr.segments if s.suspect]
    if suspect:
        out.append(f"**Suspect segments:** {len(suspect)} (probably invented by the recognizer; not speech)")
    for w in r.warnings:
        out.append(f"**Warning:** {w}")

    lines = _transcript_lines(r)
    if lines:
        out += ["", "## Transcript"] + lines

    if r.ocr.items:
        out += ["", f"## On-screen text ({r.ocr.engine}{', on ' + r.ocr.device if r.ocr.device else ''})"]
        # Lines visible over the same interval belong to one screen: one line each.
        groups: dict[tuple[str, str], list[str]] = {}
        for span in r.ocr.items:
            text = f"(caption) {span.text}" if span.parts > 1 else span.text
            groups.setdefault((ts(span.start), ts(span.end)), []).append(text)
        for (start, end), texts in groups.items():
            when = start if start == end else f"{start}–{end}"
            out.append(f"[{when}] " + " | ".join(texts))

    if r.frames.items:
        out += ["", f"## Key frames ({len(r.frames.items)}, in {r.frames.dir})"]
        out.append(" · ".join(f"{ts(f.t)} {f.path.rsplit('/', 1)[-1]}" for f in r.frames.items))
    return "\n".join(out).rstrip() + "\n"


def _transcript_lines(r: Report) -> list[str]:
    events: list[tuple[float, str]] = []
    chunk: list[Segment] = []

    def flush() -> None:
        if chunk:
            events.append((chunk[0].start, f"[{ts(chunk[0].start)}–{ts(chunk[-1].end)}] " + " ".join(s.text for s in chunk)))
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
        if chunk and (seg.end - chunk[0].start > CHUNK_S or seg.start - chunk[-1].end > GAP_S):
            flush()
        chunk.append(seg)
    flush()

    for region in r.audio.timeline:
        if region.cls != "speech" and region.end - region.start >= NON_SPEECH_MIN_S:
            events.append((region.start, f"[{ts(region.start)}–{ts(region.end)}] ({_ICON[region.cls]}, no speech)"))
    events.sort(key=lambda e: e[0])
    return [text for _, text in events]
