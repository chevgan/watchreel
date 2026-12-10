"""Several videos at once: a profile, channel or playlist, broken down side by side.

``watchreel <profile or playlist URL> --batch N`` lists the first N videos the
site gives (on a profile, usually the newest), analyzes each one into its own
folder, as a single run would, and writes ``summary.md`` and ``summary.json``
with one row per video: age, views and how they compare with the median of the
batch, and in reel mode what is said and shown in the first 3 s and the last
5 s, cuts, pace, captions and loop. The summary is rewritten after every video, so a run that is stopped
keeps what it did. A video that fails is listed with its error; the others go on.
"""

from __future__ import annotations

import json
import logging
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from . import errors, source
from .errors import AnalysisError, DownloadFailed, SourceNotFound
from .markdown import ts
from .report import Report

log = logging.getLogger(__name__)

DEFAULT_BATCH = 10
MAX_BATCH = 50
# Views of a video younger than this are still growing; it is neither a hit nor a miss yet.
FRESH_DAYS = 7
# The table quotes what is said and shown in the first and last seconds of each reel,
# so videos can be compared without opening every report; the reports keep the whole transcript.
OPENING_S = 3.0
ENDING_S = 5.0
_BY_EXIT_CODE = {cls.exit_code: cls for cls in (errors.BadArguments, errors.SourceNotFound, errors.NeedsCookies, errors.DownloadFailed, errors.MissingDependency, errors.ProcessingFailed)}


@dataclass
class Row:
    url: str
    folder: str
    title: str | None = None
    date: str | None = None
    age_days: int | None = None
    duration: float | None = None
    views: int | None = None
    likes: int | None = None
    comments: int | None = None
    views_vs_median: float | None = None
    hook_speech: str | None = None
    hook_text: str | None = None
    cuts_per_10s: float | None = None
    words_per_minute: float | None = None
    on_screen_text_share: float | None = None
    word_captions: bool | None = None
    ending_speech: str | None = None
    ending_text: str | None = None
    loops: bool | None = None
    has_speech: bool | None = None


@dataclass
class Failure:
    url: str
    error: str
    exit_code: int


@dataclass
class Summary:
    source: str
    mode: str
    requested: int
    found: int = 0
    rows: list[Row] = field(default_factory=list)
    failed: list[Failure] = field(default_factory=list)
    median_views: float | None = None
    fresh_days: int = FRESH_DAYS
    ocr: bool = False  # on-screen text was read; without it the text columns are left out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        return render(self)


def _load_cookies(ydl, cookies_file: str) -> None:
    try:
        _ = ydl.cookiejar  # load now...
    except Exception as exc:
        raise DownloadFailed(f"could not read cookies file {cookies_file}: {exc}") from exc
    ydl.params["cookiefile"] = None  # ...and never write it back on close


def list_videos(url: str, limit: int, cookies_file: str | None = None) -> list[str]:
    """URLs of the first `limit` videos of a profile, channel or playlist, without downloading them."""
    import yt_dlp
    from yt_dlp.utils import DownloadError

    if cookies_file and not Path(cookies_file).is_file():
        raise SourceNotFound(f"cookies file not found: {cookies_file}")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "playlistend": limit,
        "logger": source._Logger(),
        "js_runtimes": {"deno": {}, "node": {}, "bun": {}},
    }
    if cookies_file:
        opts["cookiefile"] = str(cookies_file)
    with yt_dlp.YoutubeDL(opts) as ydl:
        if cookies_file:
            _load_cookies(ydl, cookies_file)
        try:
            info = ydl.extract_info(url, download=False)
        except DownloadError as exc:
            raise source.explain_download_error(str(exc), bool(cookies_file)) from exc
    if not info or info.get("_type") not in ("playlist", "multi_video"):
        raise SourceNotFound(f"not a profile, channel or playlist: {url} (for one video, run without --batch)")
    entries = [e for e in info.get("entries") or [] if e]
    # A YouTube channel's main page lists its tabs (Videos, Shorts, Live), not videos.
    tabs = [e for e in entries if e.get("_type") == "playlist"]
    urls: list[str] = []
    for entry in entries:
        if entry.get("_type") == "playlist":
            continue
        link = entry.get("url") or entry.get("webpage_url")
        if link and source.is_url(link) and link not in urls:
            urls.append(link)
    if not urls and tabs:
        names = ", ".join(t.get("webpage_url") or t.get("title") or "?" for t in tabs)
        raise SourceNotFound(f"{url} is a channel page with tabs, not a list of videos: pass one tab, such as {names}")
    if not urls:
        raise DownloadFailed(f"no videos found at {url}")
    return urls[:limit]


def _age_days(upload_date: str | None, today: date) -> int | None:
    try:
        return (today - date.fromisoformat(upload_date)).days if upload_date else None
    except ValueError:
        return None


def _row(report: Report, url: str, folder: Path, today: date) -> Row:
    m, reel = report.metadata, report.reel
    row = Row(
        url=m.url or url,
        folder=str(folder),
        title=m.title,
        date=m.upload_date,
        age_days=_age_days(m.upload_date, today),
        duration=m.duration,
        views=m.view_count,
        likes=m.like_count,
        comments=m.comment_count,
        has_speech=report.has_speech,
    )
    if reel is not None:
        row.hook_speech, row.hook_text = _said_and_shown(report, 0.0, min(OPENING_S, m.duration) if m.duration else OPENING_S)
        row.cuts_per_10s = reel.cuts_per_10s
        row.words_per_minute = reel.words_per_minute
        row.on_screen_text_share = reel.on_screen_text_share
        row.word_captions = reel.word_captions
        if m.duration:
            row.ending_speech, row.ending_text = _said_and_shown(report, max(0.0, m.duration - ENDING_S), m.duration)
        row.loops = reel.loops
    return row


def _said_and_shown(report: Report, start: float, end: float) -> tuple[str | None, str | None]:
    """Trusted speech and on-screen text that overlap [start, end], as table cells."""
    said = [s.text for s in report.transcript.segments if s.cls == "speech" and not s.suspect and s.text and s.start < end and s.end > start]
    shown = [s.text for s in report.ocr.items if s.start <= end and s.end >= start]
    return " ".join(said) or None, " / ".join(shown) or None


def _update_median(summary: Summary) -> None:
    views = [r.views for r in summary.rows if r.views is not None]
    summary.median_views = statistics.median(views) if views else None
    for r in summary.rows:
        r.views_vs_median = round(r.views / summary.median_views, 2) if r.views is not None and summary.median_views else None


def write_summary(summary: Summary, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(summary.to_json(), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary.to_markdown(), encoding="utf-8")


def analyze_batch(url: str, out_dir: str | Path, *, limit: int = DEFAULT_BATCH, mode: str = "reel", cookies_file: str | None = None, today: date | None = None, **analyze_kwargs: Any) -> Summary:
    """Analyze the first `limit` videos of a profile, channel or playlist.

    Each video's report.json, report.md and transcript.srt go to
    out_dir/<video>/, and summary.md and summary.json to out_dir, rewritten
    after every video. Other keyword arguments go to `analyze()`.
    """
    from .pipeline import analyze, write_outputs
    from .speech import check_model

    if not 1 <= limit <= MAX_BATCH:
        raise ValueError(f"limit must be between 1 and {MAX_BATCH}, got {limit}")
    check_model(analyze_kwargs.get("model"))  # a wrong name would fail every video
    out_dir, today = Path(out_dir), today or date.today()
    log.info("stage list: finding videos at %s", url)
    urls = list_videos(url, limit, cookies_file)
    read_text = bool(analyze_kwargs.get("ocr") or analyze_kwargs.get("ocr_cjk"))
    summary = Summary(source=url, mode=mode, requested=limit, found=len(urls), ocr=read_text)
    for i, video in enumerate(urls, 1):
        folder = out_dir / source.run_key(video)
        log.info("stage video %d/%d: %s", i, len(urls), video)
        try:
            report = analyze(video, out_dir=folder, cookies_file=cookies_file, mode=mode, **analyze_kwargs)
        except AnalysisError as exc:
            log.warning("video %d/%d failed: %s", i, len(urls), exc)
            summary.failed.append(Failure(video, str(exc), exc.exit_code))
        else:
            write_outputs(report, folder)
            summary.rows.append(_row(report, video, folder, today))
            _update_median(summary)
        write_summary(summary, out_dir)
    if not summary.rows:
        codes = {f.exit_code for f in summary.failed}
        cls = _BY_EXIT_CODE.get(codes.pop(), DownloadFailed) if len(codes) == 1 else DownloadFailed
        raise cls(f"none of the {len(urls)} videos could be analyzed; the first failed with: {summary.failed[0].error}")
    return summary


def _cell(value: Any) -> str:
    if value is None or (isinstance(value, list) and not value):
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        value = ", ".join(value)
    if isinstance(value, float):
        value = f"{value:g}"
    return str(value).replace("|", "/").replace("\n", " ")


CELL_CHARS = 60


def _short(text: str | None, n: int = CELL_CHARS, tail: bool = False) -> str | None:
    """Cut a cell to `n` characters: keep the start, or with `tail` the end (where an ending's ask usually is)."""
    if text is None or len(text) <= n:
        return text
    return "…" + text[-(n - 1) :] if tail else text[: n - 1] + "…"


def render(summary: Summary) -> str:
    lines = [f"# Batch: {summary.source}", ""]
    lines.append(f"{len(summary.rows)} of {summary.found} videos analyzed (asked for {summary.requested}), mode {summary.mode}.")
    if summary.median_views is not None:
        lines.append(f"Median views: {round(summary.median_views)}. `x median` is a video's views divided by that.")
    else:
        lines.append("No view counts: the site gave none, so the videos cannot be compared by views.")
    lines.append(f"Videos younger than {summary.fresh_days} days are still gaining views: their `x median` is not final.")
    lines.append("")
    reel = summary.mode == "reel"
    text = reel and summary.ocr
    if reel and not summary.ocr:
        lines.append("On-screen text was not read (run with --ocr, MCP ocr=true, to compare it): look at the key frames in each report for what is shown.")
    head = ["#", "video", "date", "age (days)", "length", "views", "x median", "likes"]
    if reel:
        head += ["first 3 s (speech)"] + (["first 3 s (text)"] if text else []) + ["cuts/10s", "wpm"]
        head += (["text share", "word captions"] if text else []) + ["last 5 s (speech)"] + (["last 5 s (text)"] if text else []) + ["loops"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, r in enumerate(summary.rows, 1):
        cells = [str(i), f"[{_cell(_short(r.title, 40))}]({r.url})", _cell(r.date), _cell(r.age_days), ts(r.duration), _cell(r.views), _cell(r.views_vs_median), _cell(r.likes)]
        if reel:
            cells += [_cell(_short(r.hook_speech))] + ([_cell(_short(r.hook_text))] if text else []) + [_cell(r.cuts_per_10s), _cell(r.words_per_minute)]
            cells += ([_cell(r.on_screen_text_share), _cell(r.word_captions)] if text else []) + [_cell(_short(r.ending_speech, tail=True))]
            cells += ([_cell(_short(r.ending_text, tail=True))] if text else []) + [_cell(r.loops)]
        lines.append("| " + " | ".join(cells) + " |")
    if reel:
        cut = f"Long cells are cut to {CELL_CHARS} characters (…): the first 3 s keep their start, the last 5 s their end."
        full = "hook_speech, hook_text, ending_speech, ending_text" if text else "hook_speech, ending_speech"
        lines += ["", cut + f" summary.json has the full text ({full})."]
    lines += ["", "## Reports", "", "Each folder also has report.md; pass report.json to get_frames and get_transcript.", ""]
    lines += [f"{i}. {r.folder}/report.json" for i, r in enumerate(summary.rows, 1)]
    if summary.failed:
        lines += ["", "## Failed", ""]
        lines += [f"- {f.url}: {f.error}" for f in summary.failed]
    return "\n".join(lines) + "\n"
