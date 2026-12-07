"""Several videos at once: a profile, channel or playlist, broken down side by side.

``watchreel <profile or playlist URL> --batch N`` lists the first N videos the
site gives (on a profile, usually the newest), analyzes each one into its own
folder, as a single run would, and writes ``summary.md`` and ``summary.json``
with one row per video: views and how they compare with the median of the
batch, and in reel mode the hook, cuts, pace, captions, calls to action and
loop. A video that fails is listed with its error; the others go on.
"""

from __future__ import annotations

import json
import logging
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import source
from .errors import AnalysisError, DownloadFailed, NeedsCookies, SourceNotFound
from .markdown import ts
from .report import Report

log = logging.getLogger(__name__)

DEFAULT_BATCH = 10
MAX_BATCH = 50


@dataclass
class Row:
    url: str
    folder: str
    title: str | None = None
    date: str | None = None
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
    calls_to_action: list[str] = field(default_factory=list)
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
    rows: list[Row] = field(default_factory=list)
    failed: list[Failure] = field(default_factory=list)
    median_views: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        return render(self)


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
            _ = ydl.cookiejar  # load now and never write it back on close
            ydl.params["cookiefile"] = None
        try:
            info = ydl.extract_info(url, download=False)
        except DownloadError as exc:
            raise source.explain_download_error(str(exc), bool(cookies_file)) from exc
    if not info or info.get("_type") not in ("playlist", "multi_video"):
        raise SourceNotFound(f"not a profile, channel or playlist: {url} (for one video, run without --batch)")
    urls = []
    for entry in info.get("entries") or []:
        link = entry and (entry.get("url") or entry.get("webpage_url"))
        if link and source.is_url(link) and link not in urls:
            urls.append(link)
    if not urls:
        raise DownloadFailed(f"no videos found at {url}")
    return urls[:limit]


def _row(report: Report, url: str, folder: Path) -> Row:
    m, reel = report.metadata, report.reel
    row = Row(
        url=m.url or url,
        folder=str(folder),
        title=m.title,
        date=m.upload_date,
        duration=m.duration,
        views=m.view_count,
        likes=m.like_count,
        comments=m.comment_count,
        has_speech=report.has_speech,
    )
    if reel is not None:
        row.hook_speech = " ".join(s.text for s in reel.hook.speech) or None
        row.hook_text = " / ".join(reel.hook.text) or None
        row.cuts_per_10s = reel.cuts_per_10s
        row.words_per_minute = reel.words_per_minute
        row.on_screen_text_share = reel.on_screen_text_share
        row.word_captions = reel.word_captions
        row.calls_to_action = sorted({c.kind for c in reel.cta})
        row.loops = reel.loops
    return row


def analyze_batch(url: str, out_dir: Path, *, limit: int = DEFAULT_BATCH, mode: str = "reel", cookies_file: str | None = None, **analyze_kwargs: Any) -> Summary:
    """Analyze the first `limit` videos of a profile, channel or playlist; each report goes to out_dir/<video>/."""
    from .pipeline import analyze, write_outputs

    if not 1 <= limit <= MAX_BATCH:
        raise ValueError(f"limit must be between 1 and {MAX_BATCH}, got {limit}")
    log.info("stage list: finding videos at %s", url)
    urls = list_videos(url, limit, cookies_file)
    summary = Summary(source=url, mode=mode, requested=limit)
    for i, video in enumerate(urls, 1):
        folder = out_dir / source.run_key(video)
        log.info("stage video %d/%d: %s", i, len(urls), video)
        try:
            report = analyze(video, out_dir=folder, cookies_file=cookies_file, mode=mode, **analyze_kwargs)
        except AnalysisError as exc:
            log.warning("video %d/%d failed: %s", i, len(urls), exc)
            summary.failed.append(Failure(video, str(exc), exc.exit_code))
            continue
        write_outputs(report, folder)
        summary.rows.append(_row(report, video, folder))
    if not summary.rows:
        first = summary.failed[0]
        err = NeedsCookies if first.exit_code == NeedsCookies.exit_code else DownloadFailed
        raise err(f"none of the {len(urls)} videos could be analyzed; the first failed with: {first.error}")
    views = [r.views for r in summary.rows if r.views is not None]
    if views:
        summary.median_views = statistics.median(views)
        for r in summary.rows:
            if r.views is not None and summary.median_views:
                r.views_vs_median = round(r.views / summary.median_views, 2)
    return summary


def _cell(value: Any) -> str:
    if value is None or value == []:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        value = ", ".join(value)
    if isinstance(value, float):
        value = f"{value:g}"
    return str(value).replace("|", "/").replace("\n", " ")


def _short(text: str | None, n: int = 60) -> str | None:
    return text if text is None or len(text) <= n else text[: n - 1] + "…"


def render(summary: Summary) -> str:
    lines = [f"# Batch: {summary.source}", ""]
    lines.append(f"{len(summary.rows)} of {len(summary.rows) + len(summary.failed)} videos analyzed (asked for {summary.requested}), mode {summary.mode}.")
    if summary.median_views is not None:
        lines.append(f"Median views: {summary.median_views:g}. `x median` is a video's views divided by that.")
    lines.append("")
    reel = summary.mode == "reel"
    head = ["#", "video", "date", "length", "views", "x median", "likes"]
    if reel:
        head += ["hook (speech)", "hook (text)", "cuts/10s", "wpm", "text share", "word captions", "CTA", "loops"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, r in enumerate(summary.rows, 1):
        cells = [str(i), f"[{_cell(_short(r.title, 40))}]({r.url})", _cell(r.date), ts(r.duration), _cell(r.views), _cell(r.views_vs_median), _cell(r.likes)]
        if reel:
            cells += [_cell(_short(r.hook_speech)), _cell(_short(r.hook_text)), _cell(r.cuts_per_10s), _cell(r.words_per_minute), _cell(r.on_screen_text_share), _cell(r.word_captions), _cell(r.calls_to_action), _cell(r.loops)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Reports", ""]
    lines += [f"{i}. {r.folder}/report.md" for i, r in enumerate(summary.rows, 1)]
    if summary.failed:
        lines += ["", "## Failed", ""]
        lines += [f"- {f.url}: {f.error}" for f in summary.failed]
    return "\n".join(lines) + "\n"
