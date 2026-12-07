"""Where the media comes from: a local file or anything yt-dlp can download.

yt-dlp is used through its Python API, which never reads yt-dlp config
files (neither ``./yt-dlp.conf`` nor ``~/.config/yt-dlp/config``). Cookies
are only used when passed explicitly, and the cookies file is never written
back.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from .errors import DownloadFailed, NeedsCookies, SourceNotFound
from .report import Metadata
from .subtitles import (
    Cue,
    TrackChoice,
    choose_track,
    original_language,
    parse_json3,
    parse_vtt,
)

log = logging.getLogger(__name__)

# The best video and audio, but sorted so that 720p (the smaller side up to
# 720 px: 1280x720, or 720x1280 for a vertical video) and audio up to 160 kbps
# come first. That is enough for OCR and speech, and an hour of video is about
# half of what 1080p and the best audio weigh. Where a site has nothing that
# small, the closest larger format is taken. The fields yt-dlp sorts on before
# resolution by default stay first: above all "lang", the original audio, or a
# YouTube video with automatic dubbing gets an Indonesian or German track.
# YouTube's "Stable volume" copies of the audio (format ids ending in -drc) are
# compressed and louder than the upload, and a hair larger, so the bitrate sort
# picks them: they are left out, or the loudness in the report is not the
# video's own. Where a video has nothing else, they are still taken.
FORMAT = "bv*+ba[format_id!*=drc]/bv*+ba/b"
FORMAT_SORT = ["hasvid", "ie_pref", "lang", "res:720", "abr:160"]

PLATFORMS = {"youtube": "youtube", "tiktok": "tiktok", "instagram": "instagram", "twitter": "x", "vimeo": "vimeo", "facebook": "facebook", "reddit": "reddit", "twitch": "twitch", "vk": "vk", "rutube": "rutube"}

_AUTH_HINTS = (
    "login required", "log in", "sign in", "--cookies", "cookies", "authentication", "requires authentication",
    "private", "not comfortable for some audiences", "age-restricted", "confirm your age",
)


def is_url(text: str) -> bool:
    return bool(re.match(r"^[a-z][a-z0-9+.-]*://", text, re.IGNORECASE))


def slug_for(source: str) -> str:
    if is_url(source):
        u = urlparse(source)
        raw = (u.netloc.removeprefix("www.") + u.path + ("_" + u.query if u.query else "")).strip("/")
    else:
        raw = Path(source).stem
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).lstrip("_")
    return slug[:80] or "video"


def run_key(source: str) -> str:
    """Folder name for a source's default output: readable slug plus a short hash of the full URL or absolute path.

    The slug alone collides: two different ``reel.mp4`` would overwrite each other.
    """
    full = source if is_url(source) else str(Path(source).expanduser().resolve())
    return f"{slug_for(source)}-{hashlib.sha256(full.encode('utf-8')).hexdigest()[:8]}"


def platform_of(info: dict) -> str:
    key = (info.get("extractor_key") or info.get("extractor") or "").lower()
    for prefix, name in PLATFORMS.items():
        if key.startswith(prefix):
            return name
    if key == "generic":
        return (urlparse(info.get("webpage_url") or "").netloc.removeprefix("www.")) or "generic"
    return key or "unknown"


def metadata_from_info(info: dict) -> Metadata:
    date = info.get("upload_date")
    if date and re.fullmatch(r"\d{8}", date):
        date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    elif info.get("timestamp") is not None:
        date = datetime.fromtimestamp(info["timestamp"], tz=UTC).date().isoformat()
    description = info.get("description")
    if description and len(description) > 2000:
        description = description[:2000] + "…"
    return Metadata(
        platform=platform_of(info),
        url=info.get("webpage_url") or info.get("original_url"),
        id=info.get("id"),
        title=info.get("title") or info.get("fulltitle"),
        uploader=info.get("uploader") or info.get("uploader_id"),
        channel=info.get("channel") or info.get("uploader_id"),
        duration=info.get("duration"),
        upload_date=date,
        view_count=info.get("view_count"),
        like_count=info.get("like_count"),
        comment_count=info.get("comment_count"),
        width=info.get("width"),
        height=info.get("height"),
        fps=info.get("fps"),
        description=description,
    )


def explain_download_error(message: str, cookies_given: bool) -> Exception:
    text = re.sub(r"\x1b\[[0-9;]*m", "", message).replace("ERROR: ", "").strip()
    # yt-dlp's "please report this issue on ..." tail is about its own bugs; it misleads here.
    text = re.sub(r";?\s*please report this issue on .*$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    low = text.lower()
    if "no video formats found" in low:
        return DownloadFailed(f"the post has no video to download (a photo post, such as a TikTok slideshow, or a format yt-dlp cannot read yet): {text}")
    if "unsupported url" in low:
        return SourceNotFound(f"not a video URL yt-dlp can handle: {text}")
    if any(h in low for h in _AUTH_HINTS):
        if cookies_given:
            return NeedsCookies(f"this post needs a logged-in session and the cookies passed were not accepted (expired, or for another site?): {text}")
        return NeedsCookies(f"this post needs cookies: pass --cookies FILE ({text})")
    return DownloadFailed(text)


class _Logger:
    """Route yt-dlp output to logging instead of stdout/stderr."""

    def debug(self, msg: str) -> None:
        if not msg.startswith("[debug] "):
            log.debug(msg)

    def info(self, msg: str) -> None:
        log.debug(msg)

    def warning(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg)

    def error(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg)


@dataclass
class Download:
    media_path: Path
    info: dict
    cues: list[Cue] | None
    track: TrackChoice | None


def download(url: str, out_dir: Path, cookies_file: str | None = None, subtitles: str = "manual") -> Download:
    """Download the media and, unless `subtitles` is "off", the subtitle track in the original language.

    The track (manual first, else automatic) comes back whatever the policy;
    the pipeline decides whether to use it (`subtitles.use_track`) or to keep
    automatic captions as the fallback for failed local recognition.
    """
    import yt_dlp
    from yt_dlp.utils import DownloadError

    out_dir.mkdir(parents=True, exist_ok=True)
    if cookies_file and not Path(cookies_file).is_file():
        raise SourceNotFound(f"cookies file not found: {cookies_file}")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "playlist_items": "1",
        "outtmpl": str(out_dir / "media.%(ext)s"),
        "format": FORMAT,
        "format_sort": FORMAT_SORT,
        "overwrites": True,
        "retries": 3,
        "logger": _Logger(),
        # YouTube needs a JS runtime for its player; use whichever is installed.
        "js_runtimes": {"deno": {}, "node": {}, "bun": {}},
    }
    if cookies_file:
        opts["cookiefile"] = str(cookies_file)
    with yt_dlp.YoutubeDL(opts) as ydl:
        if cookies_file:
            try:
                _ = ydl.cookiejar  # load now...
            except Exception as exc:
                raise DownloadFailed(f"could not read cookies file {cookies_file}: {exc}") from exc
            ydl.params["cookiefile"] = None  # ...and never write it back on close
        try:
            info = ydl.extract_info(url, download=True)
        except DownloadError as exc:
            raise explain_download_error(str(exc), bool(cookies_file)) from exc
        if info is None:
            raise DownloadFailed("yt-dlp returned no information for this URL")
        if info.get("_type") == "playlist":
            entries = [e for e in info.get("entries") or [] if e]
            if not entries:
                raise DownloadFailed("the URL is a playlist with no downloadable entries")
            info = entries[0]
        downloads = info.get("requested_downloads") or []
        path = Path(downloads[0]["filepath"]) if downloads and downloads[0].get("filepath") else None
        if path is None or not path.exists():
            raise DownloadFailed("yt-dlp finished but no media file was written")

        track = None if subtitles == "off" else choose_track(info.get("subtitles") or {}, info.get("automatic_captions") or {}, original_language(info))
        cues = None
        if track is not None:
            try:
                body = ydl.urlopen(track.url).read().decode("utf-8", "replace")
                cues = parse_json3(json.loads(body)) if track.ext == "json3" else parse_vtt(body)
            except Exception as exc:  # noqa: BLE001 - subtitles are optional: fall back to local recognition
                log.warning("could not fetch subtitles %s: %s", track.key, exc)
                cues = None
    return Download(media_path=path, info=info, cues=cues, track=track)
