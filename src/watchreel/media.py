"""Thin wrappers around ffmpeg and ffprobe.

Only options that exist in ffmpeg 4 through 9 are used (no -vsync, which
ffmpeg 7+ removed in favor of -fps_mode).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .errors import MissingDependency, ProcessingFailed

SAMPLE_RATE = 16000
_EVERY_FRAME = "watchreel_every_frame"  # marks the scores of the every-frame branch in ffmpeg's output


def require_tools() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise MissingDependency(f"{' and '.join(missing)} not found on PATH; install FFmpeg (https://ffmpeg.org/download.html)")


def _run(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise ProcessingFailed(f"{what} failed: {' | '.join(tail) or 'ffmpeg exited with ' + str(proc.returncode)}")
    return proc


def probe(path: Path) -> dict:
    proc = _run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        f"ffprobe {path.name}",
    )
    data = json.loads(proc.stdout or b"{}")
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    fmt = data.get("format", {})
    duration = _float(fmt.get("duration")) or _float((video or {}).get("duration")) or _float((audio or {}).get("duration"))
    out = {"duration": duration, "has_video": video is not None, "has_audio": audio is not None, "tags": fmt.get("tags") or {}}
    if video:
        w, h = video.get("width"), video.get("height")
        rotation = _rotation(video)
        if rotation in (90, 270) and w and h:
            w, h = h, w
        out.update(width=w, height=h, fps=_fps(video.get("avg_frame_rate")))
    return out


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fps(rate: str | None) -> float | None:
    try:
        num, den = (rate or "").split("/")
        return round(int(num) / int(den), 3) if int(den) else None
    except ValueError:
        return None


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            return abs(int(side["rotation"])) % 360
    return abs(int((stream.get("tags") or {}).get("rotate", 0) or 0)) % 360


def decode_audio(path: Path) -> np.ndarray:
    """Mono 16 kHz float32 PCM of the first audio stream."""
    proc = _run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        "audio decode",
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


SCENE_SAMPLE_FPS = 4  # cuts are found on frames sampled this often


def scene_changes(path: Path, threshold: float = 0.1, sample_fps: int = SCENE_SAMPLE_FPS, frame_threshold: float = 0.15) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Scene-change scores in one decoding pass, as two lists of (time, score).

    * sampled: frames compared at `sample_fps` rather than at the native rate,
      so a short crossfade still scores as a change; scores over `threshold`.
    * every frame: each frame compared with the one before it, so something
      on screen for a frame or two (a flash) shows up; scores over
      `frame_threshold`.

    Frames are downscaled first: the score only needs coarse structure, and
    decoding, not scoring, is what costs time on long videos.

    Both outputs always pass the first frame and the thresholds are applied
    here: FFmpeg 9 fails the whole command when one output gets frames and the
    other none, as in a single shot that only pans.
    """
    proc = _run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "error", "-i", str(path),
            "-filter_complex",
            (
                "[0:v:0]scale=160:-2,split[a][b];"
                f"[a]fps={sample_fps},select='eq(n\\,0)+gt(scene\\,{threshold})',metadata=mode=print:file=-[s];"
                f"[b]select='eq(n\\,0)+gt(scene\\,{frame_threshold})',metadata=mode=add:key={_EVERY_FRAME}:value=1,metadata=mode=print:file=-[f]"
            ),
            "-map", "[s]", "-f", "null", "-", "-map", "[f]", "-f", "null", "-",
        ],
        "scene detection",
    )
    sampled: list[tuple[float, float]] = []
    every: list[tuple[float, float]] = []
    t, score, marked = None, None, False
    for line in proc.stdout.decode("utf-8", "replace").splitlines() + ["frame:"]:
        if line.startswith("frame:"):
            # One printed block per frame: the header, then its metadata lines.
            if t is not None and score is not None and score > (frame_threshold if marked else threshold):
                (every if marked else sampled).append((t, score))
            t, score, marked = None, None, False
            if "pts_time:" in line:
                t = _float(line.rsplit("pts_time:", 1)[1].split()[0])
        elif line.startswith("lavfi.scene_score="):
            score = round(float(line.split("=", 1)[1]), 4)
        elif line.startswith(f"{_EVERY_FRAME}="):
            marked = True
    # Times are floored to the millisecond, never rounded up past the frame they
    # describe, so seeking to them lands on that frame and not the next one.
    return (
        [(round(t, 3), s) for t, s in sorted(sampled)],
        [(math.floor(t * 1000 + 1e-6) / 1000, s) for t, s in sorted(every)],
    )


def extract_frame(path: Path, t: float, dest: Path, max_side: int = 1920) -> bool:
    """Write the frame at `t` seconds to `dest` (JPEG). False if there is none."""
    scale = f"scale='if(gte(iw,ih),min({max_side},iw),-2)':'if(gte(iw,ih),-2,min({max_side},ih))'"
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1", "-vf", scale, "-q:v", "2", str(dest)],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0


def _thumbnail(path: Path, t: float, size: int = 32) -> np.ndarray | None:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(t, 0.0):.3f}", "-i", str(path), "-frames:v", "1", "-vf", f"scale={size}:{size},format=gray", "-f", "rawvideo", "-"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or len(proc.stdout) != size * size:
        return None
    return np.frombuffer(proc.stdout, dtype=np.uint8).astype(np.float32)


def frame_similarity(path: Path, t1: float, t2: float) -> float | None:
    """How alike two frames are, 0..1, from 32x32 grayscale thumbnails; None if a frame is missing.

    Brightness alone is not enough: two different dark frames differ little
    pixel by pixel. So the score is the lower of (1 - mean absolute
    difference) and the correlation of the two pictures; for flat frames
    (no structure to correlate) only the first one is used.
    """
    a, b = _thumbnail(path, t1), _thumbnail(path, t2)
    if a is None or b is None:
        return None
    close = 1.0 - float(np.mean(np.abs(a - b))) / 255.0
    if a.std() < 4.0 or b.std() < 4.0:
        return round(close, 3)
    alike = float(np.corrcoef(a, b)[0, 1])
    return round(max(0.0, min(close, alike)), 3)



def loudness(path: Path) -> dict | None:
    """EBU R128 loudness of the first audio stream (ffmpeg ebur128): integrated, range and true peak.

    A value is None when ffmpeg reports -inf, as for silence.
    """
    proc = _run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
        "loudness measurement",
    )
    # No summary in the log (an ffmpeg that prints it otherwise): the audio is there, its loudness unknown.
    return parse_loudness(proc.stderr.decode("utf-8", "replace")) or {"integrated_lufs": None, "range_lu": None, "true_peak_dbfs": None}


def parse_loudness(log: str) -> dict | None:
    """Integrated loudness, loudness range and true peak from the summary ebur128 writes to ffmpeg's log."""
    if "Summary:" not in log:
        return None
    summary = log.split("Summary:", 1)[1]

    def value(label: str) -> float | None:
        found = re.search(rf"{label}:\s+(-?(?:\d+(?:\.\d+)?|inf))", summary)
        if not found or "inf" in found.group(1):
            return None
        return float(found.group(1))

    return {"integrated_lufs": value("I"), "range_lu": value("LRA"), "true_peak_dbfs": value("Peak")}
