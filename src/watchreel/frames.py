"""Key frame choice: scene changes first, then even coverage of what is left."""

from __future__ import annotations

from pathlib import Path

from . import media
from .report import Frame

DEFAULT_MAX_FRAMES = 40
SHORT_CLIP_S = 10.0
SHORT_CLIP_STEP_S = 0.5
SCENE_MIN_SCORE = 0.2
SCENE_SHARE = 0.7  # part of the budget scene changes may take


def select_times(
    duration: float,
    scenes: list[tuple[float, float]],
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> list[tuple[float, str, float | None]]:
    """Choose frame times as (t, reason, scene_score), sorted by t.

    * The opening frame is always kept (it carries the hook in short videos).
    * Strongest scene changes are taken next, never closer than a minimum gap.
    * The largest remaining gaps are split until the budget is used or every
      gap is small enough. Clips shorter than ~10 s are sampled every 0.5 s.
    """
    if max_frames <= 0:
        return []
    if not duration or duration <= 0:
        return [(0.0, "start", None)]

    start = min(0.1, duration / 2)
    picks: list[tuple[float, str, float | None]] = [(start, "start", None)]
    min_gap = max(0.25, duration / (max_frames * 2))
    scene_budget = max(0, int(max_frames * SCENE_SHARE) - 1)

    strong = sorted((s for s in scenes if s[1] >= SCENE_MIN_SCORE and 0 < s[0] < duration), key=lambda s: -s[1])
    for t, score in strong:
        if scene_budget <= 0 or len(picks) >= max_frames:
            break
        if all(abs(t - p[0]) >= min_gap for p in picks):
            picks.append((round(t, 3), "scene", score))
            scene_budget -= 1

    target_gap = SHORT_CLIP_STEP_S if duration < SHORT_CLIP_S else duration / max_frames
    while len(picks) < max_frames:
        times = sorted(p[0] for p in picks) + [duration]
        gaps = [(b - a, a, b) for a, b in zip(times, times[1:])]
        width, a, b = max(gaps)
        if width <= target_gap:
            break
        # The tail gap ends at the video end, where there is no frame: fill
        # at its middle like any other gap.
        picks.append((round((a + b) / 2, 3), "interval", None))

    return sorted(picks)


def extract(path: Path, out_dir: Path, duration: float, max_frames: int = DEFAULT_MAX_FRAMES, scenes: list[tuple[float, float]] | None = None) -> list[Frame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if scenes is None:
        scenes = media.scene_changes(path)
    frames = []
    for i, (t, reason, score) in enumerate(select_times(duration, scenes, max_frames), 1):
        dest = out_dir / f"frame_{i:03d}_{t:09.3f}s.jpg"
        if media.extract_frame(path, t, dest):
            frames.append(Frame(t=t, path=str(dest), reason=reason, scene_score=score))
    return frames
