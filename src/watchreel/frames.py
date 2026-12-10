"""Key frame choice: brief events and scene changes first, then even coverage of what is left."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

from . import media
from .report import Frame

DEFAULT_MAX_FRAMES = 40
SHORT_CLIP_S = 10.0
SHORT_CLIP_STEP_S = 0.5
SCENE_MIN_SCORE = 0.2
SCENE_SHARE = 0.7  # part of the budget scene changes may take
BRIEF_MAX_S = 0.6  # a picture that changes in and out again within this time is a brief event (a flash)
BRIEF_SHARE = 0.25  # part of the budget brief events may take
# The end of the opening shot is taken this long before the first cut: one step
# of the sampling that finds cuts, so the frame is the last sample of that shot.
OPENING_END_BEFORE_S = 1 / media.SCENE_SAMPLE_FPS


def brief_events(changes: list[tuple[float, float]], max_s: float = BRIEF_MAX_S, min_score: float = SCENE_MIN_SCORE) -> list[tuple[float, float]]:
    """(time, score) of pictures that stay on screen for at most `max_s`.

    `changes` are every-frame scene-change scores. A change followed by
    another one within `max_s` means what appeared at the first is gone by
    the second: a flash, a very short shot. Sampling at a few frames per
    second misses these; the frame at the first change shows them. The score
    is the weaker of the two changes. ffmpeg's scene score does not see the
    end of a flash only one frame long, so those are not found.
    """
    strong = sorted((t, s) for t, s in changes if s >= min_score)
    return [(t1, min(s1, s2)) for (t1, s1), (t2, s2) in pairwise(strong) if t2 - t1 <= max_s]


def select_times(
    duration: float,
    scenes: list[tuple[float, float]],
    max_frames: int = DEFAULT_MAX_FRAMES,
    brief: list[tuple[float, float]] | None = None,
    first_cut: float | None = None,
) -> list[tuple[float, str, float | None]]:
    """Choose frame times as (t, reason, scene_score), sorted by t.

    * The opening frame is always kept (it carries the hook in short videos).
    * With `first_cut` (reel mode), the last moment of the opening shot is
      kept too, `OPENING_END_BEFORE_S` before the cut. Text that types or
      fades in over the opening is complete there, while the frame at the
      cut can be mid-transition. It does not keep a scene frame at the cut
      out: the two show different shots.
    * Brief events (`brief`, from `brief_events`) come next, strongest first,
      up to a quarter of the budget: they are gone before the next sample.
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
    opening_end = None
    if first_cut is not None and len(picks) < max_frames:
        t = round(first_cut - OPENING_END_BEFORE_S, 3)
        # An opening shorter than one sampling step is the first frame already.
        if t - start >= OPENING_END_BEFORE_S and t < duration:
            opening_end = (t, "opening_end", None)
            picks.append(opening_end)
            scene_budget -= 1

    brief_budget = int(max_frames * BRIEF_SHARE)
    for t, score in sorted((b for b in brief or [] if 0 < b[0] < duration), key=lambda b: -b[1]):
        if brief_budget <= 0 or len(picks) >= max_frames:
            break
        # Brief events only need to be apart from each other, not spread out.
        if all(abs(t - p[0]) >= BRIEF_MAX_S for p in picks if p is not opening_end):
            picks.append((t, "brief", score))
            brief_budget -= 1
            scene_budget -= 1

    strong = sorted((s for s in scenes if s[1] >= SCENE_MIN_SCORE and 0 < s[0] < duration), key=lambda s: -s[1])
    for t, score in strong:
        if scene_budget <= 0 or len(picks) >= max_frames:
            break
        if all(abs(t - p[0]) >= min_gap for p in picks if p is not opening_end):
            picks.append((round(t, 3), "scene", score))
            scene_budget -= 1

    target_gap = SHORT_CLIP_STEP_S if duration < SHORT_CLIP_S else duration / max_frames
    while len(picks) < max_frames:
        times = sorted(p[0] for p in picks) + [duration]
        gaps = [(b - a, a, b) for a, b in pairwise(times)]
        width, a, b = max(gaps)
        if width <= target_gap:
            break
        # The tail gap ends at the video end, where there is no frame: fill
        # at its middle like any other gap.
        picks.append((round((a + b) / 2, 3), "interval", None))

    return sorted(picks)


def extract(
    path: Path,
    out_dir: Path,
    duration: float,
    max_frames: int = DEFAULT_MAX_FRAMES,
    scenes: list[tuple[float, float]] | None = None,
    changes: list[tuple[float, float]] | None = None,
    first_cut: float | None = None,
) -> list[Frame]:
    """Extract key frames. `scenes` and `changes` are the two lists of `media.scene_changes`; `first_cut` as in `select_times`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if scenes is None:
        scenes, changes = media.scene_changes(path)
    frames = []
    for i, (t, reason, score) in enumerate(select_times(duration, scenes, max_frames, brief_events(changes or []), first_cut), 1):
        dest = out_dir / f"frame_{i:03d}_{t:09.3f}s.jpg"
        if media.extract_frame(path, t, dest):
            frames.append(Frame(t=t, path=str(dest), reason=reason, scene_score=score))
    return frames
