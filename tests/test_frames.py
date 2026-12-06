import shutil
import subprocess

import pytest

from watchreel.frames import extract, select_times


def gaps(times, duration):
    ts = sorted(times) + [duration]
    return [b - a for a, b in zip(ts, ts[1:])]


def test_respects_budget_and_keeps_start():
    picks = select_times(600, [(t, 0.5) for t in range(5, 600, 5)], max_frames=20)
    assert len(picks) == 20
    assert picks[0][1] == "start"
    assert [p[0] for p in picks] == sorted(p[0] for p in picks)


def test_strongest_scene_changes_win():
    scenes = [(100.0, 0.9), (101.0, 0.3), (300.0, 0.8), (450.0, 0.26), (500.0, 0.1)]
    picks = select_times(600, scenes, max_frames=10)
    scene_times = {p[0] for p in picks if p[1] == "scene"}
    assert {100.0, 300.0} <= scene_times
    assert 500.0 not in scene_times  # below the score floor
    assert next(p for p in picks if p[0] == 100.0)[2] == 0.9


def test_scene_changes_keep_minimum_gap():
    scenes = [(10.0 + i * 0.1, 0.9 - i * 0.01) for i in range(20)]
    picks = select_times(120, scenes, max_frames=10)
    scene_times = [p[0] for p in picks if p[1] == "scene"]
    assert len(scene_times) == 1  # min gap is 120/20 = 6 s


def test_static_long_video_gets_even_coverage():
    picks = select_times(1620, [], max_frames=40)
    assert len(picks) == 40
    assert max(gaps([p[0] for p in picks], 1620)) <= 1620 / 40 * 2


def test_short_clip_is_sampled_densely():
    picks = select_times(6.0, [], max_frames=40)
    assert len(picks) >= 12
    assert max(gaps([p[0] for p in picks], 6.0)) <= 0.5


def test_short_clip_still_capped():
    assert len(select_times(9.0, [], max_frames=5)) == 5


def test_degenerate_inputs():
    assert select_times(0, [], 10) == [(0.0, "start", None)]
    assert select_times(30, [], 0) == []
    assert select_times(30, [], 1) == [(0.1, "start", None)]


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
def test_extract_finds_cut_and_writes_files(tmp_path):
    video = tmp_path / "cut.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x240:d=6:r=25",
            "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=6:r=25",
            "-filter_complex", "[0][1]concat=n=2:v=1,format=yuv420p", str(video),
        ],
        check=True,
    )
    frames = extract(video, tmp_path / "frames", duration=12.0, max_frames=8)
    assert 1 <= len(frames) <= 8
    assert all((tmp_path / "frames" / f.path.split("/")[-1]).stat().st_size > 0 for f in frames)
    cut = [f for f in frames if f.reason == "scene"]
    assert cut and abs(cut[0].t - 6.0) < 0.1
