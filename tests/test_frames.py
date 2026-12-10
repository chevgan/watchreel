import shutil
import subprocess
from itertools import pairwise

import pytest

from watchreel.frames import brief_events, extract, select_times
from watchreel.media import scene_changes


def gaps(times, duration):
    ts = sorted(times) + [duration]
    return [b - a for a, b in pairwise(ts)]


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


def test_brief_events_are_pictures_that_change_back_quickly():
    changes = [(3.2, 0.48), (3.72, 0.48), (9.0, 0.9), (15.12, 0.46), (15.2, 0.5), (20.0, 0.3), (20.3, 0.1)]
    # 3.2 -> 3.72 and 15.12 -> 15.2 are flashes; 9.0 is a cut that stays; 20.3 is too weak to end anything.
    assert brief_events(changes) == [(3.2, 0.48), (15.12, 0.46)]


def test_brief_events_win_over_scene_changes_next_to_them():
    # The sampled pass saw the flash at 47.25, after it had already started; the frame at
    # the flash onset (47.2) must be the one kept, and the min gap must not drop it.
    brief = [(47.2, 0.46), (66.08, 0.53), (101.4, 0.39)]
    picks = select_times(120, [(47.25, 0.9), (30.0, 0.5)], max_frames=40, brief=brief)
    times = [p[0] for p in picks]
    assert {47.2, 66.08, 101.4} <= set(times) and 47.25 not in times
    assert next(p for p in picks if p[0] == 47.2)[1:] == ("brief", 0.46)


def test_brief_events_take_at_most_a_quarter_of_the_budget():
    brief = [(t + 0.1, 0.5) for t in range(1, 60, 2)]
    picks = select_times(60, [], max_frames=20, brief=brief)
    assert len(picks) == 20 and sum(p[1] == "brief" for p in picks) == 5


def test_reel_keeps_the_end_of_the_opening_shot():
    # A 1:51 reel with its first cut at 2.5 s: the hook line is whole at 2.25 s, mid-transition at 2.5 s.
    scenes = [(2.5, 0.98), (5.0, 0.71), (10.0, 0.88), (17.0, 1.0)]
    picks = select_times(111.4, scenes, max_frames=40, first_cut=2.5)
    assert len(picks) == 40
    assert picks[:3] == [(0.1, "start", None), (2.25, "opening_end", None), (2.5, "scene", 0.98)]
    assert sum(p[1] == "opening_end" for p in picks) == 1
    assert all(p[1] != "opening_end" for p in select_times(111.4, scenes, max_frames=40))


def test_end_of_opening_shot_stays_within_the_budget():
    scenes = [(t + 0.5, 0.9) for t in range(1, 60)]
    picks = select_times(60, scenes, max_frames=10, first_cut=1.5)
    assert len(picks) == 10 and (1.25, "opening_end", None) in picks
    assert select_times(60, scenes, max_frames=1, first_cut=1.5) == [(0.1, "start", None)]


def test_an_opening_shorter_than_a_sampling_step_gets_no_second_frame():
    # A cut at 0.5 s: 0.25 s is the same opening the start frame at 0.1 s shows.
    assert all(p[1] != "opening_end" for p in select_times(30, [(0.5, 0.9)], max_frames=10, first_cut=0.5))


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


@needs_ffmpeg
def test_two_frame_flash_is_in_the_frames(tmp_path):
    # 29.97 fps, so frame times are not round numbers: the flash starts on frame 362
    # at 12.07873 s. Its time must not be rounded up past that frame.
    video = tmp_path / "flash.mp4"
    onset = 362 * 1001 / 30000
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:d=20:r=30000/1001",
            "-vf", "drawbox=x=0:y=0:w=iw:h=ih:color=0xFF00FF:t=fill:enable='between(n,362,363)',format=yuv420p", str(video),
        ],
        check=True,
    )
    scenes, changes = scene_changes(video)
    frames = extract(video, tmp_path / "frames", duration=20.0, max_frames=10, scenes=scenes, changes=changes)
    flash = [f for f in frames if f.reason == "brief"]
    assert len(flash) == 1 and onset - 0.001 <= flash[0].t <= onset
    pixel = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", flash[0].path, "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    assert pixel[0] > 200 and pixel[1] < 60 and pixel[2] > 200  # magenta


@needs_ffmpeg
def test_single_shot_that_pans_has_no_scene_errors(tmp_path):
    # A slow pan changes a little between frames, so only the 4 fps comparison scores it.
    # FFmpeg 9 failed the whole command when one of the two outputs got no frames.
    video = tmp_path / "pan.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:r=30:d=4,scroll=h=0.005",
            "-vf", "format=yuv420p", str(video),
        ],
        check=True,
    )
    scenes, changes = scene_changes(video)
    assert all(score > 0.1 for _, score in scenes)
    assert all(score > 0.15 for _, score in changes)
    assert (0.0, 0.0) not in scenes and (0.0, 0.0) not in changes
