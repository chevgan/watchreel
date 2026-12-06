import shutil
import subprocess
from pathlib import Path

import pytest

from watchreel.ocr import merge


def test_repeated_text_merges_into_one_span():
    obs = [
        (1.0, []),
        (3.0, [("Как я смотрю видео", 0.95)]),
        (5.0, [("Как я смотрю видео", 0.9)]),
        (7.0, [("Kак я смотрю вилео", 0.8)]),  # OCR noise on the same caption
        (9.0, [("Claude Code", 0.97)]),
    ]
    spans = merge(obs)
    assert [(s.start, s.end, s.text, s.frames) for s in spans] == [
        (3.0, 7.0, "Как я смотрю видео", 3),
        (9.0, 9.0, "Claude Code", 1),
    ]


def test_one_missed_frame_does_not_split_span():
    obs = [(0.0, [("SALE 50%", 0.9)]), (1.0, []), (2.0, [("SALE 50%", 0.9)])]
    assert [(s.start, s.end) for s in merge(obs)] == [(0.0, 2.0)]


def test_long_absence_starts_new_span():
    obs = [(0.0, [("SALE 50%", 0.9)]), (1.0, []), (2.0, []), (3.0, [("SALE 50%", 0.9)])]
    assert [(s.start, s.end) for s in merge(obs)] == [(0.0, 0.0), (3.0, 3.0)]


def test_watermark_and_changing_captions_tracked_separately():
    obs = [
        (0.0, [("@creator", 0.9), ("первая фраза", 0.9)]),
        (2.0, [("@creator", 0.9), ("вторая мысль тут", 0.9)]),
        (4.0, [("@creator", 0.9), ("третья", 0.9)]),
    ]
    spans = merge(obs)
    assert ("@creator", 0.0, 4.0) in [(s.text, s.start, s.end) for s in spans]
    assert len(spans) == 4


def test_low_score_and_single_chars_dropped():
    obs = [(0.0, [("x", 0.99), ("blurry", 0.3), ("ok text", 0.9)])]
    assert [s.text for s in merge(obs)] == ["ok text"]


def _font() -> str | None:
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial Unicode.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(path).exists():
            return path
    if shutil.which("fc-match"):
        out = subprocess.run(["fc-match", "-f", "%{file}", "sans:lang=ru"], capture_output=True, text=True).stdout.strip()
        return out or None
    return None


def _has_drawtext() -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    return " drawtext " in out


@pytest.mark.skipif(not _has_drawtext() or _font() is None, reason="needs ffmpeg with drawtext and a Cyrillic font")
def test_cyrillic_and_latin_on_screen_text(tmp_path):
    from watchreel.frames import extract
    from watchreel.ocr import read_frames

    (tmp_path / "a.txt").write_text("Привет, мир!", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Claude Code", encoding="utf-8")
    font = _font()
    draw = "drawtext=fontfile='{f}':textfile='{t}':fontcolor=white:fontsize=72:x=(w-tw)/2:y=(h-th)/2"
    video = tmp_path / "text.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:d=4:r=25",
            "-f", "lavfi", "-i", "color=c=navy:s=1280x720:d=4:r=25",
            "-filter_complex",
            f"[0]{draw.format(f=font, t=tmp_path / 'a.txt')}[a];[1]{draw.format(f=font, t=tmp_path / 'b.txt')}[b];[a][b]concat=n=2:v=1,format=yuv420p",
            str(video),
        ],
        check=True,
    )
    frames = extract(video, tmp_path / "frames", duration=8.0, max_frames=8)
    spans = read_frames(frames)
    texts = {s.text: s for s in spans}
    assert "Привет, мир!" in texts and "Claude Code" in texts
    assert texts["Привет, мир!"].start < 1.0 and 3.0 <= texts["Привет, мир!"].end < 4.0
    assert texts["Claude Code"].start >= 4.0
