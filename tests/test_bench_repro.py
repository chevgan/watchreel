"""The benchmark's synthetic clips come out the same on every render, so two runs score the same clips."""

import hashlib
import shutil
import subprocess

import pytest

from bench import prepare

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def render(*args: str) -> str:
    """framemd5 of an FFmpeg lavfi render, as one hash (the per-frame lines without the header)."""
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args, "-f", "framemd5", "-"], capture_output=True, text=True, check=True).stdout
    return hashlib.md5("".join(line for line in out.splitlines(keepends=True) if not line.startswith("#")).encode()).hexdigest()


@pytest.mark.parametrize("name", sorted(prepare.SOURCES))
def test_video_sources_render_the_same_twice(name):
    args = ("-f", "lavfi", "-t", "1", "-i", prepare.SOURCES[name].format(s="96x64"))
    assert render(*args) == render(*args)


@pytest.mark.parametrize("name", sorted(prepare.AUDIO_SOURCES))
def test_audio_sources_render_the_same_twice(name):
    args = ("-f", "lavfi", "-t", "2", "-i", prepare.AUDIO_SOURCES[name])
    assert render(*args) == render(*args)
