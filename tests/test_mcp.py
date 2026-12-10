"""The MCP server, driven by a client from the same SDK.

Most tests connect in process; one starts `watchreel mcp` as a real stdio
subprocess, the way Claude Code, Codex and Cursor run it.
"""

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version

import pytest
from mcp import Client, StdioServerParameters
from mcp.types import ImageContent, ListRootsResult, Root, TextContent

from watchreel.mcp_server import _label, server
from watchreel.report import (
    Frame,
    Frames,
    Metadata,
    Report,
    Segment,
    SourceInfo,
    Transcript,
)

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def video(tmp_path):
    # 4 s, no audio: a test pattern then blue, vertical.
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=180x320:d=2:r=25",
            "-f", "lavfi", "-i", "color=c=blue:s=180x320:d=2:r=25",
            "-filter_complex", "[0][1]concat=n=2:v=1,format=yuv420p", str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture
def report_path(tmp_path, video):
    report = Report(
        source=SourceInfo(input=str(video), kind="file", media_path=str(video)),
        metadata=Metadata(duration=4.0),
        has_speech=True,
        transcript=Transcript(
            source="whisper",
            language="en",
            segments=[
                Segment(start=0.0, end=1.5, text="Hello there."),
                Segment(start=1.5, end=2.5, text="Thanks for watching!", suspect=True, suspect_reasons=["non_speech_audio"]),
                Segment(start=3.0, end=4.0, text="Bye now."),
            ],
        ),
        frames=Frames(dir=str(tmp_path), items=[Frame(t=0.1, path=str(tmp_path / "none.jpg"), reason="start")]),
    )
    path = tmp_path / "report.json"
    path.write_text(report.to_json(), encoding="utf-8")
    return path


async def test_initialize_reports_the_package_version():
    async with Client(server) as client:
        info = client.server_info
    assert info.name == "watchreel" and info.version == version("watchreel")


async def test_get_transcript_names_the_speaker(tmp_path):
    report = Report(
        source=SourceInfo(input="talk.mp4", kind="file"),
        has_speech=True,
        transcript=Transcript(source="whisper", language="en", segments=[Segment(0.0, 2.0, "How did you start?", speaker="S1"), Segment(2.0, 4.0, "By accident.", speaker="S2")]),
    )
    path = tmp_path / "report.json"
    path.write_text(report.to_json(), encoding="utf-8")
    async with Client(server) as client:
        result = await client.call_tool("get_transcript", {"report_path": str(path)})
    assert result.content[0].text.splitlines()[1:] == ["[0:00–0:02] S1: How did you start?", "[0:02–0:04] S2: By accident."]


async def test_get_transcript_gives_the_second_of_each_word_when_asked(tmp_path):
    from watchreel.report import Word

    seg = Segment(41.0, 42.0, "Жми на ссылку.", words=[Word(41.0, 41.2, "Жми", 0.99), Word(41.2, 41.35, "на", 0.98), Word(41.35, 42.0, "ссылку.", 0.97)])
    report = Report(
        source=SourceInfo(input="reel.mp4", kind="file"),
        has_speech=True,
        transcript=Transcript(source="whisper", language="ru", segments=[Segment(40.0, 41.0, "Смотри.", words=None), seg]),
    )
    path = tmp_path / "report.json"
    path.write_text(report.to_json(), encoding="utf-8")
    async with Client(server) as client:
        plain = await client.call_tool("get_transcript", {"report_path": str(path), "start": 40})
        timed = await client.call_tool("get_transcript", {"report_path": str(path), "start": 40, "words": True})
    assert plain.content[0].text.splitlines()[1:] == ["[0:40–0:41] Смотри.", "[0:41–0:42] Жми на ссылку."]
    assert timed.content[0].text.splitlines()[1:] == ["[0:40–0:41] Смотри.", "[0:41–0:42] Жми на ссылку.", "    [41.00] Жми [41.20] на [41.35] ссылку."]
    async with Client(server) as client:
        older = await client.call_tool("get_transcript", {"report_path": str(path), "end": 41, "words": True})
    assert older.content[0].text.splitlines()[-1].startswith("No word times in this report")


async def test_analyze_video_with_speakers_on_a_silent_video(tmp_path, video):
    async with Client(server) as client:
        result = await client.call_tool("analyze_video", {"source": str(video), "ocr": False, "out_dir": str(tmp_path / "out"), "num_speakers": 2})
    assert not result.is_error, result.content
    assert "**Speakers:** 0" in result.content[0].text and "no audio: speakers skipped" in result.content[0].text
    assert json.loads((tmp_path / "out" / "report.json").read_text())["speakers"] == []


async def test_analyze_video_transcript_only_keeps_no_frames(tmp_path, video):
    out = tmp_path / "out"
    async with Client(server) as client:
        result = await client.call_tool("analyze_video", {"source": str(video), "out_dir": str(out), "transcript_only": True})
        both = await client.call_tool("analyze_video", {"source": str(video), "out_dir": str(out), "transcript_only": True, "mode": "reel"})
    assert not result.is_error, result.content
    text = result.content[0].text
    assert f"report.md: {out / 'report.md'}" in text and "frames:" not in text and "## Key frames" not in text
    assert not (out / "frames").exists()
    data = json.loads((out / "report.json").read_text())
    assert data["frames"]["items"] == [] and data["ocr"]["engine"] is None
    assert both.is_error and "one or the other" in both.content[0].text


async def test_lists_four_tools():
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"analyze_batch", "analyze_video", "get_frames", "get_transcript"}
    assert "source" in tools["analyze_video"].input_schema["required"]
    assert set(tools["get_frames"].input_schema["properties"]) >= {"report_path", "timestamps", "start", "end"}


async def test_analyze_video_subtitles_policy_defaults_to_manual():
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    subtitles = tools["analyze_video"].input_schema["properties"]["subtitles"]
    assert subtitles["enum"] == ["manual", "any", "off"] and subtitles["default"] == "manual"


async def test_every_tool_has_a_title_and_safety_hints():
    # Tool directories (Claude's among them) require a title and readOnlyHint/destructiveHint.
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    for tool in tools.values():
        assert tool.title and tool.annotations.title == tool.title
    analyze = tools["analyze_video"].annotations
    assert analyze.read_only_hint is False and analyze.destructive_hint is False and analyze.open_world_hint is True
    for name in ("get_frames", "get_transcript"):
        assert tools[name].annotations.read_only_hint is True and tools[name].annotations.open_world_hint is False


async def test_get_transcript_window_marks_suspect_text(report_path):
    async with Client(server) as client:
        result = await client.call_tool("get_transcript", {"report_path": str(report_path), "start": 1.0, "end": 2.8})
    assert not result.is_error
    text = result.content[0].text
    assert "Hello there." in text
    assert "SUSPECT" in text and "Thanks for watching!" in text
    assert "Bye now." not in text


async def test_get_transcript_empty_range(report_path):
    async with Client(server) as client:
        result = await client.call_tool("get_transcript", {"report_path": str(report_path), "start": 2.6, "end": 2.9})
    assert "No transcript segments" in result.content[0].text


async def test_get_transcript_says_speech_was_not_transcribed(tmp_path):
    report = Report(
        source=SourceInfo(input="clip.mp4", kind="file"),
        has_speech=True,
        transcript=Transcript(source="whisper", language="ru", segments=[Segment(0.0, 8.8, "Его зовут Илья."), Segment(8.8, 16.5, ""), Segment(16.5, 20.0, "12-й год.")]),
    )
    path = tmp_path / "report.json"
    path.write_text(report.to_json(), encoding="utf-8")
    async with Client(server) as client:
        result = await client.call_tool("get_transcript", {"report_path": str(path)})
    lines = result.content[0].text.splitlines()
    assert lines[2].startswith("[0:09–0:16] (speech, not transcribed)")
    assert lines[1].endswith("Его зовут Илья.") and lines[3].endswith("12-й год.")


async def test_get_frames_returns_images_at_timestamps(report_path):
    async with Client(server) as client:
        result = await client.call_tool("get_frames", {"report_path": str(report_path), "timestamps": [0.5, 3.0]})
    assert not result.is_error
    images = [c for c in result.content if isinstance(c, ImageContent)]
    labels = [c.text for c in result.content if isinstance(c, TextContent)]
    assert len(images) == 2 and all(i.mime_type == "image/jpeg" and len(i.data) > 100 for i in images)
    assert labels[0].startswith("frame at 0:00.5") and labels[1].startswith("frame at 0:03.0")


async def test_get_frames_range_samples_evenly(report_path):
    async with Client(server) as client:
        result = await client.call_tool("get_frames", {"report_path": str(report_path), "start": 0, "end": 4, "count": 4})
    assert len([c for c in result.content if isinstance(c, ImageContent)]) == 4


async def test_get_frames_bad_report_is_a_tool_error(tmp_path):
    async with Client(server) as client:
        result = await client.call_tool("get_frames", {"report_path": str(tmp_path / "missing.json"), "timestamps": [1]})
    assert result.is_error and "report not found" in result.content[0].text


async def test_analyze_video_reports_progress_and_returns_paths(tmp_path, video):
    progress = []

    async def on_progress(value, total, message):
        progress.append(message)

    async with Client(server) as client:
        result = await client.call_tool(
            "analyze_video",
            {"source": str(video), "out_dir": str(tmp_path / "out"), "mode": "reel", "ocr": False},
            progress_callback=on_progress,
        )
    assert not result.is_error, result.content
    text = result.content[0].text
    assert text.startswith("# clip") and "## Reel" in text
    report_json = tmp_path / "out" / "report.json"
    assert f"report.json: {report_json}" in text
    assert json.loads(report_json.read_text())["reel"]["cuts"]
    assert any(m and "stage frames" in m for m in progress)


async def test_analyze_video_timeout_is_explicit(tmp_path, video):
    async with Client(server) as client:
        result = await client.call_tool("analyze_video", {"source": str(video), "out_dir": str(tmp_path / "o"), "timeout_s": 0.01})
    assert result.is_error and "did not finish in" in result.content[0].text


async def test_analyze_video_missing_file_is_a_tool_error(tmp_path):
    async with Client(server) as client:
        result = await client.call_tool("analyze_video", {"source": str(tmp_path / "nope.mp4"), "out_dir": str(tmp_path / "o")})
    assert result.is_error and "no such file" in result.content[0].text


def roots_callback(*dirs):
    async def list_roots(context):
        return ListRootsResult(roots=[Root(uri=d.as_uri()) for d in dirs])

    return list_roots


async def test_relative_paths_resolve_against_client_roots(tmp_path, video, monkeypatch):
    # Hosts like Codex start the server in the plugin folder; the user's files are in the project root.
    project, plugin_dir = tmp_path / "project", tmp_path / "plugin"
    project.mkdir()
    plugin_dir.mkdir()
    shutil.move(video, project / "clip.mp4")
    monkeypatch.chdir(plugin_dir)
    async with Client(server, list_roots_callback=roots_callback(project)) as client:
        result = await client.call_tool("analyze_video", {"source": "clip.mp4", "out_dir": "out", "ocr": False})
    assert not result.is_error, result.content
    assert f"report.json: {project / 'out' / 'report.json'}" in result.content[0].text
    assert (project / "out" / "report.json").is_file() and not list(plugin_dir.iterdir())


async def test_default_output_goes_to_the_project_root(tmp_path, video, monkeypatch):
    # The user runs the agent in their project; the report should land there, as with the command line.
    project, plugin_dir = tmp_path / "project", tmp_path / "plugin"
    project.mkdir()
    plugin_dir.mkdir()
    monkeypatch.chdir(plugin_dir)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    async with Client(server, list_roots_callback=roots_callback(project)) as client:
        result = await client.call_tool("analyze_video", {"source": str(video), "ocr": False})
    assert not result.is_error, result.content
    (out,) = (project / "watchreel-out").glob("clip-*")
    text = result.content[0].text
    assert f"report.md: {out / 'report.md'}" in text and f"report.json: {out / 'report.json'}" in text
    assert (out / "report.md").is_file() and (out / "frames").is_dir()
    assert not (tmp_path / "cache").exists() and not list(plugin_dir.iterdir())
    # The downloaded video must not show up in the user's git status.
    assert (project / "watchreel-out" / ".gitignore").read_text().splitlines()[-1] == "*"


async def test_default_output_without_roots_goes_to_the_cache(tmp_path, video, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    async with Client(server) as client:
        result = await client.call_tool("analyze_video", {"source": str(video), "ocr": False})
    assert not result.is_error, result.content
    (out,) = (tmp_path / "cache" / "watchreel" / "runs").iterdir()
    assert f"report.md: {out / 'report.md'}" in result.content[0].text
    assert not (tmp_path / "watchreel-out").exists()


async def test_default_output_falls_back_to_the_cache_when_the_root_is_not_a_folder(tmp_path, video, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    not_a_folder = tmp_path / "notes.txt"
    not_a_folder.write_text("x")
    async with Client(server, list_roots_callback=roots_callback(not_a_folder)) as client:
        result = await client.call_tool("analyze_video", {"source": str(video), "ocr": False})
    assert not result.is_error, result.content
    (out,) = (tmp_path / "cache" / "watchreel" / "runs").iterdir()
    assert f"report.md: {out / 'report.md'}" in result.content[0].text


async def test_relative_source_is_looked_up_in_every_root(tmp_path, video, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    shutil.move(video, project / "clip.mp4")
    monkeypatch.chdir(tmp_path)
    async with Client(server, list_roots_callback=roots_callback(tmp_path / "docs", project)) as client:
        result = await client.call_tool("analyze_video", {"source": "clip.mp4", "out_dir": str(tmp_path / "o"), "ocr": False})
    assert not result.is_error, result.content
    assert json.loads((tmp_path / "o" / "report.json").read_text())["source"]["input"] == str(project / "clip.mp4")


async def test_relative_path_not_in_any_root_names_the_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with Client(server, list_roots_callback=roots_callback(tmp_path / "project")) as client:
        result = await client.call_tool("analyze_video", {"source": "clip.mp4", "out_dir": str(tmp_path / "o")})
    text = result.content[0].text
    assert result.is_error and "clip.mp4" in text and str(tmp_path / "project") in text and "absolute path" in text


async def test_relative_path_without_roots_names_the_server_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with Client(server) as client:
        result = await client.call_tool("analyze_video", {"source": "clip.mp4", "out_dir": str(tmp_path / "o")})
    text = result.content[0].text
    assert result.is_error and os.getcwd() in text and "absolute path" in text


async def test_stdio_subprocess_serves_frames_as_images(report_path):
    params = StdioServerParameters(command=sys.executable, args=["-m", "watchreel.cli", "mcp"])
    async with Client(params) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        result = await client.call_tool("get_frames", {"report_path": str(report_path), "timestamps": [1.0]})
    assert names == {"analyze_batch", "analyze_video", "get_frames", "get_transcript"}
    assert any(isinstance(c, ImageContent) for c in result.content)


@pytest.mark.parametrize(("tool", "report"), [("analyze_video", "report.md"), ("analyze_batch", "summary.md")])
@pytest.mark.parametrize("model", ["large-v3-turbo", None])
async def test_analysis_tools_pass_the_model_on(tmp_path, monkeypatch, tool, report, model):
    from watchreel import mcp_server

    seen = []

    async def run_cli(cmd, ctx, timeout_s, hint=""):
        seen.append(cmd)
        (tmp_path / report).write_text("# report\n", encoding="utf-8")

    monkeypatch.setattr(mcp_server, "_run_cli", run_cli)
    args = {"source": "https://example.com/v", "out_dir": str(tmp_path)} | ({"model": model} if model else {})
    async with Client(server) as client:
        result = await client.call_tool(tool, args)
    assert not result.is_error
    (cmd,) = seen
    if model:
        assert cmd[cmd.index("--model") + 1] == model
    else:
        assert "--model" not in cmd


async def test_analyze_batch_rejects_a_limit_out_of_range(tmp_path):
    async with Client(server) as client:
        result = await client.call_tool("analyze_batch", {"source": "https://example.com/list", "limit": 0, "out_dir": str(tmp_path)})
    assert result.is_error and "between 1 and 50" in result.content[0].text


def test_frame_label_rounds_before_splitting_minutes():
    assert _label(59.96) == "1:00.0"
    assert _label(119.97) == "2:00.0"
    assert _label(61.04) == "1:01.0"
    assert _label(5.0) == "0:05.0"


@pytest.mark.parametrize(("tool", "report"), [("analyze_video", "report.md"), ("analyze_batch", "summary.md")])
@pytest.mark.parametrize(("args", "flags"), [({}, []), ({"ocr": True}, ["--ocr"]), ({"ocr_cjk": True}, ["--ocr-cjk"])])
async def test_on_screen_text_is_read_only_when_asked(tmp_path, monkeypatch, tool, report, args, flags):
    # From 0.8.0 OCR is off unless the agent asks for it.
    from watchreel import mcp_server

    if tool == "analyze_batch" and "ocr_cjk" in args:
        pytest.skip("analyze_batch has no ocr_cjk")
    seen = []

    async def run_cli(cmd, ctx, timeout_s, hint=""):
        seen.append(cmd)
        (tmp_path / report).write_text("# report\n", encoding="utf-8")

    monkeypatch.setattr(mcp_server, "_run_cli", run_cli)
    async with Client(server) as client:
        result = await client.call_tool(tool, {"source": "https://example.com/v", "out_dir": str(tmp_path)} | args)
    assert not result.is_error
    (cmd,) = seen
    assert [a for a in cmd if "ocr" in a] == flags


async def test_transcript_only_with_ocr_is_a_tool_error(tmp_path):
    async with Client(server) as client:
        result = await client.call_tool("analyze_video", {"source": "https://example.com/v", "out_dir": str(tmp_path), "transcript_only": True, "ocr": True})
    assert result.is_error and "use one or the other" in result.content[0].text
