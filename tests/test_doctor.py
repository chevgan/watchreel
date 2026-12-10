"""`watchreel doctor`: each check with what it would find on a broken and on a working machine."""

import json
import os
import subprocess
import sys
from datetime import date
from types import SimpleNamespace

import pytest

from watchreel import doctor
from watchreel.cli import main as cli
from watchreel.doctor import FAIL, NOTE, OK, WARN, Check


def test_missing_ffmpeg_fails_and_says_how_to_install_it():
    check = doctor.check_tool("ffmpeg", which=lambda name: None)
    assert check.status == FAIL and "not found on PATH" in check.detail
    assert check.fix == doctor.ffmpeg_fix()
    assert doctor.ffmpeg_fix("darwin") == "brew install ffmpeg"
    assert "apt-get install ffmpeg" in doctor.ffmpeg_fix("linux")


def test_ffmpeg_that_is_found_reports_its_version_and_place():
    def run(cmd, **kw):
        return SimpleNamespace(stdout="ffprobe version 7.1.1 Copyright (c) 2007-2026 the FFmpeg developers\nbuilt with ...")

    check = doctor.check_tool("ffprobe", which=lambda name: "/usr/bin/ffprobe", run=run)
    assert (check.status, check.detail) == (OK, "7.1.1 at /usr/bin/ffprobe")


def test_ffmpeg_that_does_not_start_fails():
    def run(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd)

    check = doctor.check_tool("ffmpeg", which=lambda name: "/broken/ffmpeg", run=run)
    assert check.status == FAIL and "/broken/ffmpeg does not start" in check.detail


def test_library_that_does_not_load_fails_with_the_reason():
    def load(module):
        raise ImportError("libctranslate2.so: cannot open shared object file")

    check = doctor.check_library("ctranslate2", "ctranslate2", "speech recognition", load=load)
    assert check.status == FAIL
    assert "speech recognition will not work" in check.detail and "cannot open shared object file" in check.detail
    assert "--python 3.12" in check.fix


def test_old_yt_dlp_is_a_warning_and_a_fresh_one_is_ok(monkeypatch):
    monkeypatch.setattr(doctor, "version", lambda dist: "2026.01.15")
    old = doctor.check_library("yt-dlp", "yt_dlp", "downloads", load=lambda m: None, today=date(2026, 12, 7))
    assert old.status == WARN and "326 days old" in old.detail and old.fix == "uv tool upgrade watchreel"
    fresh = doctor.check_library("yt-dlp", "yt_dlp", "downloads", load=lambda m: None, today=date(2026, 2, 1))
    assert (fresh.status, fresh.detail) == (OK, "2026.01.15")
    assert doctor.yt_dlp_age_days("not a date", date(2026, 1, 1)) is None
    assert doctor.yt_dlp_age_days("2026.13.45", date(2026, 1, 1)) is None


def test_models_not_downloaded_yet_are_notes_with_their_size(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    checks = doctor.check_models("large-v3", cached=lambda model: False)
    assert [c.status for c in checks] == [NOTE, NOTE, NOTE]
    assert "about 3 GB" in checks[0].detail and "13 MB" in checks[1].detail and "35 MB" in checks[2].detail


def test_downloaded_models_are_ok(tmp_path, monkeypatch):
    from watchreel import speakers

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    (tmp_path / "watchreel/rapidocr").mkdir(parents=True)
    for name in ("det.onnx", "cls.onnx", "rec.onnx"):
        (tmp_path / "watchreel/rapidocr" / name).write_bytes(b"x")
    (tmp_path / "watchreel/speakers").mkdir()
    for model in (speakers.SEGMENTATION, speakers.EMBEDDING):
        (tmp_path / "watchreel/speakers" / model.file).write_bytes(b"x")
    checks = doctor.check_models("small", cached=lambda model: True)
    assert [c.status for c in checks] == [OK, OK, OK]


def test_one_text_model_of_three_is_not_downloaded(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    (tmp_path / "watchreel/rapidocr").mkdir(parents=True)
    (tmp_path / "watchreel/rapidocr/det.onnx").write_bytes(b"x")
    assert doctor.check_models(None)[0].status == NOTE


def test_cache_folder_that_cannot_be_read_is_a_warning_not_a_crash(tmp_path, monkeypatch):
    locked = tmp_path / "locked"
    (locked / "watchreel").mkdir(parents=True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(locked))
    (locked / "watchreel").chmod(0o000)
    try:
        if os.access(locked / "watchreel", os.R_OK):
            pytest.skip("this user reads any folder (root, or Windows)")
        checks = doctor.check_models(None) + [doctor.check_disk()]
    finally:
        (locked / "watchreel").chmod(0o700)
    assert [c.status for c in checks] == [WARN, WARN, WARN]
    assert all("chown" in c.fix and str(locked / "watchreel") in c.fix for c in checks)


def test_cache_folder_without_write_permission_is_a_warning(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(doctor.os, "access", lambda path, mode: False)
    check = doctor.check_disk(usage=lambda path: SimpleNamespace(free=200e9))
    assert check.status == WARN and "no permission to write" in check.detail


def test_low_disk_space_is_a_warning(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "not-there-yet"))
    low = doctor.check_disk(usage=lambda path: SimpleNamespace(free=1.5e9))
    assert low.status == WARN and "1.5 GB free" in low.detail and str(tmp_path) in low.detail
    assert doctor.check_disk(usage=lambda path: SimpleNamespace(free=200e9)).status == OK


def command_in(folder):
    folder.mkdir()
    (folder / "watchreel").write_text("#!/bin/sh\n")
    (folder / "watchreel").chmod(0o755)
    return folder


def test_command_off_path_is_a_note_not_a_failure(tmp_path):
    check = doctor.check_command(path=str(tmp_path), own_folder=tmp_path / "env")
    assert check.status == NOTE and check.fix is None and "uv tool update-shell" in check.detail


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in command is a shell script")
def test_command_that_only_uvx_put_on_path_is_not_counted(tmp_path):
    # uvx and `uv run` put their environment first on PATH; an MCP client does not have it there
    env, tools = command_in(tmp_path / "env"), tmp_path / "tools"
    path = os.pathsep.join([str(env), str(tools)])
    only_here = doctor.check_command(path=path, own_folder=env)
    assert only_here.status == NOTE and "only inside this run" in only_here.detail and "uv tool install --python 3.12 watchreel" in only_here.detail
    command_in(tools)
    installed = doctor.check_command(path=path, own_folder=env)
    assert (installed.status, installed.detail) == (OK, f"on PATH at {tools / 'watchreel'}")


def test_text_report_shows_fixes_and_counts_failures():
    head = {"watchreel": "0.6.0", "python": "3.12.7", "platform": "Linux"}
    checks = [Check("ffmpeg", FAIL, "not found on PATH", "brew install ffmpeg"), Check("disk", OK, "200 GB free")]
    text = doctor.to_text(head, checks)
    assert text.splitlines()[0] == "watchreel 0.6.0, Python 3.12.7, Linux"
    assert "fail  ffmpeg  not found on PATH" in text and "fix: brew install ffmpeg" in text
    assert text.splitlines()[-1] == "1 thing to fix before watchreel can run (marked fail)."
    assert doctor.to_text(head, checks[1:]).splitlines()[-1] == "watchreel can run here."
    report = json.loads(doctor.to_json(head, checks))
    assert report["ready"] is False and report["checks"][0] == {"name": "ffmpeg", "status": "fail", "detail": "not found on PATH", "fix": "brew install ffmpeg"}


def test_exit_code_is_6_when_something_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda: [Check("ffmpeg", FAIL, "not found on PATH", "brew install ffmpeg")])
    assert cli(["doctor"]) == 6
    assert "fail  ffmpeg" in capsys.readouterr().out
    monkeypatch.setattr(doctor, "run_checks", lambda: [Check("ffmpeg", OK, "7.1 at /usr/bin/ffmpeg")])
    assert cli(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ready"] is True


def test_home_folder_is_not_printed(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor.Path, "home", lambda: tmp_path)
    assert doctor._home_as_tilde(f"downloaded, in {tmp_path}/.cache/watchreel") == "downloaded, in ~/.cache/watchreel"


def test_doctor_does_not_open_a_network_connection(monkeypatch):
    # The whole command on this machine, with every way out of it closed.
    # The checks catch what a library raises, so the calls are counted and not only refused.
    import socket

    calls = []

    def refuse(*a, **kw):
        calls.append(a)
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    checks = doctor.run_checks()
    assert calls == []
    assert {c.name for c in checks} >= {"ffmpeg", "ffprobe", "yt-dlp", "disk", "watchreel command"}
    assert all(c.status in (OK, NOTE, WARN, FAIL) for c in checks)


def test_speech_device_names_the_model_set_in_the_environment(monkeypatch):
    from watchreel import speech

    monkeypatch.setattr(speech, "resolve_device", lambda requested: "cuda")
    monkeypatch.setenv("WATCHREEL_MODEL", "medium")
    check, model, detector = doctor.check_speech_device()
    assert model == "medium" and detector is None and check.detail.endswith("model medium (from WATCHREEL_MODEL)")
    monkeypatch.delenv("WATCHREEL_MODEL")
    check, model, detector = doctor.check_speech_device()
    assert "WATCHREEL_MODEL" not in check.detail and model == "large-v3"


def test_a_wrong_model_in_the_environment_fails(monkeypatch, tmp_path):
    from watchreel import speech

    monkeypatch.setattr(speech, "resolve_device", lambda requested: "mps")
    monkeypatch.setenv("WATCHREEL_MODEL", "foo")
    check, model, detector = doctor.check_speech_device()
    assert check.status == FAIL and (model, detector) == (None, None)
    assert "speech model 'foo' (set in WATCHREEL_MODEL) is not a faster-whisper model name" in check.detail
    assert check.fix.startswith("unset WATCHREEL_MODEL")
    # A model without a known size says it is downloaded, not "about some".
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert doctor.check_models("medium", cached=lambda name: False)[0].detail == "medium is not downloaded yet: the first run with speech downloads it"


def test_on_the_apple_gpu_doctor_names_and_checks_the_model_that_tells_the_language(monkeypatch, tmp_path):
    from watchreel import speech

    monkeypatch.setattr(speech, "resolve_device", lambda requested: "mps")
    monkeypatch.delenv("WATCHREEL_MODEL", raising=False)
    check, model, detector = doctor.check_speech_device()
    assert (model, detector) == ("large-v3-turbo", "small")
    assert check.detail == "the Apple GPU (mps), model large-v3-turbo; small tells the language"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    checks = doctor.check_models(model, cached=lambda name: name == "large-v3-turbo", detector=detector)
    assert [(c.name, c.status) for c in checks[:2]] == [("speech model", OK), ("language check", NOTE)]
    assert checks[1].detail == "small is not downloaded yet: the first run with speech downloads about 0.5 GB"
