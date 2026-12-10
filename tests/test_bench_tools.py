"""The benchmark runs watchreel as a user would, and says which speech model it measured."""

import json
import subprocess

from bench import tools


def test_watchreel_runs_with_the_default_model_and_records_it(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHREEL_MODEL", "tiny")
    seen = {}

    def fake_timed(cmd, log_path, env=None, **kw):
        seen["env"] = env
        return subprocess.CompletedProcess(cmd, 0, "{}", None), 1.0, 0

    monkeypatch.setattr(tools, "timed", fake_timed)
    runner = tools.Watchreel("watchreel", {"language"}, version="0.7.0 (abc123)")
    assert runner.run(tmp_path / "clip.mp4", tmp_path, "language") == {"seconds": 1.0, "vram_mb": 0}
    assert seen["env"] is not None and "WATCHREEL_MODEL" not in seen["env"] and "PATH" in seen["env"]

    report = {
        "transcript": {"segments": [], "language": "ru", "languages": [], "mixed_language": False, "model": "large-v3", "device": "cuda"},
        "has_speech": True, "frames": {"items": []}, "ocr": {"items": []}, "reel": None,
    }
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    parsed = tools.Watchreel.parse(tmp_path)
    assert (parsed["model"], parsed["device"]) == ("large-v3", "cuda")

    outputs = {"a": {"watchreel": parsed}, "b": {"watchreel": {"model": None}, "faster-whisper": {"model": "x"}}, "c": {}}
    tools.record_models([runner], outputs)
    assert runner.version == "0.7.0 (abc123), large-v3 on cuda"
