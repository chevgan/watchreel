"""Real-world runs, skipped unless WATCHREEL_IT_SOURCES is set.

    WATCHREEL_IT_SOURCES="https://youtu.be/...,/path/to/clip.mp4" \
    WATCHREEL_IT_COOKIES=/path/to/cookies.txt pytest tests/test_integration.py
"""

import json
import os
from importlib.resources import files

import pytest

from watchreel import analyze

SOURCES = [s.strip() for s in os.environ.get("WATCHREEL_IT_SOURCES", "").split(",") if s.strip()]
SCHEMA = json.loads(files("watchreel").joinpath("schema/report.schema.json").read_text(encoding="utf-8"))

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not SOURCES, reason="set WATCHREEL_IT_SOURCES to run integration tests"),
]


@pytest.mark.parametrize("source", SOURCES or ["unset"])
def test_real_source(source, tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    report = analyze(source, out_dir=tmp_path, cookies_file=os.environ.get("WATCHREEL_IT_COOKIES"))
    data = json.loads(report.to_json())
    jsonschema.validate(data, SCHEMA)
    assert data["metadata"]["duration"]
    assert data["frames"]["items"]
    assert report.to_markdown().startswith("# ")
