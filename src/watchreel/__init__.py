"""Turn a video link or file into structured JSON for LLMs and agents."""

import os

# ONNX Runtime, which the voice detector and the OCR models run on, sends usage telemetry to
# Microsoft unless this is set before the library starts (its Privacy.md). It is set
# here, before anything imports the library, and the analysis child process of the
# MCP server inherits it. A value that is already set is left alone.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from .batch import analyze_batch
from .errors import (
    AnalysisError,
    DownloadFailed,
    MissingDependency,
    NeedsCookies,
    ProcessingFailed,
    SourceNotFound,
)
from .pipeline import analyze
from .report import SCHEMA_VERSION, Report

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisError",
    "DownloadFailed",
    "MissingDependency",
    "NeedsCookies",
    "ProcessingFailed",
    "Report",
    "SourceNotFound",
    "analyze",
    "analyze_batch",
]
