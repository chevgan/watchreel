"""Turn a video link or file into structured JSON for LLMs and agents."""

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
]
