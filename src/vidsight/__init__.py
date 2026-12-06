"""Turn a video link or file into structured JSON for LLMs and agents."""

from .errors import (
    DownloadFailed,
    MissingDependency,
    NeedsCookies,
    ProcessingFailed,
    SourceNotFound,
    VidsightError,
)
from .pipeline import analyze
from .report import SCHEMA_VERSION, Report

__all__ = [
    "SCHEMA_VERSION",
    "DownloadFailed",
    "MissingDependency",
    "NeedsCookies",
    "ProcessingFailed",
    "Report",
    "SourceNotFound",
    "VidsightError",
    "analyze",
]
