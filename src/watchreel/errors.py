"""Error types. Each carries the process exit code the CLI uses for it."""


class AnalysisError(Exception):
    """Base class for every error the package raises on purpose."""

    exit_code = 1


class BadArguments(AnalysisError):
    """An option has a value watchreel cannot use (a speech model that does not exist)."""

    exit_code = 2


class SourceNotFound(AnalysisError):
    """The input is neither an existing file nor a URL yt-dlp can handle."""

    exit_code = 3


class NeedsCookies(AnalysisError):
    """The platform wants a logged-in session for this post."""

    exit_code = 4


class DownloadFailed(AnalysisError):
    """yt-dlp could not fetch the media (network, geo block, removed post...)."""

    exit_code = 5


class MissingDependency(AnalysisError):
    """A required external tool (ffmpeg/ffprobe) is not installed."""

    exit_code = 6


class ProcessingFailed(AnalysisError):
    """The media was fetched but could not be decoded or analyzed."""

    exit_code = 7
