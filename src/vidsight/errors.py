"""Error types. Each carries the process exit code the CLI uses for it."""


class VidsightError(Exception):
    """Base class for every error the package raises on purpose."""

    exit_code = 1


class SourceNotFound(VidsightError):
    """The input is neither an existing file nor a URL yt-dlp can handle."""

    exit_code = 3


class NeedsCookies(VidsightError):
    """The platform wants a logged-in session for this post."""

    exit_code = 4


class DownloadFailed(VidsightError):
    """yt-dlp could not fetch the media (network, geo block, removed post...)."""

    exit_code = 5


class MissingDependency(VidsightError):
    """A required external tool (ffmpeg/ffprobe) is not installed."""

    exit_code = 6


class ProcessingFailed(VidsightError):
    """The media was fetched but could not be decoded or analyzed."""

    exit_code = 7
