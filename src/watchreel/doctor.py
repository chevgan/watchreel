"""``watchreel doctor``: does this machine have what watchreel needs?

It looks only at what is installed here: FFmpeg, the Python libraries, the
device speech recognition will use, the models already downloaded and the
free disk space. It does not use the network and downloads nothing.

Each line is ``ok``, ``note`` (nothing to fix, worth knowing), ``warn`` (works,
may fail later) or ``fail`` (something watchreel needs is missing or broken).
Exit code 0 without a ``fail``, otherwise 6, the code of a missing dependency.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .errors import BadArguments, MissingDependency

OK, NOTE, WARN, FAIL = "ok", "note", "warn", "fail"
REINSTALL = "install it again: uv tool install --force --python 3.12 watchreel"
# Distribution name, module to load, what stops working without it.
LIBRARIES = (
    ("faster-whisper", "faster_whisper", "speech recognition"),
    ("ctranslate2", "ctranslate2", "speech recognition"),
    ("av", "av", "speech recognition"),
    ("onnxruntime", "onnxruntime", "voice detection and on-screen text"),
    ("rapidocr", "rapidocr", "on-screen text"),
    ("sherpa-onnx", "sherpa_onnx", "speakers"),
    ("yt-dlp", "yt_dlp", "downloads"),
    ("mcp", "mcp", "the MCP server"),
)
MODEL_SIZES = {"small": "0.5 GB", "large-v3-turbo": "1.6 GB", "large-v3": "3 GB"}
YT_DLP_OLD_DAYS = 120  # sites change their pages: an old yt-dlp stops downloading from them
LOW_DISK_GB = 4.0  # the largest speech model is about 3 GB
OCR_MODELS = 3  # text detection, text direction and one recognition model


@dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str | None = None


def unlock(folder: Path) -> str:
    return f'make the folder yours again, for example: sudo chown -R "$USER" {folder}'


def _home_as_tilde(text: str) -> str:
    """Paths without the user name, so the output can be pasted into an issue."""
    try:
        home = str(Path.home())
    except RuntimeError:  # no HOME and no entry in the password database
        return text
    return text.replace(home, "~") if len(home) > 1 else text


def ffmpeg_fix(system: str | None = None) -> str:
    system = system or sys.platform
    if system == "darwin":
        return "brew install ffmpeg"
    if system.startswith("linux"):
        return "sudo apt-get install ffmpeg (or the FFmpeg package of your distribution)"
    return "install FFmpeg and put it on PATH: https://ffmpeg.org/download.html"


def check_tool(name: str, which: Callable = shutil.which, run: Callable = subprocess.run) -> Check:
    path = which(name)
    if path is None:
        return Check(name, FAIL, "not found on PATH", ffmpeg_fix())
    try:
        out = run([path, "-version"], capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return Check(name, FAIL, f"{path} does not start ({exc})", ffmpeg_fix())
    found = re.search(r"version (\S+)", out)
    return Check(name, OK, f"{found.group(1) if found else 'unknown version'} at {path}")


def yt_dlp_age_days(ver: str, today: date) -> int | None:
    """Days since the yt-dlp release, from its date-shaped version (2026.11.20)."""
    found = re.match(r"(\d{4})\.(\d{1,2})\.(\d{1,2})", ver)
    if not found:
        return None
    try:
        return (today - date(*map(int, found.groups()))).days
    except ValueError:
        return None


def check_library(dist: str, module: str, used_for: str, load: Callable = import_module, today: date | None = None) -> Check:
    from .native import quiet_objc_duplicates

    try:
        with quiet_objc_duplicates():
            load(module)
    except Exception as exc:  # noqa: BLE001 - a broken native library can raise anything
        return Check(dist, FAIL, f"does not load, {used_for} will not work ({type(exc).__name__}: {exc})", REINSTALL)
    try:
        ver = version(dist)
    except PackageNotFoundError:
        ver = "unknown version"
    if dist == "yt-dlp":
        age = yt_dlp_age_days(ver, today or date.today())
        if age is not None and age > YT_DLP_OLD_DAYS:
            return Check(dist, WARN, f"{ver} is {age} days old; sites change, and an old yt-dlp stops downloading from them", "uv tool upgrade watchreel")
    return Check(dist, OK, ver)


def check_speech_device() -> tuple[Check, str | None, str | None]:
    """The device and model a run with ``--device auto`` picks.

    Returns the model name too, and the model that tells the language when it is another one.
    """
    from .speech import (
        MODEL_ENV,
        check_model,
        default_model,
        detect_model,
        env_model,
        resolve_device,
    )

    device = resolve_device("auto")
    names = {"cuda": "a CUDA GPU", "mps": "the Apple GPU (mps)", "cpu": "the CPU"}
    try:
        check_model(None)
    except BadArguments as exc:
        return Check("speech device", FAIL, f"{names[device]}; {exc}", f"unset {MODEL_ENV}, or set it to one of those"), None, None
    model = default_model(device)
    detector = detect_model(model, device)
    source = f" (from {MODEL_ENV})" if env_model() else ""
    told = f"; {detector} tells the language" if detector else ""
    return Check("speech device", OK, f"{names[device]}, model {model}{source}{told}"), model, detector


def speech_model_cached(model: str) -> bool:
    from faster_whisper.utils import download_model

    try:
        download_model(model, local_files_only=True)
    except Exception:  # noqa: BLE001 - not in the cache, in any of the ways huggingface_hub says it
        return False
    return True


def check_models(model: str | None, cached: Callable = speech_model_cached, detector: str | None = None) -> list[Check]:
    from . import ocr, speakers

    checks = []
    for name, which in ((model, "speech model"), (detector, "language check")):
        if name is None:
            continue
        if cached(name):
            checks.append(Check(which, OK, f"{name} is downloaded"))
        else:
            size = f"about {MODEL_SIZES[name]}" if name in MODEL_SIZES else "it"
            checks.append(Check(which, NOTE, f"{name} is not downloaded yet: the first run with speech downloads {size}"))
    ocr_dir = ocr._cache_dir()
    checks.append(
        _cached_models(
            "text models",
            ocr_dir,
            lambda: len(list(ocr_dir.glob("*.onnx"))) >= OCR_MODELS,
            "the first run that reads on-screen text downloads 13 MB",
        )
    )
    speakers_dir = speakers._cache_dir()
    checks.append(
        _cached_models(
            "speaker models",
            speakers_dir,
            lambda: all((speakers_dir / m.file).is_file() for m in (speakers.SEGMENTATION, speakers.EMBEDDING)),
            "the first run with --speakers downloads 35 MB",
        )
    )
    return checks


def _closed_folder(folder: Path) -> Path | None:
    """The folder on the way to ``folder`` that this user cannot open, if there is one.

    Asked of the system directly: pathlib answers "no such file" for a folder it may
    not read on Python 3.13 and newer, and raises on older ones.
    """
    for part in [*reversed(folder.parents), folder]:
        try:
            os.stat(part)
        except FileNotFoundError:
            return None  # not made yet: the first run makes it
        except OSError:
            return part.parent
        if not os.access(part, os.R_OK | os.X_OK):
            return part
    return None


def _cached_models(name: str, folder: Path, downloaded: Callable[[], bool], first_run: str) -> Check:
    closed = _closed_folder(folder)  # it belongs to another user, for example after a run with sudo
    if closed is not None:
        return Check(name, WARN, f"could not read {closed}; a run needs to read and write there", unlock(closed))
    try:
        found = downloaded()
    except OSError as exc:
        return Check(name, WARN, f"could not read {folder} ({type(exc).__name__}); a run needs to read and write there", unlock(folder))
    if found:
        return Check(name, OK, f"downloaded, in {folder}")
    return Check(name, NOTE, f"not downloaded yet: {first_run}")


def check_disk(usage: Callable = shutil.disk_usage) -> Check:
    from . import ocr

    place = ocr._cache_dir()
    closed = _closed_folder(place)
    if closed is not None:
        return Check("disk", WARN, f"no permission to write to {closed}, where the models are downloaded", unlock(closed))
    try:
        while not place.exists() and place != place.parent:
            place = place.parent
        free = usage(place).free / 1e9
    except OSError as exc:
        return Check("disk", WARN, f"could not read the free space at {place} ({type(exc).__name__})", unlock(place))
    if not os.access(place, os.W_OK):
        return Check("disk", WARN, f"no permission to write to {place}, where the models are downloaded", unlock(place))
    if free < LOW_DISK_GB:
        return Check("disk", WARN, f"{free:.1f} GB free at {place}; the models take up to 3 GB", "free some disk space")
    return Check("disk", OK, f"{free:.0f} GB free at {place}")


def check_command(which: Callable = shutil.which, path: str | None = None, own_folder: Path | None = None) -> Check:
    """Is ``watchreel`` on the PATH of a new terminal or of an MCP client?

    uvx, ``uv run`` and an activated virtual environment put the folder of their own
    environment first on PATH for the run. Nothing else has it there, so that folder
    does not count.
    """
    path = os.environ.get("PATH", "") if path is None else path
    if own_folder is None and sys.prefix != sys.base_prefix:
        own_folder = Path(sys.executable).parent
    folders = [f for f in path.split(os.pathsep) if f]
    own = os.path.normcase(os.path.abspath(own_folder)) if own_folder is not None else None
    others = [f for f in folders if os.path.normcase(os.path.abspath(f)) != own]
    found = which("watchreel", path=os.pathsep.join(others))
    if found:
        return Check("watchreel command", OK, f"on PATH at {found}")
    needed = "an MCP client that starts the server as 'watchreel mcp' needs it there"
    if len(others) < len(folders) and which("watchreel", path=str(own_folder)):
        return Check(
            "watchreel command",
            NOTE,
            f"on PATH only inside this run (uvx, uv run or a virtual environment); {needed}: uv tool install --python 3.12 watchreel",
        )
    return Check("watchreel command", NOTE, f"not on PATH; {needed}: uv tool update-shell, then open a new terminal")


def run_checks() -> list[Check]:
    checks = [check_tool("ffmpeg"), check_tool("ffprobe")]
    libraries = [check_library(*lib) for lib in LIBRARIES]
    checks += libraries
    model = detector = None
    if all(c.status != FAIL for c in libraries[:3]):  # the device is asked of CTranslate2
        device, model, detector = check_speech_device()
        checks.append(device)
    if all(c.status != FAIL for c in libraries):
        checks += check_models(model, detector=detector)
    checks += [check_disk(), check_command()]
    for check in checks:
        check.detail = _home_as_tilde(check.detail)
        check.fix = _home_as_tilde(check.fix) if check.fix else check.fix
    return checks


def header() -> dict:
    try:
        ver = version("watchreel")
    except PackageNotFoundError:
        ver = "unknown"
    return {"watchreel": ver, "python": platform.python_version(), "platform": platform.platform()}


def to_text(head: dict, checks: list[Check]) -> str:
    lines = [f"watchreel {head['watchreel']}, Python {head['python']}, {head['platform']}"]
    width = max(len(c.name) for c in checks)
    for c in checks:
        lines.append(f"{c.status:<4}  {c.name:<{width}}  {c.detail}")
        if c.fix and c.status != OK:
            lines.append(f"{'':<4}  {'':<{width}}  fix: {c.fix}")
    fails = sum(c.status == FAIL for c in checks)
    warns = sum(c.status == WARN for c in checks)
    if fails:
        lines.append(f"{fails} thing{'s' if fails != 1 else ''} to fix before watchreel can run (marked fail).")
    elif warns:
        lines.append(f"watchreel can run here. {warns} warning{'s' if warns != 1 else ''} above.")
    else:
        lines.append("watchreel can run here.")
    return "\n".join(lines) + "\n"


def to_json(head: dict, checks: list[Check]) -> str:
    ready = all(c.status != FAIL for c in checks)
    return json.dumps(head | {"ready": ready, "checks": [asdict(c) for c in checks]}, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="watchreel doctor",
        description="Check that this machine has what watchreel needs: FFmpeg, the Python libraries, a device for speech recognition, "
        "the downloaded models and disk space. Does not use the network. Exit code 0 when watchreel can run, 6 when something is missing.",
    )
    parser.add_argument("--json", action="store_true", help="print the checks as JSON")
    args = parser.parse_args(argv)
    checks = run_checks()
    sys.stdout.write(to_json(header(), checks) if args.json else to_text(header(), checks))
    return MissingDependency.exit_code if any(c.status == FAIL for c in checks) else 0
