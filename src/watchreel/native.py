"""Loading native libraries without their noise on stderr.

On macOS, PyAV (used by faster-whisper) and OpenCV (used by RapidOCR) each ship
their own copy of FFmpeg's libavdevice. When the second one loads, the
Objective-C runtime prints "Class AVFFrameReceiver is implemented in both ...
One of the duplicates must be removed or renamed" straight to the process's
stderr. watchreel never uses those classes (they are for capture devices), so
the warning only makes a normal run look broken. Python cannot catch it: it is
written by the runtime, so the stderr file descriptor itself is redirected
while the library loads, and everything else written there is passed on.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager

_OBJC_DUPLICATE = re.compile(r"^objc\[\d+\]: Class \S+ is implemented in both ")


def drop_objc_duplicates(text: str) -> str:
    """`text` without the Objective-C runtime's duplicate-class warnings."""
    return "".join(line for line in text.splitlines(keepends=True) if not _OBJC_DUPLICATE.match(line))


@contextmanager
def quiet_objc_duplicates() -> Iterator[None]:
    """Hide the duplicate-class warnings printed while native libraries load (macOS only)."""
    if sys.platform != "darwin":
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            rest = drop_objc_duplicates(tmp.read().decode("utf-8", "replace"))
            if rest:
                os.write(2, rest.encode("utf-8"))
