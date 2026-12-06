"""On-screen text: OCR on key frames, merged into time spans.

Engine: RapidOCR (ONNX Runtime) with the PP-OCRv5 detector and the PP-OCRv5
"eslav" recognizer, which reads Latin and Cyrillic in one pass. It installs
from PyPI with no system packages and no API keys; models (~20 MB) are
downloaded once into the user cache.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .report import Frame, OcrSpan
from .segments import normalize

ENGINE_NAME = "rapidocr/PP-OCRv5 eslav (Latin+Cyrillic)"
MIN_SCORE = 0.6
SIMILARITY = 0.8
MAX_GAP_FRAMES = 1  # a line may be missed by OCR on one frame and still continue


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / __name__.split(".")[0] / "rapidocr"


class Engine:
    def __init__(self) -> None:
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import LangDet, LangRec, ModelType, OCRVersion

        cache = _cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        v5 = OCRVersion.PPOCRV5
        self._ocr = RapidOCR(
            params={
                "Global.log_level": "error",
                "Global.model_root_dir": str(cache),
                "Det.ocr_version": v5,
                "Det.lang_type": LangDet.CH,
                "Det.model_type": ModelType.MOBILE,
                "Rec.ocr_version": v5,
                "Rec.lang_type": LangRec.ESLAV,
                "Rec.model_type": ModelType.MOBILE,
            }
        )

    def read(self, image: str) -> list[tuple[str, float]]:
        """Text lines in reading order (top to bottom, left to right)."""
        result = self._ocr(image)
        if result.txts is None or result.boxes is None:
            return []
        lines = []
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            top = min(p[1] for p in box)
            left = min(p[0] for p in box)
            height = max(p[1] for p in box) - top
            lines.append((top, left, height, str(text).strip(), float(score)))
        # Same row if tops differ by less than half a line height.
        lines.sort(key=lambda r: (r[0], r[1]))
        rows: list[list] = []
        for line in lines:
            if rows and abs(line[0] - rows[-1][0][0]) < max(4.0, line[2] / 2):
                rows[-1].append(line)
            else:
                rows.append([line])
        return [(text, score) for row in rows for (_, _, _, text, score) in sorted(row, key=lambda r: r[1])]


@dataclass
class _Open:
    norm: str
    start: float
    end: float
    last_index: int
    variants: Counter = field(default_factory=Counter)
    scores: list[float] = field(default_factory=list)
    frames: int = 0


def merge(observations: list[tuple[float, list[tuple[str, float]]]], similarity: float = SIMILARITY, max_gap_frames: int = MAX_GAP_FRAMES, min_score: float = MIN_SCORE) -> list[OcrSpan]:
    """Merge per-frame OCR lines into spans of time a text stays on screen.

    `observations` is one (time, [(line, score), ...]) entry per frame, in
    time order, including frames where nothing was read. A line continues a
    span if its normalized text is similar enough and the span was seen on
    one of the last `max_gap_frames + 1` frames.
    """
    open_spans: list[_Open] = []
    closed: list[_Open] = []
    for index, (t, lines) in enumerate(observations):
        still_open = []
        for span in open_spans:
            (still_open if index - span.last_index <= max_gap_frames + 1 else closed).append(span)
        open_spans = still_open
        for text, score in lines:
            norm = normalize(text)
            if score < min_score or len(norm.replace(" ", "")) < 2:
                continue
            match = None
            for span in open_spans:
                if span.last_index != index and _similar(span.norm, norm, similarity):
                    match = span
                    break
            if match is None:
                match = _Open(norm=norm, start=t, end=t, last_index=index)
                open_spans.append(match)
            match.end, match.last_index = t, index
            match.variants[text] += 1
            match.scores.append(score)
            match.frames += 1
    closed.extend(open_spans)
    spans = []
    for s in closed:
        text = max(s.variants.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        spans.append(OcrSpan(start=round(s.start, 2), end=round(s.end, 2), text=text, confidence=round(sum(s.scores) / len(s.scores), 3), frames=s.frames))
    return sorted(spans, key=lambda s: (s.start, s.end))


def _similar(a: str, b: str, threshold: float) -> bool:
    return a == b or SequenceMatcher(None, a, b).ratio() >= threshold


def read_frames(frames: list[Frame]) -> list[OcrSpan]:
    engine = Engine()
    observations = [(f.t, engine.read(f.path)) for f in sorted(frames, key=lambda f: f.t)]
    return merge(observations)
