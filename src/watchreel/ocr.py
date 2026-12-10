"""On-screen text: OCR on key frames, cleaned and merged into time spans.

Engine: RapidOCR (ONNX Runtime) with the PP-OCRv5 detector and the PP-OCRv5
"eslav" recognizer, which reads Latin and Cyrillic in one pass. It installs
from PyPI with no system packages and no API keys; models (about 13 MB) are
downloaded once into the user cache. It runs on CUDA when the installed
ONNX Runtime has the CUDA provider (``onnxruntime-gpu``), otherwise on CPU.

Cleaning, in order:

* word boxes on one row that sit next to each other become one line;
* lines that carry no information (hex dumps, bare numbers in small type,
  timers, calendar grids) and lines below the score threshold are dropped;
* common recognizer confusions are fixed (Latin/Cyrillic look-alikes mixed
  in one word, "OpenAl");
* the same text on neighbouring frames becomes one span; two command lines
  that differ in an option (``git apply --stat``, ``git apply --check``) stay
  two spans;
* short-lived word groups at one height that match what is being said at
  that moment (animated word-by-word subtitles) are joined into lines.
"""

from __future__ import annotations

import gc
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import NamedTuple

from .report import Frame, OcrSpan
from .segments import normalize

log = logging.getLogger(__name__)

ENGINE_NAME = "rapidocr/PP-OCRv5 eslav (Latin+Cyrillic)"
ENGINE_NAME_CJK = "rapidocr/PP-OCRv5 eslav (Latin+Cyrillic) + ch (Chinese, Japanese)"
MIN_SCORE = 0.6
SHORT_MIN_SCORE = 0.8  # fragments of 3 characters or less ("нЦ", "OS") are mostly misreads below this
SHORT_CHARS = 3
# A text read below OUTLIER_SCORE and OUTLIER_GAP below the video's median line
# score is a misread: a logo half off screen ("NGLISH V") among captions read at
# 0.97+. Needs OUTLIER_MIN_LINES lines read, so a video of hard-to-read text keeps it.
OUTLIER_SCORE = 0.8
OUTLIER_GAP = 0.15
OUTLIER_MIN_LINES = 10
SIMILARITY = 0.8
MAX_GAP_FRAMES = 1  # a line may be missed by OCR on one frame and still continue
ROW_JOIN_GAP = 1.0  # boxes on one row closer than this many line heights are one line

CAPTION_MAX_FRAMES = 2  # a caption fragment is on screen for at most this many frames...
CAPTION_MAX_ON_S = 1.5  # ...or this long (frames 0.4 s apart catch a 1 s fragment three times)
CAPTION_MAX_WORDS = 6
CAPTION_SPEECH_SHARE = 0.6  # this share of its words must be said around that time
CAPTION_SPEECH_SLACK_S = 1.5
CAPTION_GAP_S = 2.0
CAPTION_MAX_S = 10.0
CAPTION_MAX_DY = 0.15  # in frame heights

# Screen recordings show one command after another with different options
# ("git apply --stat", "git apply --check"): close enough to pass for one text,
# so the options are compared apart. The recognizer reads "--" as "-", "—",
# "—-" or "−-" from frame to frame, so any run of dashes starts an option and
# the dashes are not part of what is compared.
_DASHES = "-‐‑‒–—―−"
_OPTION = re.compile(rf"(?<!\S)[{_DASHES}]{{1,3}}([A-Za-z][A-Za-z0-9_-]*(?:=\S+)?)")
_UNITS = set("%$€£₽¥")
_HEXISH = re.compile(r"[0-9A-Fa-f\-.:,]+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
BIG_NUMBER_H = 0.05  # a bare number this tall (in frame heights) or taller is kept

# Latin and Cyrillic letters that look alike. The recognizer reads both
# scripts and sometimes mixes them inside one word ("mлн", "ilуаsut").
_LAT_TO_CYR = dict(zip("aceopxykmnABCEHKMOPTXY", "асеорхукмпАВСЕНКМОРТХУ"))
_CYR_TO_LAT = {c: lat for lat, c in _LAT_TO_CYR.items()}


class Line(NamedTuple):
    """One line read on a frame. `y` is its vertical center and `h` its height, in frame heights; `x0` and `x1` its left and right edges, in frame widths."""

    text: str
    score: float
    y: float | None = None
    h: float | None = None
    x0: float | None = None
    x1: float | None = None

    def box(self) -> tuple[float, float, float, float] | None:
        """[x0, y0, x1, y1] in fractions of the frame, or None when the frame size was not known."""
        if None in (self.y, self.h, self.x0, self.x1):
            return None
        return (float(self.x0), float(self.y - self.h / 2), float(self.x1), float(self.y + self.h / 2))


def is_low_information(text: str, height: float | None = None) -> bool:
    """True for lines that tell a reader nothing: hex dumps, bare numbers, grids of short tokens.

    A number standing alone in large type (`height` of the line at least
    `BIG_NUMBER_H` of the frame) is kept: a price, a score, a code flashed
    on screen. Timers ("00:42") and rows of numbers are still dropped.
    """
    if not any(not c.isspace() for c in text):
        return True
    tokens = text.split()
    if not any(c.isalpha() for c in text):
        if height is not None and height >= BIG_NUMBER_H and _NUMBER.fullmatch(text.strip()):
            return False
        return not any(c in _UNITS for c in text)  # "26,2 %" and "11.27%" say something
    if len(tokens) >= 4:
        hexish = [t for t in tokens if _HEXISH.fullmatch(t)]
        with_digits = [t for t in tokens if any(c.isdigit() for c in t)]
        if len(hexish) >= 0.6 * len(tokens) and len(with_digits) >= len(tokens) / 3:
            return True
    return len(tokens) >= 3 and all(len(t) <= 2 for t in tokens)


def _script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    if "a" <= ch.lower() <= "z":
        return "lat"
    if "а" <= ch.lower() <= "я" or ch in "ёЁ":
        return "cyr"
    return None


# Letters the recognizer reads as Latin inside a Cyrillic word although they do
# not look alike in most fonts ("пrивеt", "переvодчик"). Used only for a word
# that is already mostly Cyrillic, in a line that is Cyrillic.
_LAT_TO_CYR_OCR = {**_LAT_TO_CYR, "t": "т", "r": "р", "v": "в"}


def _unique(word: str, script: str) -> int:
    """Letters of `script` in `word` that have no look-alike in the other script."""
    table = _LAT_TO_CYR if script == "lat" else _CYR_TO_LAT
    return sum(1 for c in word if _script(c) == script and c not in table)


def _line_scripts(words: list[str]) -> tuple[str | None, str | None]:
    """The script of a line: a strict reading and a loose one.

    Strict: the line has words written in one script with a letter that has
    no look-alike ("Это", "носитель", "Daniel"), and all such words are in the
    same script. Loose: the line has two words or more and at least three
    quarters of its letters are in one script, which also counts the words
    being fixed ("Всеm пrивет!").
    """
    seen = set()
    counts = {"lat": 0, "cyr": 0}
    for word in words:
        scripts = {_script(c) for c in word} - {None}
        for sc in counts:
            counts[sc] += sum(1 for c in word if _script(c) == sc)
        if len(scripts) == 1:
            (script,) = scripts
            if _unique(word, script):
                seen.add(script)
    strict = next(iter(seen)) if len(seen) == 1 else None
    total = counts["lat"] + counts["cyr"]
    # One word alone ("МoHpo") is no context for itself.
    several = sum(1 for word in words if any(_script(c) for c in word)) >= 2
    loose = next((sc for sc in counts if several and total and counts[sc] >= 0.75 * total), None)
    return strict, strict or loose


def _convert(word: str, table: dict[str, str]) -> str:
    return "".join(table.get(c, c) for c in word)


def _fix_word(word: str, strict: str | None = None, line: str | None = None) -> str:
    scripts = {_script(c) for c in word} - {None}
    if not scripts:
        return word
    if len(scripts) == 1:
        # A Latin word made only of look-alikes ("OH", "camOM") in a line that
        # is plainly Cyrillic is Cyrillic. Not the other way round: a Russian
        # word of look-alikes ("сам", "кому") in English text is common in
        # language lessons and stays as it is.
        if strict == "cyr" and scripts == {"lat"} and not _unique(word, "lat"):
            return _convert(word, _LAT_TO_CYR)
        return word
    lat_only, cyr_only = _unique(word, "lat"), _unique(word, "cyr")
    if bool(lat_only) != bool(cyr_only):
        # Letters with no look-alike in the other script decide which one is real.
        return _convert(word, _CYR_TO_LAT if lat_only else _LAT_TO_CYR)
    # No such letter, or some of both ("Всеm", "пrивеt"): the line decides,
    # if most letters of the word agree with it.
    counts = {sc: sum(1 for c in word if _script(c) == sc) for sc in ("lat", "cyr")}
    if line is None or counts[line] <= counts["lat" if line == "cyr" else "cyr"]:
        return word
    return _convert(word, _LAT_TO_CYR_OCR if line == "cyr" else _CYR_TO_LAT)


def fix_glyphs(text: str) -> str:
    """Fix recognizer confusions that are safe to fix without a dictionary."""
    text = re.sub(r"(?<=[a-z])Al\b", "AI", text)  # OpenAl -> OpenAI: "l" for "I" after a lowercase run
    strict, line = _line_scripts(re.findall(r"\w+", text))
    return re.sub(r"\w+", lambda m: _fix_word(m.group(0), strict, line), text)


def choose_device(requested: str, providers: list[str]) -> str:
    """OCR runs on CUDA when ONNX Runtime has the provider and the caller did not ask for CPU.

    Unlike speech recognition, OCR never fails for lack of a GPU: the stock
    ``onnxruntime`` package is CPU-only, and that is a normal setup.
    """
    return "cuda" if requested != "cpu" and "CUDAExecutionProvider" in providers else "cpu"


def group_boxes(boxes: list[tuple[list, str, float]], width: int, height: int) -> list[Line]:
    """Turn detector boxes into lines in reading order.

    Boxes whose tops differ by less than half a line height are one row;
    neighbours on a row closer than `ROW_JOIN_GAP` line heights are one line
    (animated captions put every word in its own box).
    """
    items = []
    for box, text, score in boxes:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        items.append((min(ys), min(xs), max(xs), max(ys) - min(ys), str(text).strip(), float(score)))
    items.sort(key=lambda r: (r[0], r[1]))
    rows: list[list] = []
    for item in items:
        if rows and abs(item[0] - rows[-1][0][0]) < max(4.0, item[3] / 2):
            rows[-1].append(item)
        else:
            rows.append([item])
    lines = []
    for row in rows:
        row.sort(key=lambda r: r[1])
        group = [row[0]]
        for item in row[1:]:
            prev = group[-1]
            if item[1] - prev[2] <= ROW_JOIN_GAP * max(item[3], prev[3]):
                group.append(item)
                continue
            lines.append(_line(group, width, height))
            group = [item]
        lines.append(_line(group, width, height))
    return lines


def _line(group: list, width: int, height: int) -> Line:
    top = min(g[0] for g in group)
    bottom = max(g[0] + g[3] for g in group)
    return Line(
        text=" ".join(g[4] for g in group),
        score=sum(g[5] for g in group) / len(group),
        y=((top + bottom) / 2) / height if height else None,
        h=(bottom - top) / height if height else None,
        x0=min(g[1] for g in group) / width if width else None,
        x1=max(g[2] for g in group) / width if width else None,
    )


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / __name__.split(".")[0] / "rapidocr"


class Engine:
    def __init__(self, device: str = "auto", cjk: bool = False) -> None:
        from .native import quiet_objc_duplicates

        with quiet_objc_duplicates():
            import cv2  # noqa: F401 - load OpenCV's libavdevice here, see native.py

        import onnxruntime as ort
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import LangDet, LangRec, ModelType, OCRVersion

        cache = _cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        v5 = OCRVersion.PPOCRV5
        self.device = choose_device(device, ort.get_available_providers())
        if self.device == "cuda" and hasattr(ort, "preload_dlls"):
            try:  # CUDA/cuDNN from the nvidia-* pip packages, if that is how they were installed
                ort.preload_dlls()
            except Exception as exc:  # noqa: BLE001 - system libraries may still work
                log.debug("onnxruntime.preload_dlls failed: %s", exc)

        def engine(rec_lang):
            return RapidOCR(
                params={
                    "Global.log_level": "error",
                    "Global.model_root_dir": str(cache),
                    "Det.ocr_version": v5,
                    "Det.lang_type": LangDet.CH,
                    "Det.model_type": ModelType.MOBILE,
                    "Rec.ocr_version": v5,
                    "Rec.lang_type": rec_lang,
                    "Rec.model_type": ModelType.MOBILE,
                    "EngineConfig.onnxruntime.use_cuda": self.device == "cuda",
                }
            )

        self._ocr = engine(LangRec.ESLAV)
        # The eslav recognizer reads Chinese and Japanese as nothing at all, and
        # RapidOCR drops boxes read as nothing, so there is no cheap sign that
        # CJK text was missed: the second recognizer is a whole second pass.
        self._cjk = engine(LangRec.CH) if cjk else None

    def check_device(self) -> str:
        """The provider the detector session really got (ONNX Runtime may fall back to CPU)."""
        try:
            providers = self._ocr._load_det_model().session.session.get_providers()
        except AttributeError:  # RapidOCR internals moved: trust the request
            return self.device
        self.device = "cuda" if providers and providers[0] == "CUDAExecutionProvider" else "cpu"
        return self.device

    def read(self, image: str) -> list[Line]:
        """Text lines in reading order (top to bottom, left to right)."""
        import cv2

        img = cv2.imread(image)
        if img is None:
            return []
        result = self._ocr(img)
        boxes = [] if result.txts is None or result.boxes is None else list(zip(result.boxes, result.txts, result.scores))
        if self._cjk is not None:
            more = self._cjk(img)
            if more.txts is not None and more.boxes is not None:
                boxes = merge_cjk(boxes, list(zip(more.boxes, more.txts, more.scores)))
        return group_boxes(boxes, width=img.shape[1], height=img.shape[0])


def has_cjk(text: str) -> bool:
    """Chinese characters, Japanese kana or Korean hangul in `text`."""
    return any("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff" or "\uac00" <= c <= "\ud7af" for c in text)


def merge_cjk(boxes: list[tuple[list, str, float]], cjk_boxes: list[tuple[list, str, float]]) -> list[tuple[list, str, float]]:
    """Add the CJK pass's boxes that hold CJK text; drop the eslav boxes they cover (misreads of the same text)."""
    keep = [(box, text, score) for box, text, score in cjk_boxes if has_cjk(str(text)) and float(score) >= MIN_SCORE]

    def inside(box, outer) -> bool:
        cx, cy = sum(p[0] for p in box) / len(box), sum(p[1] for p in box) / len(box)
        xs, ys = [p[0] for p in outer], [p[1] for p in outer]
        return min(xs) <= cx <= max(xs) and min(ys) <= cy <= max(ys)

    return [b for b in boxes if not any(inside(b[0], k[0]) for k in keep)] + keep


@dataclass
class _Open:
    norm: str
    start: float
    end: float
    last_index: int
    options: tuple[str, ...]
    variants: Counter = field(default_factory=Counter)
    scores: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    frames: int = 0


def merge(
    observations: list[tuple[float, list]],
    similarity: float = SIMILARITY,
    max_gap_frames: int = MAX_GAP_FRAMES,
    min_score: float = MIN_SCORE,
    speech: list[tuple[float, float, str]] | None = None,
) -> list[OcrSpan]:
    """Merge per-frame OCR lines into spans of time a text stays on screen.

    `observations` is one (time, [Line or (text, score), ...]) entry per
    frame, in time order, including frames where nothing was read. A line
    continues a span if its normalized text is similar enough and the span
    was seen on one of the last `max_gap_frames + 1` frames. `speech` is
    (start, end, text) of trusted speech; with it, animated word-by-word
    captions are joined into lines.
    """
    open_spans: list[_Open] = []
    closed: list[_Open] = []
    scores: list[float] = []
    for index, (t, lines) in enumerate(observations):
        still_open = []
        for span in open_spans:
            (still_open if index - span.last_index <= max_gap_frames + 1 else closed).append(span)
        open_spans = still_open
        for line in lines:
            line = Line(*line)
            text = fix_glyphs(line.text)
            norm = normalize(text)
            chars = len(norm.replace(" ", ""))
            if chars < 2 or line.score < (SHORT_MIN_SCORE if chars <= SHORT_CHARS else min_score) or is_low_information(text, line.h):
                continue
            options = tuple(_OPTION.findall(text))
            match = None
            for span in open_spans:
                if span.last_index != index and (span.options == options or _one_misread(span.norm, norm)) and _similar(span.norm, norm, similarity):
                    match = span
                    break
            if match is None:
                match = _Open(norm=norm, start=t, end=t, last_index=index, options=options)
                open_spans.append(match)
            match.end, match.last_index = t, index
            match.variants[text] += 1
            match.scores.append(line.score)
            scores.append(line.score)
            if line.y is not None:
                match.ys.append(line.y)
            if (box := line.box()) is not None:
                match.boxes.append(box)
            match.frames += 1
    closed.extend(open_spans)
    floor = min(OUTLIER_SCORE, median(scores) - OUTLIER_GAP) if len(scores) >= OUTLIER_MIN_LINES else 0.0
    spans = []
    for s in closed:
        confidence = sum(s.scores) / len(s.scores)
        if confidence < floor:
            continue
        text = max(s.variants.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        span = OcrSpan(start=round(s.start, 2), end=round(s.end, 2), text=text, confidence=round(confidence, 3), frames=s.frames, box=_mean_box(s.boxes))
        spans.append((span, sum(s.ys) / len(s.ys) if s.ys else None))
    spans.sort(key=lambda p: (p[0].start, p[0].end))
    if speech:
        return _join_captions(spans, speech)
    return [span for span, _ in spans]


def _mean_box(boxes: list[tuple[float, float, float, float]]) -> list[float] | None:
    """The mean of each edge over the frames a text was read on, to 0.01 of the frame."""
    if not boxes:
        return None
    return [_frac(sum(b[i] for b in boxes) / len(boxes)) for i in range(4)]


def _union_box(boxes: list[list[float] | None]) -> list[float] | None:
    known = [b for b in boxes if b is not None]
    if not known:
        return None
    return [min(b[0] for b in known), min(b[1] for b in known), max(b[2] for b in known), max(b[3] for b in known)]


def _frac(value: float) -> float:
    return round(min(1.0, max(0.0, value)), 2)


def _similar(a: str, b: str, threshold: float) -> bool:
    return a == b or SequenceMatcher(None, a, b).ratio() >= threshold


def _one_misread(a: str, b: str) -> bool:
    """The same normalized text, or one character replaced, added or dropped.

    A dash read wrong changes the options of a line and not its normalized
    text ("-check" for "--check"), and one wrong letter in an option
    ("--cheok") is a misread too: neither starts a new span.
    """
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1 :] == b[i + 1 :] or a[i:] == b[i + 1 :] or a[i + 1 :] == b[i:]


def _words_match(word: str, said: set[str]) -> bool:
    if word in said:
        return True
    return len(word) >= 4 and any(len(s) >= 4 and s[:4] == word[:4] for s in said)


def _is_caption(span: OcrSpan, speech: list[tuple[float, float, str]]) -> bool:
    words = normalize(span.text).split()
    too_long = span.frames > CAPTION_MAX_FRAMES and span.end - span.start > CAPTION_MAX_ON_S
    if too_long or not words or len(words) > CAPTION_MAX_WORDS:
        return False
    said = {w for s, e, txt in speech if s <= span.end + CAPTION_SPEECH_SLACK_S and e >= span.start - CAPTION_SPEECH_SLACK_S for w in normalize(txt).split()}
    return sum(_words_match(w, said) for w in words) >= CAPTION_SPEECH_SHARE * len(words)


def _append_words(text: str, more: str) -> str:
    """Append `more`, dropping the words it repeats from the end of `text`."""
    have, add = normalize(text).split(), more.split()
    for k in range(min(len(have), len(add)), 0, -1):
        if have[-k:] == normalize(" ".join(add[:k])).split():
            return " ".join([text, *add[k:]])
    return f"{text} {more}"


def _join_captions(spans: list[tuple[OcrSpan, float | None]], speech: list[tuple[float, float, str]]) -> list[OcrSpan]:
    out: list[OcrSpan] = []
    group: list[tuple[OcrSpan, float]] = []

    def flush() -> None:
        starts = Counter(s.start for s, _ in group)
        if len(starts) < 2 or max(starts.values()) > 2:
            # Lines that all appear on one frame, or many lines per frame, are a
            # slide or a list read aloud, not a caption revealed word by word.
            out.extend(s for s, _ in group)
        else:
            members = sorted(group, key=lambda p: (p[0].start, p[1]))
            text = members[0][0].text
            for prev, (span, _) in pairwise(members):
                # Animated captions often repeat the last words on the next frame.
                text = _append_words(text, span.text) if span.start != prev[0].start else f"{text} {span.text}"
            n = sum(s.frames for s, _ in members)
            out.append(
                OcrSpan(
                    start=min(s.start for s, _ in members),
                    end=max(s.end for s, _ in members),
                    text=text,
                    confidence=round(sum(s.confidence * s.frames for s, _ in members) / n, 3),
                    frames=len({t for s, _ in members for t in (s.start, s.end)}),
                    parts=len(members),
                    box=_union_box([s.box for s, _ in members]),
                )
            )
        group.clear()

    for span, y in spans:
        if y is None or not _is_caption(span, speech):
            out.append(span)
            continue
        if group:
            first, last = group[0][0], max(s.end for s, _ in group)
            if span.start - last > CAPTION_GAP_S or span.end - first.start > CAPTION_MAX_S or abs(y - group[-1][1]) > CAPTION_MAX_DY:
                flush()
        group.append((span, y))
    flush()
    return sorted(out, key=lambda s: (s.start, s.end))


def read_frames(frames: list[Frame], speech: list[tuple[float, float, str]] | None = None, device: str = "auto", cjk: bool = False) -> tuple[list[OcrSpan], str]:
    """OCR every frame; returns the spans and the device OCR really ran on.

    `cjk` adds a second pass with the PP-OCRv5 Chinese recognizer (Chinese,
    Japanese), which makes OCR two to three times slower.
    If OCR fails on the GPU (driver too old, out of memory), it is run again on CPU.
    """
    observations, used = observe(frames, device, cjk)
    return merge(observations, speech=speech), used


def observe(frames: list[Frame], device: str = "auto", cjk: bool = False) -> tuple[list[tuple[float, list[Line]]], str]:
    """The lines read on each frame, in time order, for `merge`; and the device OCR really ran on.

    If OCR fails on the GPU (driver too old, out of memory), it is run again on CPU.
    """
    try:
        return _observe(frames, device, cjk)
    except Exception as exc:  # a broken CUDA setup must not cost the on-screen text
        if device == "cpu" or not _is_gpu_failure(exc):
            raise
        log.warning("OCR on GPU failed, running it on CPU: %s", exc)
        return _observe(frames, "cpu", cjk)


def _is_gpu_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in ("cuda", "cublas", "cudnn", "out of memory")) or type(exc).__module__.startswith("onnxruntime")


def _observe(frames: list[Frame], device: str, cjk: bool = False) -> tuple[list[tuple[float, list[Line]]], str]:
    engine = Engine(device, cjk=cjk)
    try:
        used = engine.check_device()
        observations = [(f.t, engine.read(f.path)) for f in sorted(frames, key=lambda f: f.t)]
    finally:
        # The GPU is shared: give the memory back as soon as we are done.
        del engine
        gc.collect()
    return observations, used
