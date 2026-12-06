"""Local speech recognition with faster-whisper.

The language is never forced from outside. With up to two minutes of speech
(reels, shorts, clips) it is detected on every two seconds or so of speech, so
a clip that switches between Russian and English every sentence, with or
without a pause between them, is seen as mixed, and each run of speech in one
language is transcribed in that language. Longer
videos are checked on several 30-second windows of speech spread over the
video; if those disagree, transcription runs in faster-whisper's
multilingual mode, which picks the language per 30 seconds. Nothing is ever
translated.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from itertools import pairwise

import numpy as np

from .audio import SAMPLE_RATE
from .errors import MissingDependency
from .report import AudioRegion, Language
from .segments import RawSegment

log = logging.getLogger(__name__)

DEFAULT_MODELS = {"cuda": "large-v3", "cpu": "small"}
COMPUTE_TYPES = {"cuda": "float16", "cpu": "int8"}
DETECT_WINDOW_S = 30.0
DETECT_WINDOWS = 6
MIXED_SHARE = 0.2
# Up to this much speech, the language is detected on short pieces of speech rather
# than per 30 s window: a 30 s clip is one window, and one window has one language.
PHRASE_SPEECH_S = 120.0
PHRASE_PAUSE_MS = 150  # a pause this long ends a phrase
# Language is told on pieces of about this length. Fluent speech can go on for
# 15 s without a pause, and two languages can be joined with no pause at all;
# on a piece that holds both, Whisper names one of them, so a longer piece can
# hide a whole sentence in the other language.
PHRASE_PIECE_S = 2.0
PHRASE_MIN_S = 1.0  # shorter phrases are too short to tell the language reliably
PHRASE_MIN_PROB = 0.5  # a phrase counts for its language only above this probability


def cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 - a broken driver or runtime counts as "no GPU"
        return 0


def resolve_device(requested: str = "auto", cuda_count: int | None = None) -> str:
    if requested == "cpu":
        return "cpu"
    count = cuda_device_count() if cuda_count is None else cuda_count
    if requested == "cuda" and count == 0:
        raise MissingDependency("--device cuda was requested but CTranslate2 sees no CUDA device")
    return "cuda" if count > 0 else "cpu"


def default_model(device: str) -> str:
    return DEFAULT_MODELS[device]


def summarize_languages(detections: list[tuple[str, float]]) -> tuple[list[Language], bool]:
    """Turn per-window (language, probability) into shares and a mixed flag.

    For phrases the weight is probability times length, so a long phrase
    counts for more than a short one.
    """
    weights: dict[str, float] = {}
    for lang, prob in detections:
        weights[lang] = weights.get(lang, 0.0) + prob
    total = sum(weights.values())
    if not total:
        return [], False
    langs = sorted((Language(code=k, share=round(v / total, 3)) for k, v in weights.items()), key=lambda x: -x.share)
    mixed = len(detections) >= 2 and sum(1 for x in langs if x.share >= MIXED_SHARE) >= 2
    return langs, mixed


def speech_phrases(samples: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) sample offsets of spoken phrases: Silero VAD, split at pauses of 0.15 s."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    chunks = get_speech_timestamps(samples, VadOptions(min_silence_duration_ms=PHRASE_PAUSE_MS, speech_pad_ms=100, max_speech_duration_s=15))
    return [(c["start"], c["end"]) for c in chunks]


def phrase_pieces(phrases: list[tuple[int, int]], piece_s: float = PHRASE_PIECE_S) -> list[tuple[int, int]]:
    """Cut the phrases into pieces of about `piece_s` (from 2/3 to 3/2 of it) to tell the language on.

    Phrases shorter than 2/3 of a piece are joined with the next one (across a
    pause of under a second) instead of being too short to tell; longer ones
    are cut into equal pieces.
    """
    size = piece_s * SAMPLE_RATE
    groups: list[list[int]] = []
    for a, b in phrases:
        if groups and groups[-1][1] - groups[-1][0] < size * 2 / 3 and a - groups[-1][1] < SAMPLE_RATE:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    out = []
    for a, b in groups:
        n = max(1, round((b - a) / size))
        out += [(a + (b - a) * i // n, a + (b - a) * (i + 1) // n) for i in range(n)]
    return out


def language_runs(phrases: list[tuple[int, int, str | None]], total: int, languages: set[str]) -> list[tuple[int, int, str]]:
    """Cut [0, total) into runs of phrases in one language, as (start, end, language).

    A phrase with no usable language (None, or one outside `languages`) joins
    the run before it; leading ones join the first run. Neighbouring runs
    meet halfway between their phrases, so no audio is left out.
    """
    runs: list[list] = []  # [first phrase start, last phrase end, language]
    for start, end, lang in phrases:
        if lang not in languages:
            if runs:
                runs[-1][1] = end
            continue
        if runs and runs[-1][2] == lang:
            runs[-1][1] = end
        else:
            runs.append([start, end, lang])
    out = []
    for i, (start, end, lang) in enumerate(runs):
        a = 0 if i == 0 else (runs[i - 1][1] + start) // 2
        b = total if i == len(runs) - 1 else (end + runs[i + 1][0]) // 2
        out.append((a, b, lang))
    return out


def split_at_switches(pieces: list[tuple[int, int, str | None]], detect: Callable[[int, int], str | None]) -> list[tuple[int, int, str | None]]:
    """Place each language switch to half a piece, as (start, end, language) pieces.

    Two languages often meet inside a piece, and Whisper names only one of
    them, so the switch is placed up to a whole piece off and the other
    language's words there go missing. Where the language changes from A to
    B, the first half of the B piece is checked for A, then the second half of
    the A piece for B; a half that says so becomes a piece of its own.
    `detect(start, end)` names the language of a stretch, or None. The halves
    are shorter than a phrase needs to tell a language; they only choose
    between the two already found on either side.
    """
    repl: dict[int, list[tuple[int, int, str | None]]] = {}
    labeled = [i for i, p in enumerate(pieces) if p[2]]
    for i, j in pairwise(labeled):
        (a1, b1, l1), (a2, b2, l2) = pieces[i], pieces[j]
        if l1 == l2:
            continue
        mid = (a2 + b2) // 2
        if detect(a2, mid) == l1:
            repl[j] = [(a2, mid, l1), (mid, b2, l2)]
            continue
        mid = (a1 + b1) // 2
        if i not in repl and detect(mid, b1) == l2:
            repl[i] = [(a1, mid, l1), (mid, b1, l2)]
    return [x for k, p in enumerate(pieces) for x in repl.get(k, [p])]


def speech_windows(samples: np.ndarray, timeline: list[AudioRegion], count: int = DETECT_WINDOWS, length_s: float = DETECT_WINDOW_S) -> list[np.ndarray]:
    """Up to `count` windows of speech-only audio, spread across the video."""
    parts = [samples[int(r.start * SAMPLE_RATE) : int(r.end * SAMPLE_RATE)] for r in timeline if r.cls == "speech"]
    if not parts:
        return []
    speech = np.concatenate(parts)
    size = int(length_s * SAMPLE_RATE)
    if len(speech) <= size:
        return [speech]
    n = min(count, len(speech) // size)
    starts = np.linspace(0, len(speech) - size, n).astype(int)
    return [speech[s : s + size] for s in starts]


@dataclass
class Result:
    segments: list[RawSegment] = field(default_factory=list)
    language: str | None = None
    language_probability: float | None = None
    languages: list[Language] = field(default_factory=list)
    mixed: bool = False
    model: str = ""
    device: str = ""


def _is_cuda_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in ("cuda", "cublas", "cudnn", "out of memory"))


def transcribe(samples: np.ndarray, timeline: list[AudioRegion], model: str | None, device: str, warnings: list[str]) -> Result:
    """Transcribe on `device`; on a CUDA failure retry once on CPU and say so."""
    try:
        return _transcribe(samples, timeline, model or default_model(device), device)
    except RuntimeError as exc:
        if device != "cuda" or not _is_cuda_failure(exc):
            raise
        cpu_model = model or default_model("cpu")
        warnings.append(f"CUDA failed ({str(exc).strip()[:160]}); fell back to CPU with model {cpu_model}")
        log.warning("CUDA failed, retrying on CPU: %s", exc)
        gc.collect()
        return _transcribe(samples, timeline, cpu_model, "cpu")


def _transcribe(samples: np.ndarray, timeline: list[AudioRegion], model_name: str, device: str) -> Result:
    from faster_whisper import WhisperModel

    log.info("loading %s on %s", model_name, device)
    model = WhisperModel(model_name, device=device, compute_type=COMPUTE_TYPES[device])
    try:
        speech_s = sum(r.end - r.start for r in timeline if r.cls == "speech")
        phrases: list[tuple[int, int, str | None, float]] = []
        if 0 < speech_s <= PHRASE_SPEECH_S:
            for a, b in phrase_pieces(speech_phrases(samples)):
                lang, prob = None, 0.0
                if b - a >= PHRASE_MIN_S * SAMPLE_RATE:
                    lang, prob, _ = model.detect_language(audio=samples[a:b])
                phrases.append((a, b, lang, prob))
            # (language, probability, weight): a phrase weighs its probability times its length.
            detections = [(lang, prob, prob * (b - a) / SAMPLE_RATE) for a, b, lang, prob in phrases if lang and prob >= PHRASE_MIN_PROB]
        else:
            detections = []
            for window in speech_windows(samples, timeline):
                lang, prob, _ = model.detect_language(audio=window)
                detections.append((lang, prob, prob))
        languages, mixed = summarize_languages([(lang, weight) for lang, _, weight in detections])
        primary = languages[0].code if languages else None
        if phrases:
            seen = [(round(a / SAMPLE_RATE, 1), lang if prob >= PHRASE_MIN_PROB else None, round(prob, 2)) for a, _, lang, prob in phrases]
        else:
            seen = [(lang, round(prob, 2)) for lang, prob, _ in detections]
        log.info("language %s: %s -> %s%s", "pieces" if phrases else "windows", seen, primary, " (mixed)" if mixed else "")

        if mixed and phrases:
            # Each run of phrases in one language is transcribed in that language:
            # multilingual mode picks one language per 30 s, which is the whole clip.
            major = {x.code for x in languages if x.share >= MIXED_SHARE}
            usable = [(a, b, lang if prob >= PHRASE_MIN_PROB and lang in major else None) for a, b, lang, prob in phrases]
            raw, info = [], None
            for a, b, lang in language_runs(split_at_switches(usable, partial(_language, model, samples)), len(samples), major):
                segments, info = _run(model, samples[a:b], language=lang)
                raw += [_raw(s, a / SAMPLE_RATE) for s in segments]
        else:
            segments, info = _run(model, samples, language=None if mixed else primary, multilingual=mixed)
            raw = [_raw(s) for s in segments]
        if not languages and raw:
            languages = [Language(code=info.language, share=1.0)]
        if primary:
            probs = [p for lang, p, _ in detections if lang == primary]
            probability = sum(probs) / len(probs)
        else:
            probability = info.language_probability if raw else None
        return Result(
            segments=raw,
            language=primary or (info.language if raw else None),
            language_probability=round(float(probability), 3) if probability is not None else None,
            languages=languages,
            mixed=mixed,
            model=model_name,
            device=device,
        )
    finally:
        # The GPU is shared: give the memory back as soon as we are done.
        del model
        gc.collect()


def _language(model, samples: np.ndarray, a: int, b: int) -> str | None:
    lang, prob, _ = model.detect_language(audio=samples[a:b])
    return lang if prob >= PHRASE_MIN_PROB else None


def _run(model, audio: np.ndarray, **kw):
    return model.transcribe(audio, task="transcribe", vad_filter=True, condition_on_previous_text=False, beam_size=5, **kw)


def _raw(s, offset: float = 0.0) -> RawSegment:
    return RawSegment(
        start=s.start + offset, end=s.end + offset, text=s.text,
        avg_logprob=s.avg_logprob, no_speech_prob=s.no_speech_prob, compression_ratio=s.compression_ratio,
    )
