"""Local speech recognition with faster-whisper.

The language is never forced from outside. With up to two minutes of speech
(reels, shorts, clips) it is detected on every two seconds or so of speech, so
a clip that switches between Russian and English every sentence, with or
without a pause between them, is seen as mixed, and each run of speech in one
language is transcribed in that language. A language with little of the
speech (one English sentence in a Russian reel) gets runs of its own too when
a piece names it with confidence. Speech that a run leaves without
text (a short phrase in the other language near a switch) is transcribed on
its own. Longer
videos are checked on several 30-second windows of speech spread over the
video; if those disagree, transcription runs in faster-whisper's
multilingual mode, which picks the language per 30 seconds. Nothing is ever
translated.
"""

from __future__ import annotations

import gc
import logging
import os
import platform
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise

import numpy as np

from .audio import SAMPLE_RATE
from .errors import BadArguments, MissingDependency
from .report import AudioRegion, Language
from .segments import (
    UNTRANSCRIBED_PHRASE_MIN_S,
    RawSegment,
    normalize,
    untranscribed_phrases,
)

log = logging.getLogger(__name__)

# The default model of each device. On a 1:51 Russian voiceover on an M5 Pro the
# speech stage took about 21 s on the Apple GPU with large-v3-turbo and small
# telling the language, word times on (0.6.0 with small alone: 17 s, with more
# mistakes); on that Mac's CPU large-v3-turbo took 236 s while it told the
# language itself, 68 s with small telling it, against 58 s for small alone, so
# the CPU gets large-v3-turbo too.
DEFAULT_MODELS = {"cuda": "large-v3", "mps": "large-v3-turbo", "cpu": "large-v3-turbo"}
MODEL_ENV = "WATCHREEL_MODEL"
# What the first run downloads for a model (the faster-whisper files on Hugging Face).
MODEL_SIZES = {"small": "0.5 GB", "large-v3-turbo": "1.6 GB", "turbo": "1.6 GB", "large-v3": "3 GB"}
LIGHT_MODELS = ("tiny", "base", "small")
# On Apple GPUs (MPS) CTranslate2 turns int8 requests into float16 anyway.
COMPUTE_TYPES = {"cuda": "float16", "mps": "float16", "cpu": "int8"}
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
# A language under MIXED_SHARE still gets runs of its own when a piece names it
# with at least this probability: decoded in the main language, a short English
# sentence in Russian speech came back translated into Russian, or was dropped
# with no gap left to show it. Its other pieces then count from PHRASE_MIN_PROB,
# as for a major language. When DETECT_MODEL named it, the decoding model must
# name it on that piece too: small once heard English (0.84) in a Russian
# sentence full of English terms, and the Russian run decoded alone then spelled
# the terms in Cyrillic.
ISLAND_MIN_PROB = 0.8
# Telling the language runs the whole encoder on every piece, and the large
# models' encoder is slow on the Apple GPU and the CPU: on a 1:51 reel on an
# M5 Pro, large-v3-turbo spent 40-55 s on 53 pieces, small about 8 s. On CUDA
# the decoding model tells it (on a server GPU large-v3 told the same 53 pieces
# in about 8 s). DETECT_MODEL only names the language of the 2 s pieces; the
# decoding model still tells it on the 30 s windows of longer videos (a few
# calls), confirms an island (ISLAND_MIN_PROB), places each switch
# (split_at_switches) and checks the stretches left without text (fill_holes):
# when small did those too, a switch moved and the benchmark's mixed_ru_en
# lost «в июле».
DETECT_MODEL = "small"
# Speech left without text in a mixed clip is checked for the other language from this
# length (see fill_holes). Shorter stretches are mostly timestamp drift, and too short
# to tell a language on.
FILL_MIN_S = 0.5
# Word times start a segment at its first word, and after speech in another
# language that word can start too early: on the benchmark's mixed_ru_en_inserts
# «Испанцы» got 4.74-5.58 s, over the "sense" (4.70-4.90 s) of the English insert
# before it, so the insert, decoded alone up to 4.74 s, came back as "you that
# didn't seem to make". faster-whisper keeps Whisper's own segment start when it
# is more than 0.5 s after the first word's, so the first word covers at most
# this much of speech that is not its own (see fill_holes).
EDGE_S = 0.5
# A word decoded past the end of such a stretch is its own when it ends at most
# EDGE_KEEP_S past it: "sense" ended 0.16 s past it with large-v3 on CUDA and
# 0.24 s with large-v3-turbo on an Apple GPU. Only a first word of at least
# twice that is run over («Испанцы» was 0.84 and 0.88 s), so it keeps at least
# half of itself; a shorter one, such as «И», is decoded again in the stretch's
# language and written twice, and is never the one that starts too early by
# that much. A word of the stretch that starts more than EDGE_JITTER_S before
# its end, has at least half of itself in the stretch and runs past EDGE_KEEP_S
# is kept, cut at the end of the stretch, as before. EDGE_JITTER_S is a margin
# for word times of two decodes of the same audio (not measured). These limits
# were set on that one clip.
EDGE_KEEP_S = 0.3
EDGE_JITTER_S = 0.1


def cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 - a broken driver or runtime counts as "no GPU"
        return 0


def mps_available() -> bool:
    """True on Apple Silicon when the installed CTranslate2 has its Metal (MPS) backend."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import ctranslate2

        return "float16" in ctranslate2.get_supported_compute_types("mps")
    except Exception:  # noqa: BLE001 - an older CTranslate2 without MPS, or no Metal device
        return False


def resolve_device(requested: str = "auto", cuda_count: int | None = None, mps: bool | None = None) -> str:
    """``auto``: a CUDA GPU, else an Apple GPU (MPS), else the CPU."""
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        if not (mps_available() if mps is None else mps):
            raise MissingDependency("--device mps was requested but CTranslate2 has no Metal (MPS) backend here")
        return "mps"
    count = cuda_device_count() if cuda_count is None else cuda_count
    if requested == "cuda" and count == 0:
        raise MissingDependency("--device cuda was requested but CTranslate2 sees no CUDA device")
    if count > 0:
        return "cuda"
    return "mps" if (mps_available() if mps is None else mps) else "cpu"


def env_model() -> str | None:
    """The model named in WATCHREEL_MODEL, if any. A child process (the MCP server's analysis) inherits it."""
    return os.environ.get(MODEL_ENV, "").strip() or None


# A Hugging Face repo id, such as Systran/faster-whisper-small.
_REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


def check_model(model: str | None) -> None:
    """Raise BadArguments when the model asked for (`model`, else WATCHREEL_MODEL) cannot be loaded by name.

    A model is a faster-whisper model name (small, turbo...), a folder, or a
    Hugging Face repo id. Checked before anything is downloaded: a wrong name
    would otherwise end the run in a traceback after the download, or quietly
    put a link's automatic captions in place of the transcript.
    """
    name = model or env_model()
    if name is None:
        return
    from faster_whisper.utils import available_models

    if name in available_models() or os.path.isdir(name) or _REPO_ID.fullmatch(name):
        return
    where = "" if model else f" (set in {MODEL_ENV})"
    raise BadArguments(
        f"speech model '{name}'{where} is not a faster-whisper model name, a folder or a Hugging Face repo id; use small, large-v3-turbo or large-v3"
    )


def model_cached(name: str) -> bool:
    """True when the model is a folder or already in the Hugging Face cache. Uses no network."""
    if os.path.isdir(name):
        return True
    from faster_whisper.utils import download_model

    try:
        download_model(name, local_files_only=True)
    except Exception:  # noqa: BLE001 - not in the cache, in any of the ways huggingface_hub says it
        return False
    return True


def load_model(name: str, device: str):
    """faster-whisper's WhisperModel. A model not on this machine yet is downloaded first, and that is a stage of its own.

    The MCP server turns stage lines into progress: without one the first
    run shows "transcribing" for the whole download, and a timeout during it
    blames recognition.
    """
    from faster_whisper import WhisperModel

    if model_cached(name):
        return WhisperModel(name, device=device, compute_type=COMPUTE_TYPES[device])
    size = f" (about {MODEL_SIZES[name]}, once)" if name in MODEL_SIZES else " (once)"
    log.info("stage speech: downloading %s%s", name, size)
    model = WhisperModel(name, device=device, compute_type=COMPUTE_TYPES[device])
    log.info("stage speech: transcribing locally")
    return model


def default_model(device: str) -> str:
    """The model a run uses when none is passed: WATCHREEL_MODEL, else the device's default."""
    return env_model() or DEFAULT_MODELS[device]


def is_light(model: str) -> bool:
    """True for the light models (tiny, base, small), which make many more mistakes outside English."""
    return model.removesuffix(".en") in LIGHT_MODELS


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
    # Spoken phrases the voice detector found, in seconds: what the transcript is checked against.
    phrases: list[tuple[float, float]] = field(default_factory=list)


def _is_cuda_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in ("cuda", "cublas", "cudnn", "out of memory"))


# CTranslate2's Metal errors name MPS or Metal as a word ("MPS buffer allocation
# failed", "Metal command buffer failed"); a model file that cannot be opened or
# a download that broke is not a reason to blame the GPU, and neither is "mps"
# inside another word (word_timestamps, a path like /Users/lamps/).
_MPS_ERROR = re.compile(r"\b(mps|metal)\b|out of memory", re.IGNORECASE)


def _is_mps_failure(exc: Exception) -> bool:
    return bool(_MPS_ERROR.search(str(exc)))


GPU_NAMES = {"cuda": "CUDA", "mps": "the Apple GPU (MPS)"}


def transcribe(samples: np.ndarray, timeline: list[AudioRegion], model: str | None, device: str, warnings: list[str]) -> Result:
    """Transcribe on `device`; when the GPU fails, retry once on the CPU and say so.

    Only errors that name the GPU (CUDA, MPS, Metal) or memory count as a GPU failure.
    On MPS a ValueError counts too: CTranslate2 raises some Metal errors as one.
    The CPU gets the model asked for, or the CPU's default (WATCHREEL_MODEL included).
    """
    try:
        return _transcribe(samples, timeline, model or default_model(device), device)
    except (RuntimeError, ValueError) as exc:
        gpu_failed = (device == "cuda" and isinstance(exc, RuntimeError) and _is_cuda_failure(exc)) or (device == "mps" and _is_mps_failure(exc))
        if not gpu_failed:
            raise
        cpu_model = model or default_model("cpu")
        warnings.append(f"{GPU_NAMES[device]} failed ({str(exc).strip()[:160]}); fell back to CPU with model {cpu_model}; --device cpu (MCP: device=\"cpu\") skips the GPU")
        log.warning("%s failed, retrying on CPU: %s", device, exc)
        gc.collect()
        return _transcribe(samples, timeline, cpu_model, "cpu")


def _transcribe(samples: np.ndarray, timeline: list[AudioRegion], model_name: str, device: str) -> Result:
    import ctranslate2
    from huggingface_hub.utils import RepositoryNotFoundError

    # CTranslate2 warns that MPS is experimental on every load, and on the CPU
    # of an Apple Silicon Mac it suggests MPS; watchreel already picks MPS there.
    ctranslate2.set_log_level(logging.ERROR)
    log.info("loading %s on %s", model_name, device)
    try:
        model = load_model(model_name, device)
    except RepositoryNotFoundError as exc:
        # A name shaped like a repo id passes check_model; Hugging Face has the last word.
        where = f" (set in {MODEL_ENV})" if env_model() == model_name else ""
        raise BadArguments(f"speech model '{model_name}'{where} is not on Hugging Face, or it is private; use small, large-v3-turbo or large-v3") from exc
    try:
        speech_s = sum(r.end - r.start for r in timeline if r.cls == "speech")
        vad = speech_phrases(samples) if speech_s > 0 else []
        phrases: list[tuple[int, int, str | None, float]] = []
        told_by_model = True
        if 0 < speech_s <= PHRASE_SPEECH_S:
            detector = _detector(model, model_name, device)
            for a, b in phrase_pieces(vad):
                lang, prob = None, 0.0
                if b - a >= PHRASE_MIN_S * SAMPLE_RATE:
                    lang, prob, _ = detector.detect_language(audio=samples[a:b])
                phrases.append((a, b, lang, prob))
            told_by_model = detector is model
            del detector  # the GPU is shared: free it before decoding
            gc.collect()
            # (language, probability, weight): a phrase weighs its probability times its length.
            detections = [(lang, prob, prob * (b - a) / SAMPLE_RATE) for a, b, lang, prob in phrases if lang and prob >= PHRASE_MIN_PROB]
        else:
            detections = []
            for window in speech_windows(samples, timeline):
                lang, prob, _ = model.detect_language(audio=window)
                detections.append((lang, prob, prob))
        languages, mixed = summarize_languages([(lang, weight) for lang, _, weight in detections])
        primary = languages[0].code if languages else None
        # The languages the clip is cut into runs by (see ISLAND_MIN_PROB).
        run_langs = {x.code for x in languages if x.share >= MIXED_SHARE}
        for a, b, lang, prob in phrases:
            if lang and lang not in run_langs and prob >= ISLAND_MIN_PROB and (told_by_model or _language(model, samples, a, b) == lang):
                run_langs.add(lang)
        log.info("%s", language_summary(languages, mixed, phrases, len(detections), run_langs))
        if phrases:
            seen = [(round(a / SAMPLE_RATE, 1), lang if prob >= PHRASE_MIN_PROB else None, round(prob, 2)) for a, _, lang, prob in phrases]
        else:
            seen = [(lang, round(prob, 2)) for lang, prob, _ in detections]
        log.debug("language %s: %s", "pieces" if phrases else "windows", seen)

        if phrases and len(run_langs) >= 2:
            # Each run of phrases in one language is transcribed in that language:
            # multilingual mode picks one language per 30 s, which is the whole clip.
            usable = [(a, b, lang if prob >= PHRASE_MIN_PROB and lang in run_langs else None) for a, b, lang, prob in phrases]
            raw, info = [], None
            runs = language_runs(split_at_switches(usable, partial(_language, model, samples)), len(samples), run_langs)
            for a, b, lang in runs:
                segments, info = _run(model, samples[a:b], language=lang)
                raw += [_raw(s, a / SAMPLE_RATE) for s in segments]
            # A phrase in the wrong run's language often comes back with no text at all.
            raw = fill_holes(
                model, samples, raw, [(a / SAMPLE_RATE, b / SAMPLE_RATE) for a, b in vad], timeline,
                [(a / SAMPLE_RATE, b / SAMPLE_RATE, x) for a, b, x in runs],
            )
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
            phrases=[(a / SAMPLE_RATE, b / SAMPLE_RATE) for a, b in vad],
        )
    finally:
        # The GPU is shared: give the memory back as soon as we are done.
        del model
        gc.collect()


def language_summary(languages: list[Language], mixed: bool, phrases: list, windows: int, run_langs: set[str]) -> str:
    """One short line for stderr: the languages with their shares, how many pieces or windows, how many unsure.

    The full per-piece list goes to the debug log; at about 60 pieces it is
    over 1 KB, and a command-line agent reads stderr into its context.
    """
    shares = ", ".join(f"{x.code} {x.share:.0%}" for x in languages[:4]) + (", ..." if len(languages) > 4 else "") or "unknown"
    if phrases:
        unsure = sum(1 for _, _, lang, prob in phrases if not lang or prob < PHRASE_MIN_PROB)
        counted = f"{len(phrases)} pieces, {unsure} unsure"
    else:
        counted = f"{windows} windows"
    note = "; mixed" if mixed else f"; runs in {', '.join(sorted(run_langs))}" if phrases and len(run_langs) >= 2 else ""
    return f"language: {shares} ({counted}){note}"


def detect_model(model_name: str, device: str) -> str | None:
    """DETECT_MODEL when it, not `model_name`, tells the language on `device`; None when `model_name` does.

    The decoding model tells it on CUDA, when it is light already, and when it
    is an English-only model (``.en``).
    """
    if device == "cuda" or is_light(model_name) or model_name.endswith(".en"):
        return None
    return DETECT_MODEL


def _detector(model, model_name: str, device: str):
    """The model that tells the language of the pieces (see detect_model and DETECT_MODEL).

    If DETECT_MODEL cannot be loaded (not downloaded, and no network to get
    it), `model` tells it, as before 0.7.0.
    """
    if detect_model(model_name, device) is None:
        return model
    try:
        detector = load_model(DETECT_MODEL, device)
    except Exception as exc:  # noqa: BLE001 - any failure here only costs time
        log.warning("could not load %s to tell the language (%s); %s tells it", DETECT_MODEL, exc, model_name)
        return model
    log.info("language told by %s on %s", DETECT_MODEL, device)
    return detector


def fill_holes(
    model, samples: np.ndarray, raw: list[RawSegment], phrases: list[tuple[float, float]], timeline: list[AudioRegion], runs: list[tuple[float, float, str]]
) -> list[RawSegment]:
    """Transcribe on its own every phrase the language runs left without text; return all segments in time order.

    A run decoded in one language skips a phrase in the other one (\"No
    worries.\" between two Russian sentences), and a language can't be told
    reliably on a second or so of speech, so near a switch or in an unsure
    piece a phrase can land in the wrong run. Each stretch of speech with no
    text over it (`untranscribed_phrases`, from FILL_MIN_S) is checked: if the
    likelier of the runs' languages there is not the language of its run
    (`runs`: start and end in seconds, language), it is decoded alone in that
    language. In the run's own language a stretch shorter than
    UNTRANSCRIBED_PHRASE_MIN_S is a timestamp that ends early, and decoding it
    would repeat words; a longer one is lost speech and is decoded too.
    """
    languages = {lang for _, _, lang in runs}
    added, holes, raw = [], untranscribed_phrases(raw, phrases, timeline, FILL_MIN_S), list(raw)
    for a, b in holes:
        audio = samples[int(a * SAMPLE_RATE) : int(b * SAMPLE_RATE)]
        _, _, probs = model.detect_language(audio=audio)
        lang = max((p, code) for code, p in probs if code in languages)[1]
        if lang == next((x for s, e, x in runs if s <= (a + b) / 2 < e), None) and b - a < UNTRANSCRIBED_PHRASE_MIN_S:
            continue
        # A hole that ends where a segment starts runs on over that segment's first word (EDGE_S).
        i = next((i for i, s in enumerate(raw) if s.words and abs(s.start - b) < 0.01), None)
        nxt = raw[i] if i is not None else None
        if nxt is not None and nxt.words[0][1] - max(nxt.words[0][0], b) < 2 * EDGE_KEEP_S:
            nxt = None
        end = b if nxt is None else min(nxt.words[0][1], b + EDGE_S)
        # The voice detector already says this is speech; Whisper's own VAD would cut it again.
        segments, _ = _run(model, samples[int(a * SAMPLE_RATE) : int(end * SAMPLE_RATE)], language=lang, vad_filter=False)
        new = [_raw(s, a) for s in segments]
        if nxt is not None:
            new = _before(new, b, nxt.words[0])
        if new and nxt is not None and nxt.start < new[-1].end < nxt.words[0][1]:
            # The next segment starts where this speech ends, and so does its first word.
            raw[i] = replace(nxt, start=new[-1].end, words=[(new[-1].end, *nxt.words[0][1:]), *nxt.words[1:]])
        added += new
    log.info("stretches of speech left without text: %d, decoded alone: %d segments", len(holes), len(added))
    return sorted(raw + added, key=lambda s: s.start)


def _before(segments: list[RawSegment], b: float, first: tuple[float, float, str, float]) -> list[RawSegment]:
    """The words of a hole decoded past its end `b` that are its own, and not the next segment's `first` word.

    A word kept ends at most EDGE_KEEP_S past `b`; one that starts well inside the
    hole, has at least half of itself there and runs on is cut at `b`. A last word
    that starts at `b` and that `first` starts with is taken for the start of that
    word, decoded in the same language ("Ca" before "Canada"); a real word of the
    hole that begins the next word and was placed past `b` is lost with it.
    """
    out = []
    for seg in segments:
        words = [w if w[1] <= b + EDGE_KEEP_S else (w[0], b, *w[2:]) for w in seg.words or [] if w[1] <= b + EDGE_KEEP_S or (w[0] < b - EDGE_JITTER_S and b - w[0] >= (w[1] - w[0]) / 2)]
        if not seg.words:
            if seg.end <= b + EDGE_KEEP_S:
                out.append(seg)
        elif words:
            out.append(seg if words == seg.words else replace(seg, start=words[0][0], end=words[-1][1], text="".join(w[2] for w in words), words=words))
    if out and out[-1].words:
        words = out[-1].words
        last = normalize(words[-1][2])
        if words[-1][0] > b - EDGE_JITTER_S / 2 and len(last) >= 2 and normalize(first[2]).startswith(last):
            words = words[:-1]
            out[-1:] = [replace(out[-1], end=words[-1][1], text="".join(w[2] for w in words), words=words)] if words else []
    return out


def _language(model, samples: np.ndarray, a: int, b: int) -> str | None:
    lang, prob, _ = model.detect_language(audio=samples[a:b])
    return lang if prob >= PHRASE_MIN_PROB else None


def _run(model, audio: np.ndarray, **kw):
    kw.setdefault("vad_filter", True)
    # Word times also cut Whisper's windows at word ends and set each segment's
    # edges from its words (see docs/reference.md, Word times).
    return model.transcribe(audio, task="transcribe", condition_on_previous_text=False, beam_size=5, word_timestamps=True, **kw)


def _raw(s, offset: float = 0.0) -> RawSegment:
    # With word times faster-whisper gives numpy floats; plain floats keep them
    # out of the report and of comparisons such as `value == []`.
    return RawSegment(
        start=float(s.start) + offset, end=float(s.end) + offset, text=s.text,
        avg_logprob=s.avg_logprob, no_speech_prob=s.no_speech_prob, compression_ratio=s.compression_ratio,
        words=None if s.words is None else [(float(w.start) + offset, float(w.end) + offset, w.word, float(w.probability)) for w in s.words],
    )
