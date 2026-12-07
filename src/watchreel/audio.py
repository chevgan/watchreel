"""Speech / music / noise / silence timeline from the raw audio.

Three cheap signals per half-second window:

* loudness (RMS in dBFS) separates silence from sound;
* Silero VAD (the ONNX model shipped with faster-whisper) separates speech
  from other sound;
* spectral flatness separates tonal sound (music) from broadband sound
  (noise, wind, applause).

This is a heuristic, not a trained music detector: singing usually counts as
speech, and very noisy music can count as noise. It exists so the transcript
can be checked against what is actually audible.
"""

from __future__ import annotations

import numpy as np

from .report import AudioRegion

SAMPLE_RATE = 16000
WINDOW_S = 0.5
SILENCE_DB = -45.0
VAD_SPEECH = 0.4
TONAL_FLATNESS = 0.3
MIN_REGION_S = 1.0
VAD_VOICE = 0.5  # Silero's default threshold
VAD_PAUSE = 0.35  # and its default negative threshold (threshold - 0.15)
PAUSE_MIN_S = 0.3


def window_features(samples: np.ndarray, vad_probs: np.ndarray | None, sr: int = SAMPLE_RATE) -> list[dict]:
    """Per-window loudness, flatness and mean VAD probability."""
    win = int(WINDOW_S * sr)
    n = max(1, int(np.ceil(len(samples) / win)))
    vad_step = 512 / sr  # Silero frame length
    feats = []
    for i in range(n):
        chunk = samples[i * win : (i + 1) * win]
        if len(chunk) == 0:
            break
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        db = 20 * np.log10(rms) if rms > 0 else -120.0
        vad = 0.0
        if vad_probs is not None and len(vad_probs):
            a = int(i * WINDOW_S / vad_step)
            b = max(a + 1, int((i + 1) * WINDOW_S / vad_step))
            part = vad_probs[a:b]
            vad = float(part.mean()) if len(part) else 0.0
        feats.append({"db": db, "flatness": spectral_flatness(chunk, sr), "vad": vad})
    return feats


def spectral_flatness(chunk: np.ndarray, sr: int = SAMPLE_RATE, frame: int = 1024) -> float:
    """Median spectral flatness (0 = pure tone, ~1 = white noise) in 100-4000 Hz."""
    if len(chunk) < frame:
        chunk = np.pad(chunk, (0, frame - len(chunk)))
    hop = frame // 2
    window = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, 1 / sr)
    band = (freqs >= 100) & (freqs <= 4000)
    values = []
    for start in range(0, len(chunk) - frame + 1, hop):
        power = np.abs(np.fft.rfft(chunk[start : start + frame] * window))[band] ** 2 + 1e-12
        values.append(float(np.exp(np.mean(np.log(power))) / np.mean(power)))
    return float(np.median(values)) if values else 1.0


def label_window(f: dict) -> tuple[str, float]:
    """(class, confidence) for one window's features."""
    if f["db"] < SILENCE_DB:
        return "silence", min(1.0, 0.5 + (SILENCE_DB - f["db"]) / 20)
    if f["vad"] >= VAD_SPEECH:
        return "speech", f["vad"]
    non_speech = 1.0 - f["vad"]
    if f["flatness"] < TONAL_FLATNESS:
        return "music", non_speech * min(1.0, 0.5 + (TONAL_FLATNESS - f["flatness"]) / TONAL_FLATNESS)
    return "noise", non_speech * min(1.0, 0.5 + (f["flatness"] - TONAL_FLATNESS) / (1 - TONAL_FLATNESS))


def merge_windows(labels: list[tuple[str, float]], duration: float, window: float = WINDOW_S, min_region: float = MIN_REGION_S) -> list[AudioRegion]:
    """Collapse per-window labels into regions, absorbing blips shorter than `min_region`."""
    runs: list[list] = []  # [label, start, end, conf_sum_weighted]
    for i, (label, conf) in enumerate(labels):
        start, end = i * window, min((i + 1) * window, duration)
        if end <= start:
            break
        if runs and runs[-1][0] == label:
            runs[-1][2] = end
            runs[-1][3] += conf * (end - start)
        else:
            runs.append([label, start, end, conf * (end - start)])

    # An absorbed blip adds duration but no confidence to the region that
    # swallows it, so a region full of blips reports lower confidence.
    while len(runs) > 1:
        idx = min(range(len(runs)), key=lambda k: runs[k][2] - runs[k][1])
        r = runs[idx]
        if r[2] - r[1] >= min_region:
            break
        left = runs[idx - 1] if idx > 0 else None
        right = runs[idx + 1] if idx + 1 < len(runs) else None
        if left and right and left[0] == right[0]:
            left[2] = right[2]
            left[3] += right[3]
            del runs[idx : idx + 2]
            continue
        target = max((x for x in (left, right) if x), key=lambda x: x[2] - x[1])
        target[1], target[2] = min(target[1], r[1]), max(target[2], r[2])
        del runs[idx]

    return [
        AudioRegion(start=round(s, 2), end=round(e, 2), cls=label, confidence=round(c / (e - s), 3) if e > s else 0.0)
        for label, s, e, c in runs
    ]


def ratios(timeline: list[AudioRegion]) -> dict[str, float]:
    total = sum(r.end - r.start for r in timeline)
    out = {}
    for cls in ("speech", "music", "noise", "silence"):
        part = sum(r.end - r.start for r in timeline if r.cls == cls)
        out[cls] = round(part / total, 3) if total else 0.0
    return out


def class_shares(timeline: list[AudioRegion], start: float, end: float) -> dict[str, float]:
    """How much of [start, end] each class covers (shares sum to <= 1)."""
    span = end - start
    if span <= 0:
        for r in timeline:
            if r.start <= start <= r.end:
                return {r.cls: 1.0}
        return {}
    out: dict[str, float] = {}
    for r in timeline:
        overlap = min(end, r.end) - max(start, r.start)
        if overlap > 0:
            out[r.cls] = out.get(r.cls, 0.0) + overlap / span
    return out


def region_confidence(timeline: list[AudioRegion], start: float, end: float, cls: str) -> float:
    """Overlap-weighted classifier confidence for `cls` inside [start, end]."""
    num = den = 0.0
    for r in timeline:
        overlap = min(end, r.end) - max(start, r.start)
        if overlap > 0 and r.cls == cls:
            num += r.confidence * overlap
            den += overlap
    return num / den if den else 0.0


def vad_probabilities(samples: np.ndarray) -> np.ndarray:
    """Silero speech probability for every 512-sample frame (32 ms at 16 kHz)."""
    from .native import quiet_objc_duplicates

    with quiet_objc_duplicates():  # faster-whisper loads PyAV's libavdevice, see native.py
        from faster_whisper.vad import get_vad_model

    if len(samples) == 0:
        return np.zeros(0, dtype=np.float32)
    padded = np.pad(samples, (0, (-len(samples)) % 512))
    return np.asarray(get_vad_model()(padded), dtype=np.float32).reshape(-1)


def classify(samples: np.ndarray, sr: int = SAMPLE_RATE, vad: np.ndarray | None = None) -> list[AudioRegion]:
    """Timeline of the audio; `vad` is vad_probabilities(samples) when the caller already has it."""
    if len(samples) == 0:
        return []
    feats = window_features(samples, vad_probabilities(samples) if vad is None else vad, sr)
    return merge_windows([label_window(f) for f in feats], duration=len(samples) / sr)


def voice_pauses(vad: np.ndarray, min_pause: float = PAUSE_MIN_S, sr: int = SAMPLE_RATE) -> list[tuple[float, float]] | None:
    """Gaps in the voice between the first and the last voiced moment, at least `min_pause` long.

    None when no frame is voiced (music, noise or silence only): there is
    nothing to have pauses in, which is not the same as no pauses.

    Read from Silero frames (32 ms) with hysteresis, as Silero's own segmenter
    does: a frame starts a pause below VAD_PAUSE and ends it at VAD_VOICE or
    above, so one quiet frame inside a word is not a pause. Music or noise
    under a gap does not fill it: a pause is where nobody speaks.
    """
    step = 512 / sr
    pauses: list[tuple[float, float]] = []
    voiced, gap_start = False, None
    for i, p in enumerate(vad):
        if p >= VAD_VOICE:
            if gap_start is not None and (i - gap_start) * step >= min_pause:
                pauses.append((round(gap_start * step, 2), round(i * step, 2)))
            voiced, gap_start = True, None
        elif voiced and p < VAD_PAUSE and gap_start is None:
            gap_start = i
    return pauses if voiced else None
