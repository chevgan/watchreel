"""Who speaks when: speaker diarization with sherpa-onnx.

Two small ONNX models, downloaded once into the user cache on first use:

* pyannote segmentation 3.0 (MIT) finds where voices start and stop and
  where two overlap;
* 3D-Speaker CAM++ (Apache-2.0, trained on Chinese and English speech)
  turns each stretch into a voice print; the prints are clustered into
  speakers.

The speakers are labelled S1, S2, ... in the order they first speak. They
are voices, not names: who S1 is has to come from what is said or shown.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import MissingDependency
from .report import Segment, Speaker

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CLUSTER_THRESHOLD = 0.5  # sherpa-onnx's default: a larger value gives fewer speakers
MIN_TURN_S = 0.3  # shorter voice stretches are dropped
MERGE_GAP_S = 0.5  # one speaker's stretches closer than this are one turn

_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class _Model:
    file: str
    url: str
    sha256: str  # of the file as downloaded
    member: str | None = None  # the file to take out of a .tar.bz2 download


SEGMENTATION = _Model(
    file="pyannote-segmentation-3-0.onnx",
    url=f"{_RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    sha256="24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
    member="sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
)
EMBEDDING = _Model(
    file="3dspeaker_campplus_zh_en_16k.onnx",
    url=f"{_RELEASES}/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    sha256="53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
)


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / __name__.split(".")[0] / "speakers"


def model_path(model: _Model, cache: Path | None = None) -> Path:
    """The model file in the cache, downloaded and checked first if it is not there yet."""
    cache = cache or _cache_dir()
    dest = cache / model.file
    if dest.is_file():
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    log.info("downloading speaker model %s", model.url.rsplit("/", 1)[-1])
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        download = Path(tmp) / "download"
        try:
            with urllib.request.urlopen(model.url, timeout=60) as resp, open(download, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
        except OSError as exc:
            raise MissingDependency(f"could not download the speaker model {model.url} ({exc}); speakers need it once, then it is cached in {cache}") from exc
        digest = hashlib.sha256(download.read_bytes()).hexdigest()
        if digest != model.sha256:
            raise MissingDependency(f"the speaker model from {model.url} has an unexpected checksum ({digest}); not using it")
        if model.member:
            with tarfile.open(download, "r:bz2") as tar:
                try:
                    member = tar.extractfile(model.member)
                except KeyError:
                    member = None
                if member is None:
                    raise MissingDependency(f"{model.member} not found in {model.url}")
                (Path(tmp) / "model").write_bytes(member.read())
            download = Path(tmp) / "model"
        download.replace(dest)
    return dest


def diarize(samples: np.ndarray, num_speakers: int | None = None, cache: Path | None = None) -> list[Turn]:
    """Speaker turns of mono 16 kHz audio, sorted by start, labelled S1, S2, ... by first appearance.

    `num_speakers` fixes the number of speakers when it is known; otherwise
    the voice prints are clustered by distance. Turns of different speakers
    can overlap where two people talk at once.
    """
    if len(samples) == 0:
        return []
    import sherpa_onnx

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(model_path(SEGMENTATION, cache))),
            num_threads=_threads(),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model_path(EMBEDDING, cache)), num_threads=_threads()),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=CLUSTER_THRESHOLD),
        min_duration_on=MIN_TURN_S,
        min_duration_off=MERGE_GAP_S,
    )
    if not config.validate():
        raise MissingDependency("sherpa-onnx rejected the speaker models; delete the cache folder and run again: " + str(cache or _cache_dir()))
    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(np.ascontiguousarray(samples, dtype=np.float32)).sort_by_start_time()
    labels: dict[int, str] = {}
    turns = []
    for seg in result:
        label = labels.setdefault(seg.speaker, f"S{len(labels) + 1}")
        turns.append(Turn(start=round(seg.start, 2), end=round(seg.end, 2), speaker=label))
    return turns


def _threads() -> int:
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def assign(segments: list[Segment], turns: list[Turn]) -> None:
    """Set each speech segment's speaker to the one whose turns cover most of it.

    A segment that no turn covers keeps None. A recognizer segment that spans
    a change of speaker goes to the one who says more of it.
    """
    for seg in segments:
        if seg.cls != "speech" or seg.suspect:
            continue
        overlap: dict[str, float] = {}
        for t in turns:
            o = min(seg.end, t.end) - max(seg.start, t.start)
            if o > 0:
                overlap[t.speaker] = overlap.get(t.speaker, 0.0) + o
        seg.speaker = max(overlap, key=overlap.get) if overlap else None


def summarize(turns: list[Turn]) -> list[Speaker]:
    """Talk time, share and number of turns per speaker, in the order they first speak."""
    order: list[str] = []
    spans: dict[str, list[tuple[float, float]]] = {}
    for t in turns:
        if t.speaker not in spans:
            order.append(t.speaker)
        spans.setdefault(t.speaker, []).append((t.start, t.end))
    talk = {k: _union(v) for k, v in spans.items()}
    total = sum(talk.values())
    return [
        Speaker(id=k, talk_time=round(talk[k], 2), share=round(talk[k] / total, 3) if total else 0.0, turns=len(spans[k]), first=spans[k][0][0])
        for k in order
    ]


def _union(spans: list[tuple[float, float]]) -> float:
    """Seconds covered by the spans, overlaps counted once."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(spans):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total
