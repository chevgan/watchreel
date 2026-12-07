"""The report data model: what `analyze()` returns and what lands in report.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "0.3"

SPEECH_CLASSES = ("speech", "music", "noise", "silence")


@dataclass
class Segment:
    """One piece of the transcript.

    `cls` is what the audio under the segment sounds like (speech, music,
    noise, silence) and `confidence` is how sure the classifier is about
    that label. `suspect` marks text the recognizer probably made up.
    """

    start: float
    end: float
    text: str
    cls: str = "speech"
    confidence: float = 0.0
    suspect: bool = False
    suspect_reasons: list[str] = field(default_factory=list)
    text_confidence: float | None = None
    speaker: str | None = None  # S1, S2, ... with --speakers; None when not run or not covered


@dataclass
class Speaker:
    """One voice found by speaker diarization. A voice, not a name."""

    id: str  # S1, S2, ... in the order they first speak
    talk_time: float  # seconds, overlaps with other speakers included
    share: float  # of all speaker time
    turns: int
    first: float  # when they first speak


@dataclass
class AudioRegion:
    start: float
    end: float
    cls: str
    confidence: float


@dataclass
class Language:
    code: str
    share: float


@dataclass
class Transcript:
    source: str = "none"  # manual_subtitles | auto_subtitles | whisper | none
    language: str | None = None
    language_probability: float | None = None
    languages: list[Language] = field(default_factory=list)
    mixed_language: bool = False
    track: str | None = None
    model: str | None = None
    device: str | None = None
    segments: list[Segment] = field(default_factory=list)


@dataclass
class Audio:
    has_audio: bool = False
    ratios: dict[str, float] = field(default_factory=dict)
    timeline: list[AudioRegion] = field(default_factory=list)


@dataclass
class Frame:
    t: float
    path: str
    reason: str  # start | brief | scene | interval
    scene_score: float | None = None


@dataclass
class Frames:
    dir: str | None = None
    items: list[Frame] = field(default_factory=list)


@dataclass
class OcrSpan:
    start: float
    end: float
    text: str
    confidence: float
    frames: int
    parts: int = 1  # >1: a caption line joined from this many word fragments


@dataclass
class Ocr:
    engine: str | None = None
    device: str | None = None
    items: list[OcrSpan] = field(default_factory=list)


@dataclass
class Said:
    start: float
    end: float
    text: str


@dataclass
class ReelWindow:
    """Trusted speech and on-screen text that overlap [start, end]."""

    start: float
    end: float
    speech: list[Said] = field(default_factory=list)
    text: list[str] = field(default_factory=list)


@dataclass
class Hook(ReelWindow):
    first_frame: str | None = None
    first_frame_text: list[str] | None = None  # None: not measured (no OCR)
    speech_starts: float | None = None  # start of the first trusted speech segment, inside the hook or not
    first_cut: float | None = None


@dataclass
class Span:
    start: float
    end: float


@dataclass
class Pauses:
    """Gaps in the voice between the first and the last voiced moment."""

    count: int = 0
    total: float = 0.0
    longest: Span | None = None
    by_length: dict[str, int] = field(default_factory=dict)  # "0.3-0.7", "0.7-1.5", "1.5-3", "3+" seconds


@dataclass
class Loudness:
    integrated_lufs: float | None = None
    range_lu: float | None = None
    true_peak_dbfs: float | None = None


@dataclass
class Mention:
    kind: str  # account | url | hashtag
    value: str
    source: str  # title | description | speech | text
    t: float | None = None  # None for the title and description


@dataclass
class Cta:
    t: float
    source: str  # speech | text
    kind: str  # comment | code_word | follow | subscribe | like | link | save | share | dm | channel
    phrase: str
    code_word: str | None = None
    in_ending: bool = False


@dataclass
class Reel:
    """Deterministic facts about a short vertical video. No judgement of why it works."""

    duration: float | None = None
    hook: Hook = field(default_factory=lambda: Hook(0.0, 0.0))
    ending: ReelWindow = field(default_factory=lambda: ReelWindow(0.0, 0.0))
    cuts: list[float] = field(default_factory=list)
    cuts_per_10s: float | None = None
    speech_words: int = 0
    words_per_minute: float | None = None
    on_screen_text_share: float | None = None
    caption_fragments: int = 0
    word_captions: bool = False
    cta: list[Cta] = field(default_factory=list)
    loop_similarity: float | None = None
    loops: bool | None = None
    pauses: Pauses | None = None  # None: no audio, or no voice in it
    loudness: Loudness | None = None  # None: no audio
    mentions: list[Mention] = field(default_factory=list)


@dataclass
class Metadata:
    platform: str | None = None
    url: str | None = None
    id: str | None = None
    title: str | None = None
    uploader: str | None = None
    channel: str | None = None
    duration: float | None = None
    upload_date: str | None = None
    view_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    description: str | None = None


@dataclass
class SourceInfo:
    input: str
    kind: str  # url | file
    media_path: str | None = None


@dataclass
class Report:
    source: SourceInfo
    metadata: Metadata = field(default_factory=Metadata)
    has_speech: bool = False
    transcript: Transcript = field(default_factory=Transcript)
    audio: Audio = field(default_factory=Audio)
    frames: Frames = field(default_factory=Frames)
    ocr: Ocr = field(default_factory=Ocr)
    reel: Reel | None = None
    speakers: list[Speaker] | None = None  # None: not run (no --speakers)
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    tool: dict[str, str] = field(default_factory=dict)
    generated_at: str | None = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = _rename_cls(asdict(self))
        # schema_version first: it is the first thing a consumer should check.
        return {"schema_version": data.pop("schema_version"), **data}

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_markdown(self) -> str:
        from .markdown import render

        return render(self)

    def to_srt(self) -> str:
        """Subtitles (SubRip) from the trusted speech, or "" when there is none."""
        from .srt import to_srt

        return to_srt(self.transcript)


def _rename_cls(value: Any) -> Any:
    if isinstance(value, dict):
        return {("class" if k == "cls" else k): _rename_cls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rename_cls(v) for v in value]
    return value
