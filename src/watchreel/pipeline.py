"""`analyze()`: run every stage and assemble the report."""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from . import audio as audio_mod
from . import frames as frames_mod
from . import media, source
from . import subtitles as subtitles_mod
from .errors import SourceNotFound
from .report import (
    Audio,
    AudioRegion,
    Frames,
    Language,
    Metadata,
    Ocr,
    Report,
    SourceInfo,
    Transcript,
)
from .segments import RawSegment, assess_all, has_speech, mark_untranscribed
from .subtitles import Cue, TrackChoice

log = logging.getLogger(__name__)

PACKAGE = __name__.split(".")[0]
MODES = ("full", "reel")


def package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(PACKAGE)
    except PackageNotFoundError:
        return "unknown"


def default_out_dir(source_ref: str) -> Path:
    return Path.cwd() / f"{PACKAGE}-out" / source.run_key(source_ref)


def keep_out_of_git(folder: Path) -> None:
    """Put a .gitignore with ``*`` into a default output folder, as .pytest_cache does.

    The folder holds downloaded videos; without it they show up in the
    user's git status and can be committed by accident.
    """
    folder.mkdir(parents=True, exist_ok=True)
    ignore = folder / ".gitignore"
    if not ignore.exists():
        ignore.write_text("# Created by watchreel: downloaded media, frames and reports stay out of git.\n*\n", encoding="utf-8")


def write_outputs(report: Report, out_dir: Path) -> None:
    """report.json, report.md and, when there is speech, transcript.srt in out_dir."""
    (out_dir / "report.json").write_text(report.to_json(), encoding="utf-8")
    (out_dir / "report.md").write_text(report.to_markdown(), encoding="utf-8")
    subtitles_file = out_dir / "transcript.srt"
    if srt := report.to_srt():
        subtitles_file.write_text(srt, encoding="utf-8")
    else:
        subtitles_file.unlink(missing_ok=True)


def analyze(
    source_ref: str,
    *,
    out_dir: str | Path | None = None,
    cookies_file: str | None = None,
    device: str = "auto",
    model: str | None = None,
    ocr: bool = True,
    frames: bool = True,
    max_frames: int = frames_mod.DEFAULT_MAX_FRAMES,
    subtitles: str = "manual",
    mode: str = "full",
    ocr_cjk: bool = False,
    speakers: bool = False,
    num_speakers: int | None = None,
) -> Report:
    """Analyze a video URL or local file.

    Args:
        source_ref: any URL yt-dlp supports, or a path to a local media file.
        out_dir: where downloaded media and frames go. Default
            ``./watchreel-out/<slug>-<hash>``.
        cookies_file: Netscape cookies file for sites that need a login.
            Never read implicitly, never written to.
        device: ``auto`` (CUDA when available, else an Apple GPU through
            MPS, else the CPU), ``cuda``, ``mps`` or ``cpu``. Speech
            recognition fails on ``cuda`` without a GPU; OCR then quietly
            uses the CPU.
        model: faster-whisper model name or path. Default: the
            ``WATCHREEL_MODEL`` environment variable, else one per device.
        ocr: read on-screen text from key frames.
        frames: keep key frames as files in the report.
        max_frames: frame budget.
        subtitles: where the transcript of a URL comes from. ``manual``: the
            platform's manual subtitles in the original language, otherwise
            local recognition; the platform's automatic captions only if local
            recognition fails. ``any``: automatic captions in the original
            language too, before local recognition. ``off``: always local
            recognition.
        mode: ``full``, or ``reel`` to add the ``reel`` section (hook, cuts,
            pace, captions, loop) for short vertical videos.
        ocr_cjk: also read Chinese and Japanese on screen, with a second
            recognizer pass (PP-OCRv5 ch, a 17 MB model downloaded on first
            use); OCR takes two to three times as long, and on videos without
            CJK text it can read icons and patterns as Chinese characters.
        speakers: find who speaks when (S1, S2, ...): the ``speakers`` section
            and a speaker on every speech segment. Two models (35 MB) are
            downloaded on first use; it takes about 2 s per minute of audio
            on a laptop CPU.
        num_speakers: the number of speakers, when it is known (implies
            ``speakers``); otherwise it is found from the voices.
    """
    if num_speakers is not None and num_speakers < 1:
        raise ValueError(f"num_speakers must be 1 or more, got {num_speakers}")
    speakers = speakers or num_speakers is not None
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if subtitles not in subtitles_mod.SUBTITLES:
        raise ValueError(f"subtitles must be one of {subtitles_mod.SUBTITLES}, got {subtitles!r}")
    t_total = time.monotonic()
    timings: dict[str, float] = {}
    warnings: list[str] = []
    media.require_tools()

    out = Path(out_dir) if out_dir else default_out_dir(source_ref)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Source
    t = time.monotonic()
    cues, track, info = None, None, None
    if source.is_url(source_ref):
        log.info("stage fetch: downloading %s", source_ref)
        dl = source.download(source_ref, out, cookies_file, subtitles)
        media_path, info, cues, track = dl.media_path, dl.info, dl.cues, dl.track
        kind = "url"
    else:
        media_path = Path(source_ref).expanduser()
        if not media_path.is_file():
            raise SourceNotFound(f"no such file: {source_ref}")
        kind = "file"
    timings["fetch"] = _since(t)

    probe = media.probe(media_path)
    meta = source.metadata_from_info(info) if info else Metadata(platform="local", title=(probe["tags"].get("title") or media_path.stem))
    meta.duration = meta.duration or (round(probe["duration"], 3) if probe["duration"] else None)
    for key in ("width", "height", "fps"):
        if getattr(meta, key) is None:
            setattr(meta, key, probe.get(key))
    if kind == "file" and not meta.upload_date and probe["tags"].get("creation_time"):
        meta.upload_date = probe["tags"]["creation_time"][:10]
    duration = meta.duration or 0.0

    # 2. Audio classes
    t = time.monotonic()
    samples, timeline, vad = None, [], None
    if probe["has_audio"]:
        log.info("stage audio: classifying speech, music, noise, silence")
        samples = media.decode_audio(media_path)
        vad = audio_mod.vad_probabilities(samples)
        timeline = audio_mod.classify(samples, vad=vad)
    audio_report = Audio(has_audio=probe["has_audio"], ratios=audio_mod.ratios(timeline), timeline=timeline)
    timings["audio"] = _since(t)

    # 3. Speech
    t = time.monotonic()
    transcript = Transcript()
    phrases: list[tuple[float, float]] = []
    if cues and track and subtitles_mod.use_track(track, subtitles):
        transcript = _from_subtitles(track, cues, timeline, warnings, "run with --subtitles manual (MCP: subtitles=\"manual\") to transcribe the audio locally instead")
    elif samples is not None and len(samples):
        from . import speech

        log.info("stage speech: transcribing locally")
        dev = speech.resolve_device(device)
        try:
            result = speech.transcribe(samples, timeline, model, dev, warnings)
        except Exception as exc:
            # Recognition is unavailable here (no model, a broken runtime): the
            # platform's automatic captions are better than no transcript.
            if not (cues and track):
                raise
            log.warning("local speech recognition failed, using automatic captions: %s", exc)
            warnings.append(f"local speech recognition failed ({str(exc).strip()[:200]}); the transcript is the platform's automatic captions instead")
            transcript = _from_subtitles(track, cues, timeline, warnings, "local recognition needs the failure above fixed")
        else:
            transcript = Transcript(
                source="whisper",
                language=result.language,
                language_probability=result.language_probability,
                languages=result.languages,
                mixed_language=result.mixed,
                model=result.model,
                device=result.device,
                segments=assess_all(result.segments, timeline, from_asr=True),
            )
            phrases = result.phrases
            # A light model picked for the user, not by them: say what a larger one would give.
            other = [x.code for x in result.languages if x.code != "en"] or [x for x in (result.language,) if x not in (None, "en")]
            if not model and speech.env_model() is None and speech.is_light(result.model) and other:
                cost = "on a CPU that took about twice the length of the audio in our test" if result.device == "cpu" else "that takes longer"
                # After a GPU failure the rerun should not try the GPU again first.
                cpu = dev != "cpu" and result.device == "cpu"
                cli_cpu, mcp_cpu = (" --device cpu", ', device="cpu"') if cpu else ("", "")
                warnings.append(
                    f"the speech was recognized with the light {result.model} model, which gets more words wrong than larger models outside English; "
                    f"for a more accurate {', '.join(other)} transcript run again with --model {speech.QUALITY_MODEL}{cli_cpu} "
                    f"(MCP: model=\"{speech.QUALITY_MODEL}\"{mcp_cpu}); {cost}"
                )
    timings["speech"] = _since(t)
    # Speech nobody transcribed is said out loud, never left as a silent hole.
    transcript.segments, lost = mark_untranscribed(transcript.segments, timeline, phrases)
    if lost:
        spans = ", ".join(f"{a:.1f}–{b:.1f} s" for a, b in lost)
        warnings.append(
            f"speech not transcribed at {spans} ({sum(b - a for a, b in lost):.0f} s in all): the audio there sounds like speech, "
            "but the recognizer returned no text for it; the transcript is incomplete"
        )

    # 3b. Speakers
    speaker_list = None
    if speakers:
        speaker_list = []
        if samples is not None and len(samples):
            from . import speakers as speakers_mod

            t = time.monotonic()
            log.info("stage speakers: who speaks when")
            turns = speakers_mod.diarize(samples, num_speakers)
            speakers_mod.assign(transcript.segments, turns)
            speaker_list = speakers_mod.summarize(turns)
            timings["speakers"] = _since(t)
        else:
            warnings.append("no audio: speakers skipped")

    # 4. Frames and on-screen text
    frames_report, ocr_report = Frames(), Ocr()
    scenes: list[tuple[float, float]] = []
    changes: list[tuple[float, float]] = []
    if probe["has_video"] and (frames or ocr or mode == "reel"):
        t = time.monotonic()
        log.info("stage frames: finding scene changes and key frames")
        scenes, changes = media.scene_changes(media_path)
    if probe["has_video"] and (frames or ocr):
        frame_dir = out / "frames" if frames else Path(tempfile.mkdtemp(prefix=f"{PACKAGE}-frames-"))
        if frames and frame_dir.exists():
            # Only our own files from an earlier run; never anything else in --out.
            for old in frame_dir.glob("frame_*.jpg"):
                old.unlink()
        items = frames_mod.extract(media_path, frame_dir, duration, max_frames, scenes=scenes, changes=changes)
        timings["frames"] = _since(t)
        if frames:
            frames_report = Frames(dir=str(frame_dir), items=items)
        if ocr:
            from . import ocr as ocr_mod

            t = time.monotonic()
            log.info("stage ocr: reading on-screen text on %d frames", len(items))
            said = [(s.start, s.end, s.text) for s in transcript.segments if s.cls == "speech" and not s.suspect]
            spans, ocr_device = ocr_mod.read_frames(items, speech=said, device=device, cjk=ocr_cjk)
            ocr_report = Ocr(engine=ocr_mod.ENGINE_NAME_CJK if ocr_cjk else ocr_mod.ENGINE_NAME, device=ocr_device, items=spans)
            timings["ocr"] = _since(t)
        if not frames:
            shutil.rmtree(frame_dir, ignore_errors=True)
    elif not probe["has_video"]:
        warnings.append("no video stream: frames and on-screen text skipped")

    report = Report(
        source=SourceInfo(input=source_ref, kind=kind, media_path=str(media_path)),
        metadata=meta,
        has_speech=has_speech(transcript.segments),
        transcript=transcript,
        audio=audio_report,
        frames=frames_report,
        ocr=ocr_report,
        speakers=speaker_list,
        warnings=warnings,
    )

    # 5. Reel facts
    if mode == "reel":
        from . import reel as reel_mod

        t = time.monotonic()
        log.info("stage reel: hook, cuts, pace, pauses, captions, loop, loudness")
        # The site's duration is rounded (56 s for a 55.7 s file): the last frame is looked for in the file itself.
        end = probe["duration"] or duration
        loop = media.frame_similarity(media_path, 0.1, end - 0.25) if probe["has_video"] and end > 0.5 else None
        pauses = audio_mod.voice_pauses(vad) if vad is not None else None
        level = media.loudness(media_path) if probe["has_audio"] else None
        report.reel = reel_mod.build(report, scenes, loop, pauses=pauses, loudness=level)
        timings["reel"] = _since(t)

    timings["total"] = _since(t_total)
    report.timings = timings
    report.tool = {"name": PACKAGE, "version": package_version()}
    report.generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    return report


def _from_subtitles(track: TrackChoice, cues: list[Cue], timeline: list[AudioRegion], warnings: list[str], local_hint: str) -> Transcript:
    """A transcript from a subtitle track; automatic captions come with a warning that says what they cannot do."""
    if track.kind == "auto":
        warnings.append(
            f"the transcript is the platform's automatic captions (track {track.key}): their quality is not checked and they can be garbled; "
            f"they assume one language for the whole video, so a second language is not detected and its words are often lost or misspelled; {local_hint}"
        )
    return Transcript(
        source=f"{track.kind}_subtitles",
        language=track.language,
        languages=[Language(code=track.language, share=1.0)],
        track=track.key,
        segments=assess_all([RawSegment(start=s, end=e, text=txt) for s, e, txt in cues], timeline, from_asr=False),
    )


def _since(t: float) -> float:
    return round(time.monotonic() - t, 2)
