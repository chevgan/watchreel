"""Command line: ``watchreel <url|path> [options]``, ``watchreel mcp`` for the MCP server,
or ``watchreel doctor`` to check that this machine has what watchreel needs.

Prints the report (JSON or Markdown) to stdout, writes report.json,
report.md and, when there is speech, transcript.srt next to the frames, logs
progress to stderr.

Exit codes: 0 ok, 1 unexpected error, 2 bad arguments, 3 source not found
or unsupported, 4 the post needs cookies, 5 download failed, 6 missing
dependency (ffmpeg, CUDA), 7 media could not be processed, 130 interrupted.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .batch import MAX_BATCH, analyze_batch
from .errors import AnalysisError
from .frames import DEFAULT_MAX_FRAMES
from .pipeline import (
    MODES,
    PACKAGE,
    analyze,
    default_out_dir,
    keep_out_of_git,
    package_version,
    write_outputs,
)
from .subtitles import SUBTITLES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PACKAGE,
        description="Turn a video URL or file into structured JSON for LLMs and agents.",
        epilog=f"Run '{PACKAGE} mcp' to start the MCP server on stdio (tools: analyze_video, analyze_batch, get_frames, get_transcript). Run '{PACKAGE} doctor' to check FFmpeg, the libraries, the device and the models on this machine. A file named 'mcp' or 'doctor' is './mcp' or './doctor'.",
    )
    p.add_argument("--version", action="version", version=f"{PACKAGE} {package_version()}")
    p.add_argument("source", help="video URL (anything yt-dlp supports) or local file path")
    p.add_argument("--out", metavar="DIR", help=f"output directory (default: ./{PACKAGE}-out/<slug>-<hash>)")
    p.add_argument("--format", choices=("json", "md"), default="json", help="what to print to stdout (default: json)")
    p.add_argument(
        "--batch",
        type=int,
        metavar="N",
        help=f"the source is a profile, channel or playlist: analyze its first N videos (1 to {MAX_BATCH}; on a profile usually the newest), "
        "each into its own folder, and write summary.md and summary.json with one row per video. Mode defaults to reel",
    )
    p.add_argument("--mode", choices=MODES, default=None, help="reel: add hook, cuts, pace, captions and loop facts for short vertical videos (default: full; reel with --batch)")
    p.add_argument(
        "--transcript-only",
        action="store_true",
        help="the light run: transcript, audio classes and subtitles only, no key frames (same as --no-frames; faster)",
    )
    ocr = p.add_mutually_exclusive_group()
    ocr.add_argument(
        "--ocr",
        action="store_true",
        help="read the on-screen text on the key frames (off by default from 0.8.0: the frames are kept for you to look at). "
        "The first run downloads 13 MB of OCR models",
    )
    ocr.add_argument("--no-ocr", action="store_true", help="do not read on-screen text: the default from 0.8.0, kept so older commands still run")
    p.add_argument("--ocr-cjk", action="store_true", help="read on-screen text, Chinese and Japanese too (implies --ocr; a second OCR pass: two to three times the OCR time)")
    p.add_argument("--no-frames", action="store_true", help="do not keep key frames")
    p.add_argument(
        "--speakers",
        action="store_true",
        help="find who speaks when (S1, S2, ...), for podcasts and interviews. Downloads two models (35 MB) on first use",
    )
    p.add_argument("--num-speakers", type=int, metavar="N", help="the number of speakers, when it is known (implies --speakers)")
    p.add_argument(
        "--subtitles",
        choices=SUBTITLES,
        default="manual",
        help="where the transcript of a URL comes from. manual: the platform's manual subtitles in the original language, otherwise local recognition, "
        "and the platform's automatic captions only if local recognition fails; any: automatic captions in the original language too "
        "(faster, quality not checked, one language assumed); off: always local recognition (default: manual)",
    )
    p.add_argument("--no-subtitles", dest="subtitles", action="store_const", const="off", help="same as --subtitles off")
    p.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES, metavar="N", help=f"frame budget (default: {DEFAULT_MAX_FRAMES})")
    p.add_argument("--cookies", metavar="FILE", help="Netscape cookies file for posts that need a login (never read implicitly)")
    p.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="speech recognition device: auto picks a CUDA GPU, then an Apple GPU (mps), then the CPU (default: auto)")
    p.add_argument("--model", metavar="NAME", help="faster-whisper model, such as small, large-v3-turbo or large-v3 (default: the WATCHREEL_MODEL environment variable if set, else large-v3 on CUDA, large-v3-turbo on an Apple GPU or the CPU)")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr")
    return p


def setup_logging(quiet: bool) -> None:
    logging.basicConfig(level=logging.WARNING, format=f"{PACKAGE}: %(message)s", stream=sys.stderr)
    logging.getLogger(PACKAGE).setLevel(logging.WARNING if quiet else logging.INFO)
    # huggingface_hub writes its warnings with a handler of its own and also
    # passes them up to the root logger, so each one would show twice.
    logging.getLogger("huggingface_hub").propagate = False


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["mcp"]:
        from .mcp_server import main as serve

        return serve()
    if argv[:1] == ["doctor"]:
        from .doctor import main as doctor

        return doctor(argv[1:])
    args = build_parser().parse_args(argv)
    setup_logging(args.quiet)
    if args.max_frames < 0:
        print(f"{PACKAGE}: error: --max-frames must be >= 0", file=sys.stderr)
        return 2

    if args.transcript_only and args.mode == "reel":
        print(f"{PACKAGE}: error: --transcript-only leaves out the key frames that --mode reel measures; use one or the other", file=sys.stderr)
        return 2

    read_text = args.ocr or args.ocr_cjk
    if read_text and (args.no_ocr or args.transcript_only):
        print(f"{PACKAGE}: error: --ocr and --ocr-cjk read text on key frames, which {'--no-ocr' if args.no_ocr else '--transcript-only'} leaves out; use one or the other", file=sys.stderr)
        return 2

    if args.num_speakers is not None and args.num_speakers < 1:
        print(f"{PACKAGE}: error: --num-speakers must be 1 or more", file=sys.stderr)
        return 2

    if args.batch is not None and not 1 <= args.batch <= MAX_BATCH:
        print(f"{PACKAGE}: error: --batch must be between 1 and {MAX_BATCH}", file=sys.stderr)
        return 2

    out_dir = Path(args.out) if args.out else default_out_dir(args.source)
    if not args.out:
        keep_out_of_git(out_dir.parent)
    options = {
        "cookies_file": args.cookies,
        "device": args.device,
        "model": args.model,
        "ocr": read_text,
        "frames": not (args.no_frames or args.transcript_only),
        "max_frames": args.max_frames,
        "subtitles": args.subtitles,
        "ocr_cjk": args.ocr_cjk,
        "speakers": args.speakers,
        "num_speakers": args.num_speakers,
    }
    try:
        if args.batch is not None:
            summary = analyze_batch(args.source, out_dir, limit=args.batch, mode=args.mode or ("full" if args.transcript_only else "reel"), **options)
        else:
            report = analyze(args.source, out_dir=out_dir, mode=args.mode or "full", **options)
    except AnalysisError as exc:
        print(f"{PACKAGE}: error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print(f"{PACKAGE}: interrupted", file=sys.stderr)
        return 130

    if args.batch is not None:
        logging.getLogger(PACKAGE).info("summary written to %s", out_dir)
        sys.stdout.write(summary.to_json() + "\n" if args.format == "json" else summary.to_markdown())
        return 0
    write_outputs(report, out_dir)
    logging.getLogger(PACKAGE).info("report written to %s", out_dir)
    sys.stdout.write(report.to_json() + "\n" if args.format == "json" else report.to_markdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
