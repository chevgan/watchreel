"""``uv run python -m bench``: make the clips, run the tools, score, write bench/RESULTS.md.

    uv run python -m bench                      # everything that can run here
    uv run python -m bench --only fast_events   # one category (or case ids)
    uv run python -m bench --prepare-only       # just make/download the clips
    uv run python -m bench --rescore            # score saved outputs again, run nothing

Competitors run only when they are installed and given (see bench/README.md):
``--mva-bin`` for mcp-video-analyzer, ``--claude-video DIR`` for claude-video.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import prepare, results, tools

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default=str(HERE / "work"), help="clips, downloads and raw tool outputs (default: bench/work, not committed)")
    p.add_argument("--only", help="comma-separated categories or case ids")
    p.add_argument("--tools", help=f"comma-separated subset of: {', '.join(tools.ALL)}")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--rescore", action="store_true", help="do not run tools, score what is saved in --work")
    p.add_argument("--text-runs", type=int, default=1, help="read every on-screen text clip this many times with each tool; tables show the range (OCR can differ between runs)")
    p.add_argument("--mva-bin", help="mcp-video-analyzer executable (node_modules/.bin/mcp-video-analyzer)")
    p.add_argument("--whisper-bin", help="whisper-ctranslate2 executable for mcp-video-analyzer's transcription")
    p.add_argument("--claude-video", help="checkout of bradautomates/claude-video")
    p.add_argument("--results", default=str(HERE / "RESULTS.md"))
    args = p.parse_args(argv)

    work = Path(args.work).resolve()
    manifest = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    only = set(args.only.split(",")) if args.only else None
    started = time.time()
    prepared = prepare.prepare(manifest, work, only, log=lambda m: print(f"bench: {m}", file=sys.stderr, flush=True))
    if args.prepare_only:
        return 0

    runners = tools.available(args)
    if args.tools:
        runners = [r for r in runners if r.name in args.tools.split(",")]
    outputs = tools.run_all(runners, prepared, work, rescore=args.rescore, log=lambda m: print(f"bench: {m}", file=sys.stderr, flush=True), text_runs=args.text_runs)
    tools.record_models(runners, outputs)
    run_meta = work / "run.json"
    if not args.rescore:
        run_meta.write_text(json.dumps({"date": results.now(), "minutes": round((time.time() - started) / 60)}), encoding="utf-8")
    meta = json.loads(run_meta.read_text(encoding="utf-8"))
    scored = results.score_all(prepared, outputs)
    (work / "scores.json").write_text(json.dumps(scored, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    text = results.render(scored, runners, tools.skipped(args), meta)
    Path(args.results).write_text(text, encoding="utf-8")
    results.update_readme(HERE / "README.md", scored, runners, meta)
    print(f"bench: wrote {args.results}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
