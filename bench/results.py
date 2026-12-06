"""Score every tool output against the answer keys and write the results page."""

from __future__ import annotations

import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from . import score


def frame_shows_flash(path: str) -> bool:
    """True if most of the image is the flash colour (magenta): the frame was taken while a flash was on screen."""
    import cv2
    import numpy as np

    img = cv2.imread(path)
    if img is None:
        return False
    b, g, r = (img[..., i].astype(int) for i in range(3))
    magenta = (r > 200) & (b > 200) & (g < 70)
    return float(np.mean(magenta)) > 0.5


def score_case(case: dict, truth: dict, out: dict) -> dict:
    cat = case["category"]
    if out.get("error"):
        return {"error": out["error"]}
    s: dict = {}
    if cat == "no_speech":
        s["speech_words"] = out.get("speech_words")
        if "flagged_words" in out:
            s["flagged_words"] = out["flagged_words"]
    elif cat == "language":
        s["cer"] = round(score.cer(truth["text"], out.get("speech_text", "")), 3)
        s["language_ok"] = score.language_ok(truth, out) if "language" in out else None
        s["language"] = out.get("language")
        s["mixed"] = out.get("mixed")
    elif cat == "text":
        items = [t for _, _, t in out.get("ocr", [])]
        s["recall"] = round(score.text_recall(truth["lines"], items), 3)
        s["garbage"] = round(score.garbage_share(truth["lines"], items), 3)
        s["items"] = len(items)
        if out.get("repeats"):
            # --text-runs: the same clip read again; the tables show the range over all runs.
            s["runs"] = []
            for run in [out] + [r for r in out["repeats"] if not r.get("error")]:
                got = [t for _, _, t in run.get("ocr", [])]
                s["runs"].append({"recall": round(score.text_recall(truth["lines"], got), 3), "garbage": round(score.garbage_share(truth["lines"], got), 3), "items": len(got)})
    elif cat == "fast_events":
        frames = out.get("frames", [])
        shown = [f for f in frames if frame_shows_flash(f["path"])]
        s["frames"] = len(frames)
        s["flashes"] = []
        for f in truth["flashes"]:
            # A magenta frame belongs to the flash nearest in time (flashes are seconds apart; some tools round times to 1 s).
            in_frames = any(min(truth["flashes"], key=lambda x: abs(x["t"] - fr["t"])) is f for fr in shown)
            s["flashes"].append({"t": f["t"], "dur": f["dur"], "text": f["text"], "frame": in_frames, "ocr": score.flash_in_ocr(f, out.get("ocr", [])) if "ocr" in out else None})
    elif cat == "reel":
        reel = out.get("reel") or {}
        s |= score.match_cuts(truth["edits"], reel.get("cuts", []))
        s["cta"] = score.cta_match(truth["cta"], reel.get("cta", []))
        s["cta_found"] = sorted({c["kind"] for c in reel.get("cta", [])})
        s["loops"] = reel.get("loops")
        s["loops_ok"] = reel.get("loops") == truth["loops"]
    s["seconds"] = out.get("seconds")
    s["vram_mb"] = out.get("vram_mb")
    return s


def score_all(prepared: dict, outputs: dict) -> dict:
    return {
        cid: {"category": p["case"]["category"], "truth": p["truth"], "tools": {tool: score_case(p["case"], p["truth"], o) for tool, o in outputs.get(cid, {}).items()}}
        for cid, p in prepared.items()
    }


# --- Rendering -------------------------------------------------------------------


def _cmd(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def environment(meta: dict) -> list[str]:
    info = Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []
    cpu = next((ln.split(":", 1)[1].strip() for ln in info if ln.startswith("model name")), platform.processor())
    meminfo = Path("/proc/meminfo").read_text().splitlines() if Path("/proc/meminfo").exists() else []
    mem_kb = next((int(ln.split()[1]) for ln in meminfo if ln.startswith("MemTotal")), 0)
    gpu = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]) or "none"
    ffmpeg = _cmd(["ffmpeg", "-version"]).split("\n")[0].removeprefix("ffmpeg version ").split(" Copyright")[0]
    libs = ", ".join(f"{p} {version(p)}" for p in ("faster-whisper", "ctranslate2", "rapidocr", "onnxruntime", "yt-dlp"))
    return [
        f"- **Date:** {meta['date']} (run took {meta['minutes']} min)",
        f"- **Machine:** {platform.system()} {platform.release()}, {cpu}, {round(mem_kb / 1024 / 1024)} GB RAM, GPU: {gpu} (name, memory, driver)",
        f"- **Software:** Python {platform.python_version()}, FFmpeg {ffmpeg}, {libs}",
    ]


def _yn(v) -> str:
    return "—" if v is None else ("✓" if v else "✗")


def _cell(scores: dict, tool: str, fmt) -> str:
    s = scores["tools"].get(tool)
    if s is None:
        return "—"
    if s.get("error"):
        return f"error ({s['error']})"
    return fmt(s)


def _tools_for(scored: dict, category: str, runners) -> list[str]:
    used = {t for c in scored.values() if c["category"] == category for t in c["tools"]}
    return [r.name for r in runners if r.name in used]


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def _ok_runs(cases, tool):
    return [c["tools"][tool] for _, c in cases if tool in c["tools"] and not c["tools"][tool].get("error")]


def _span(values: list, fmt: str) -> str:
    """One number, or lowest–highest when repeated runs differ (as shown, so 19% and 19.4% are one number)."""
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f"{lo.rstrip('%')}–{hi}" if fmt.endswith("%") else f"{lo}–{hi}"


def tables(scored: dict, runners) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}

    def by_cat(cat):
        return [(cid, c) for cid, c in scored.items() if c["category"] == cat]

    cases = by_cat("no_speech")
    if cases:
        names = _tools_for(scored, "no_speech", runners)
        rows = [[cid] + [_cell(c, t, lambda s: f"{s['speech_words']}" + (f" ({s['flagged_words']} flagged)" if s.get("flagged_words") else "")) for t in names] for cid, c in cases]
        totals = []
        for t in names:
            vals = [s["speech_words"] for s in _ok_runs(cases, t)]
            totals.append(f"**{sum(vals)}** words; {sum(1 for v in vals if v == 0)}/{len(vals)} clips clean")
        rows.append(["**total**"] + totals)
        out["no_speech"] = _table(["clip (no speech in it)"] + names, rows)

    cases = by_cat("language")
    if cases:
        names = _tools_for(scored, "language", runners)

        def lang_cell(s):
            got = f" ({s['language']}{', mixed' if s.get('mixed') else ''})" if s.get("language") else ""
            return f"{s['cer']:.1%} · {_yn(s['language_ok'])}{got}"

        rows = [[cid] + [_cell(c, t, lang_cell) for t in names] for cid, c in cases]
        means = []
        for t in names:
            vals = _ok_runs(cases, t)
            ok = [v["language_ok"] for v in vals if v["language_ok"] is not None]
            means.append((f"**{sum(v['cer'] for v in vals) / len(vals):.1%}** · " + (f"{sum(ok)}/{len(ok)}" if ok else "—")) if vals else "—")
        rows.append(["**mean CER · language right**"] + means)
        out["language"] = _table(["clip"] + names, rows)

    cases = by_cat("text")
    if cases:
        names = _tools_for(scored, "text", runners)

        def text_cell(s):
            runs = s.get("runs") or [s]
            return f"{_span([r['recall'] for r in runs], '.0%')} · {_span([r['garbage'] for r in runs], '.0%')} ({_span([r['items'] for r in runs], 'd')} items)"

        rows = [[cid] + [_cell(c, t, text_cell) for t in names] for cid, c in cases]
        means = []
        for t in names:
            vals = _ok_runs(cases, t)
            # Mean over the clips for each run, then the range of those means.
            n = min(len(v.get("runs") or [v]) for v in vals) if vals else 0
            per_run = [[(v.get("runs") or [v])[k] for v in vals] for k in range(n)]
            recall = [sum(r["recall"] for r in run) / len(run) for run in per_run]
            garbage = [sum(r["garbage"] for r in run) / len(run) for run in per_run]
            means.append(f"**{_span(recall, '.0%')}** · **{_span(garbage, '.0%')}**" if vals else "—")
        rows.append(["**mean**"] + means)
        counts = {t: max((len(v.get("runs") or [v]) for v in _ok_runs(cases, t)), default=1) for t in names}
        out["text"] = _table(["clip"] + [f"{n}: recall · garbage" + (f" ({counts[n]} runs)" if counts[n] > 1 else "") for n in names], rows)

    cases = by_cat("fast_events")
    if cases:
        names = _tools_for(scored, "fast_events", runners)
        rows = []
        for cid, c in cases:
            for i, f in enumerate(c["truth"]["flashes"]):

                def fmt(s, i=i):
                    x = s["flashes"][i]
                    return f"frame {_yn(x['frame'])} · OCR {_yn(x['ocr'])}"

                rows.append([cid, f"{f['t']} s", f"{f['dur']} s", f"`{f['text']}`"] + [_cell(c, t, fmt) for t in names])
        totals = []
        for t in names:
            fl = [x for s in _ok_runs(cases, t) for x in s["flashes"]]
            ocr = [x["ocr"] for x in fl if x["ocr"] is not None]
            totals.append(f"**{sum(x['frame'] for x in fl)}/{len(fl)}** in frames · " + (f"**{sum(ocr)}/{len(ocr)}** read" if ocr else "no OCR"))
        rows.append(["**total**", "", "", ""] + totals)
        counts = [f"{t}: " + ", ".join(f"{cid} {c['tools'][t]['frames']}" for cid, c in cases if t in c["tools"] and not c["tools"][t].get("error")) for t in names]
        out["fast_events"] = _table(["clip", "at", "on screen", "text"] + names, rows) + ["Frames handed to the agent: " + "; ".join(counts) + ".", ""]

    cases = by_cat("reel")
    if cases:
        rows = []
        for cid, c in cases:
            s = c["tools"].get("watchreel")
            if not s or s.get("error"):
                rows.append([cid, "error", "", "", "", ""])
                continue
            cta = s["cta"]
            word = f", code word {_yn(cta['code_word_ok'])}" if cta["code_word_ok"] is not None else ""
            rows.append([
                cid,
                f"{s['hard_found']}/{s['hard_total']}",
                f"{s['dissolve_found']}/{s['dissolve_total']}",
                str(s["false"]),
                f"{cta['found']}/{cta['expected']}{word} (found: {', '.join(s['cta_found']) or 'none'})",
                f"{_yn(s['loops_ok'])} (said {s['loops']}, truth {c['truth']['loops']})",
            ])
        out["reel"] = _table(["clip", "hard cuts found", "dissolves found", "false cuts", "calls to action", "loop"], rows)

    rows = []
    for r in runners:
        runs = [c["tools"][r.name] for c in scored.values() if r.name in c["tools"] and not c["tools"][r.name].get("error")]
        if runs:
            secs = [x["seconds"] for x in runs if x.get("seconds") is not None]
            vram = max((x.get("vram_mb") or 0) for x in runs)
            rows.append([r.name, str(len(runs)), f"{sum(secs):.0f} s", f"{sum(secs) / len(secs):.1f} s", f"{vram} MiB" if vram else "0 (no GPU use seen)"])
    out["cost"] = _table(["tool", "clips", "total time", "mean per clip", "peak GPU memory"], rows)
    return out


TITLES = {
    "no_speech": ("Invented speech on clips without speech", "Words each tool gives as speech on music, noise and silence. Lower is better; 0 is the right answer. watchreel's `suspect` and non-speech segments are counted separately as *flagged*: they are in its report, marked as not trusted, and do not count as speech."),
    "language": ("Non-English speech and language switches", "Character error rate of the text given as speech against the FLEURS reference (lower is better), and whether the language was right: the main language, and for mixed clips also both languages and a mixed flag. Tools that do not report a language show —."),
    "text": ("On-screen text", "Recall: share of reference lines found in the OCR output (normalized, up to 20 % of characters wrong). Garbage: share of OCR items that are neither a reference line nor a piece of one. With `--text-runs N` every tool reads each clip N times on the same files; a range is the lowest and highest of those runs."),
    "fast_events": ("Fast events", "A full-screen magenta card with text flashes for 0.08–0.5 s. *frame*: one of the images the tool hands to the agent shows it (checked on the image pixels, not on timestamps). *OCR*: the flashed text is in the tool's on-screen text at about that moment."),
    "reel": ("Reel facts (watchreel only)", "Edits on a synthetic montage with known times: hard cuts matched within ±0.3 s, dissolves anywhere in their window ±0.3 s; each detected cut can explain one edit only. Calls to action and loop against the known montage. The competitors have no reel facts to compare."),
    "cost": ("Time and GPU memory", "Wall time per clip including model loading (each run is a fresh process), and the peak GPU memory of the tool's process tree from nvidia-smi."),
}


def render(scored: dict, runners, skipped: list[tuple[str, str]], meta: dict) -> str:
    lines = ["# watchreel benchmark: results", "", "Generated by `uv run python -m bench`; do not edit by hand. What is measured and why: [README.md](README.md).", ""]
    lines += environment(meta) + ["", "## Tools", ""]
    lines += [f"- **{r.name}**: {r.version}" for r in runners]
    lines += [f"- **{name}**: {why}" for name, why in skipped] + [""]
    for key, body in tables(scored, runners).items():
        title, about = TITLES[key]
        lines += [f"## {title}", "", about, "", *body]
    return "\n".join(lines).rstrip() + "\n"


def update_readme(readme: Path, scored: dict, runners, meta: dict) -> None:
    """Replace the summary between the results markers in bench/README.md."""
    if not readme.is_file():
        return
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start not in text or end not in text:
        return
    t = tables(scored, runners)
    summary = environment(meta) + ["- **Tools:** " + "; ".join(f"{r.name} {r.version}" for r in runners), ""]
    for key in ("no_speech", "language", "text", "fast_events", "reel", "cost"):
        if key in t:
            rows = [ln for ln in t[key] if ln.startswith("|")]
            # Totals only, except for the short tables; the per-clip rows are in RESULTS.md.
            body = rows if key in ("reel", "cost") else rows[:2] + rows[-1:]
            summary += [f"**{TITLES[key][0]}**", "", *body, ""]
    block = start + "\n" + "\n".join(summary).rstrip() + "\n" + end
    readme.write_text(re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: block, text, flags=re.DOTALL), encoding="utf-8")
