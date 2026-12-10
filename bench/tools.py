"""The tools under test, each run as a child process on one clip, with its output turned into one common shape.

Common shape (keys a tool cannot fill are left out, so the tables show "—"):

* ``speech_text``, ``speech_words``: what the tool gives as speech;
  ``flagged_words``: text it outputs but marks as not trusted (watchreel only);
* ``language``, ``languages``, ``mixed``;
* ``frames``: ``[{"t", "path"}]`` images the tool hands to the agent;
* ``ocr``: ``[(start, end, text)]``;
* ``reel``: ``{"cuts", "loops"}``;
* ``seconds``, ``vram_mb`` (peak over the tool's process tree, from nvidia-smi).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

from . import score

ALL = ("watchreel", "faster-whisper", "mcp-video-analyzer", "mcp-video-analyzer-tiny", "claude-video")
SPEECH = {"no_speech", "language"}


# --- GPU memory -----------------------------------------------------------------


def _children(root: int) -> set[int]:
    parents: dict[int, int] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            parents[int(stat.parent.name)] = int(fields[1])
        except (OSError, IndexError, ValueError):
            continue
    tree, grew = {root}, True
    while grew:
        more = {pid for pid, ppid in parents.items() if ppid in tree} - tree
        tree |= more
        grew = bool(more)
    return tree


class VramPeak(threading.Thread):
    """Peak GPU memory of a process and its children, polled with nvidia-smi."""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self.pid, self.peak, self._halt = pid, 0, threading.Event()

    def run(self) -> None:
        if not shutil.which("nvidia-smi"):
            return
        while not self._halt.is_set():
            proc = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
            tree = _children(self.pid)
            used = sum(int(m) for p, m in (ln.split(",") for ln in proc.stdout.strip().splitlines() if "," in ln) if int(p) in tree)
            self.peak = max(self.peak, used)
            self._halt.wait(0.5)

    def stop(self) -> int:
        self._halt.set()
        self.join(timeout=5)
        return self.peak


def timed(cmd: list[str], log_path: Path, env: dict | None = None, cwd: str | None = None, timeout: float = 1800) -> tuple[subprocess.CompletedProcess, float, int]:
    started = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, env=env, cwd=cwd, text=True)
        watch = VramPeak(proc.pid)
        watch.start()
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        peak = watch.stop()
    return subprocess.CompletedProcess(cmd, proc.returncode, out, None), round(time.monotonic() - started, 2), peak


# --- Tools ----------------------------------------------------------------------


@dataclass
class Tool:
    name: str
    categories: set[str]
    version: str = ""
    note: str = ""
    env: dict = field(default_factory=dict)

    def applies(self, category: str) -> bool:
        return category in self.categories

    def run(self, clip: Path, out: Path, category: str) -> dict:
        raise NotImplementedError


class Watchreel(Tool):
    def run(self, clip, out, category):
        # On-screen text is read only with --ocr from 0.8.0; the benchmark keeps measuring it, as before.
        cmd = [sys.executable, "-m", "watchreel.cli", str(clip), "--out", str(out), "--format", "json", "--ocr", "-q"]
        if category == "reel":
            cmd += ["--mode", "reel"]
        # The benchmark measures each device's default model: a WATCHREEL_MODEL left in the shell would change it.
        env = {k: v for k, v in os.environ.items() if k != "WATCHREEL_MODEL"}
        proc, secs, vram = timed(cmd, out / "stderr.log", env=env)
        if proc.returncode != 0:
            return {"error": f"exit {proc.returncode}", "seconds": secs, "vram_mb": vram}
        (out / "stdout.json").write_text(proc.stdout, encoding="utf-8")
        return {"seconds": secs, "vram_mb": vram}

    @staticmethod
    def parse(out: Path) -> dict:
        r = json.loads((out / "report.json").read_text(encoding="utf-8"))
        segs = r["transcript"]["segments"]
        trusted = [s for s in segs if s["class"] == "speech" and not s["suspect"]]
        reel = r.get("reel")
        return {
            "speech_text": " ".join(s["text"] for s in trusted),
            "speech_words": score.watchreel_speech_words(segs),
            "flagged_words": sum(score.word_count(s["text"]) for s in segs if s not in trusted),
            "language": r["transcript"]["language"],
            "languages": [x["code"] for x in r["transcript"]["languages"]],
            "mixed": r["transcript"]["mixed_language"],
            "has_speech": r["has_speech"],
            "model": r["transcript"]["model"],
            "device": r["transcript"]["device"],
            "frames": [{"t": f["t"], "path": f["path"]} for f in r["frames"]["items"]],
            "ocr": [(s["start"], s["end"], s["text"]) for s in r["ocr"]["items"]],
            "reel": {"cuts": reel["cuts"], "loops": reel["loops"]} if reel else None,
        }


class FasterWhisper(Tool):
    """faster-whisper large-v3 as the library ships it: no VAD, no filters, language from the first 30 s."""

    def run(self, clip, out, category):
        proc, secs, vram = timed([sys.executable, "-m", "bench.baseline_whisper", str(clip)], out / "stderr.log", cwd=str(Path(__file__).resolve().parent.parent))
        if proc.returncode != 0:
            return {"error": f"exit {proc.returncode}", "seconds": secs, "vram_mb": vram}
        (out / "result.json").write_text(proc.stdout, encoding="utf-8")
        return {"seconds": secs, "vram_mb": vram}

    @staticmethod
    def parse(out: Path) -> dict:
        r = json.loads((out / "result.json").read_text(encoding="utf-8"))
        text = " ".join(s["text"] for s in r["segments"])
        return {"speech_text": text, "speech_words": score.word_count(text), "language": r["language"], "languages": [r["language"]], "mixed": False}


def _mmss(text: str) -> float:
    parts = [float(p) for p in text.split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


class Mva(Tool):
    """mcp-video-analyzer's one-shot CLI with its default settings, Whisper fallback through whisper-ctranslate2."""

    def __init__(self, name, categories, bin_path, whisper_bin, model, work):
        super().__init__(name, categories)
        self.bin, self.whisper_bin, self.model, self.work = bin_path, whisper_bin, model, work

    def run(self, clip, out, category):
        env = {**os.environ, "MCP_CACHE_DIR": str(self.work / "mva-cache"), "WHISPER_MODEL": self.model}
        if self.whisper_bin:
            env |= {"WHISPER_BIN": self.whisper_bin, "WHISPER_DEVICE": "cuda"}
        proc, secs, vram = timed([self.bin, "analyze", str(clip), "--out", str(out / "frames"), "--force-refresh"], out / "stderr.log", env=env)
        if proc.returncode != 0:
            return {"error": f"exit {proc.returncode}", "seconds": secs, "vram_mb": vram}
        (out / "result.json").write_text(proc.stdout, encoding="utf-8")
        return {"seconds": secs, "vram_mb": vram}

    @staticmethod
    def parse(out: Path) -> dict:
        r = json.loads((out / "result.json").read_text(encoding="utf-8"))
        text = " ".join(t["text"] for t in r.get("transcript") or [])
        ocr = [(_mmss(o["time"]), _mmss(o["time"]), line) for o in r.get("ocrResults") or [] for line in o["text"].splitlines() if line.strip()]
        return {
            "speech_text": text,
            "speech_words": score.word_count(text),
            "frames": [{"t": _mmss(f["time"]), "path": f["filePath"]} for f in r.get("frames") or []],
            "ocr": ocr,
        }


class ClaudeVideo(Tool):
    """claude-video's local engine (frames only: its WhisperX install did not pass the OSV check, see README)."""

    def __init__(self, name, categories, checkout, work):
        super().__init__(name, categories)
        self.script, self.work = Path(checkout) / "skills/watch/scripts/watch.py", work

    def run(self, clip, out, category):
        home = self.work / "claude-video-home"  # its config and caches stay out of the real home
        home.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "HOME": str(home)}
        proc, secs, vram = timed([sys.executable, str(self.script), str(clip), "--engine", "local", "--no-whisper", "--out-dir", str(out)], out / "stderr.log", env=env)
        if proc.returncode != 0:
            return {"error": f"exit {proc.returncode}", "seconds": secs, "vram_mb": vram}
        (out / "report.md").write_text(proc.stdout, encoding="utf-8")
        return {"seconds": secs, "vram_mb": vram}

    @staticmethod
    def parse(out: Path) -> dict:
        text = (out / "report.md").read_text(encoding="utf-8")
        return {"frames": [{"t": _mmss(t), "path": p} for p, t in re.findall(r"`([^`]+\.jpg)` \(t=([\d:]+)", text)]}


PARSERS = {"watchreel": Watchreel.parse, "faster-whisper": FasterWhisper.parse, "mcp-video-analyzer": Mva.parse, "mcp-video-analyzer-tiny": Mva.parse, "claude-video": ClaudeVideo.parse}


def _git_head(path: str) -> str:
    proc = subprocess.run(["git", "-C", path, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() or "unknown"


def available(args) -> list[Tool]:
    work = Path(args.work).resolve()
    repo = str(Path(__file__).resolve().parent.parent)
    out: list[Tool] = [
        Watchreel("watchreel", {"no_speech", "language", "text", "fast_events", "reel"}, version=f"{version('watchreel')} ({_git_head(repo)})"),
        FasterWhisper("faster-whisper", SPEECH, version=f"{version('faster-whisper')}, large-v3, CUDA float16, beam 5, no VAD"),
    ]
    if args.mva_bin:
        mva_version = subprocess.run([args.mva_bin, "--version"], capture_output=True, text=True, check=False).stdout.strip() or "unknown"
        wct2 = ""
        if args.whisper_bin:
            wct2 = subprocess.run([args.whisper_bin, "--version"], capture_output=True, text=True, check=False).stdout.strip()
        for name, model, cats in (("mcp-video-analyzer", "large-v3", SPEECH | {"text", "fast_events"}), ("mcp-video-analyzer-tiny", "tiny", SPEECH)):
            t = Mva(name, cats, args.mva_bin, args.whisper_bin, model, work)
            t.version = f"{mva_version}, Whisper {model} " + (f"via {wct2} on CUDA" if wct2 else "via its default whisper CLI") + ("" if model == "large-v3" else " (its default model)")
            out.append(t)
    if args.claude_video:
        t = ClaudeVideo("claude-video", {"fast_events"}, args.claude_video, work)
        t.version = f"commit {_git_head(args.claude_video)}, local engine, default detail, transcription off"
        out.append(t)
    return out


def skipped(args) -> list[tuple[str, str]]:
    """What was not run and why, for the results page."""
    out = []
    if not args.mva_bin:
        out.append(("mcp-video-analyzer", "not installed here (pass --mva-bin)"))
    if not args.claude_video:
        out.append(("claude-video", "not installed here (pass --claude-video)"))
    out.append(("claude-video speech", "its local WhisperX installer pins torch 2.8.0 and transformers 4.57.6, which have open OSV advisories; not installed. The cloud options need GROQ_API_KEY or OPENAI_API_KEY: not run."))
    out.append(("claude-video Gemini engine, mcp-video-analyzer TwelveLabs / OpenAI", "need GEMINI_API_KEY / TWELVELABS_API_KEY / OPENAI_API_KEY: not run"))
    return out


def record_models(runners: list[Tool], outputs: dict) -> None:
    """Add the speech models watchreel ran with, as its reports say, to its version line ("large-v3 on cuda")."""
    for tool in runners:
        if tool.name != "watchreel":
            continue
        used = sorted({f"{o['model']} on {o['device']}" for case in outputs.values() if (o := case.get(tool.name)) and o.get("model")})
        if used:
            tool.version += ", " + ", ".join(used)


def run_all(runners: list[Tool], prepared: dict, work: Path, rescore: bool = False, log=print, text_runs: int = 1) -> dict:
    """{case_id: {tool: common-shape dict}}; raw outputs stay in <work>/runs/<tool>/<case>.

    With `text_runs` > 1 every tool reads each on-screen text clip that many
    times; runs after the first go to <case>.run2, <case>.run3... and are kept
    under "repeats" of the first run's dict.
    """
    outputs: dict[str, dict] = {}
    for case_id, p in prepared.items():
        category = p["case"]["category"]
        for tool in runners:
            if not tool.applies(category):
                continue
            for k in range(text_runs if category == "text" else 1):
                out = work / "runs" / tool.name / (case_id if k == 0 else f"{case_id}.run{k + 1}")
                meta_path = out / "meta.json"
                if not rescore:
                    if out.exists():
                        shutil.rmtree(out)
                    out.mkdir(parents=True)
                    log(f"run {tool.name} on {case_id}" + (f" (run {k + 1})" if k else ""))
                    meta = tool.run(p["clip"], out, category)
                    meta_path.write_text(json.dumps(meta), encoding="utf-8")
                if not meta_path.is_file():
                    continue
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not meta.get("error"):
                    try:
                        meta |= PARSERS[tool.name](out)
                    except Exception as exc:  # noqa: BLE001 - an output we cannot read is a failed run, not a crash of the benchmark
                        meta["error"] = f"unreadable output: {exc}"
                if k == 0:
                    outputs.setdefault(case_id, {})[tool.name] = meta
                elif tool.name in outputs.get(case_id, {}):
                    outputs[case_id][tool.name].setdefault("repeats", []).append(meta)
    return outputs
