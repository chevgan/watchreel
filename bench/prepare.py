"""Make every clip of bench/cases.json: generate the synthetic ones with FFmpeg and espeak-ng, download the openly licensed ones.

Each case ends up as ``<work>/clips/<id>.mp4`` plus ``<work>/clips/<id>.truth.json``
(the answer key: reference text, flash times, edit times...). Downloads are
cached in ``<work>/downloads`` and checked against the SHA-1 Wikimedia Commons
publishes, where there is one.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
import urllib.request
from pathlib import Path

USER_AGENT = "watchreel-bench/0.3 (https://github.com/chevgan/watchreel)"
FPS = 25
AUDIO_BG = "color=c=0x203040:s=640x360:r=25"
FLASH_COLOR = "0xFF00FF"
GAP_S = 0.6  # silence between FLEURS utterances
TRIM = "silenceremove=start_periods=1:start_threshold=-35dB"  # drop leading audio below -35 dB

SOURCES = {  # random sources have a fixed seed: two renders of a clip are the same frame for frame
    "mandelbrot": "mandelbrot=s={s}:r=25:maxiter=200",
    "mandelbrot2": "mandelbrot=s={s}:r=25:maxiter=200:start_x=-0.743643887037158704752191506114774:start_y=-0.131825904205311970493132056385139:start_scale=0.5",
    "life": "life=s={s}:r=25:mold=10:ratio=0.1:seed=1:death_color=#C83232:life_color=#00ff00",
    "cellauto": "cellauto=s={s}:r=25:rule=110:seed=1",
    "smptehdbars": "smptehdbars=s={s}:r=25",
    "rgbtestsrc": "rgbtestsrc=s={s}:r=25",
    "gradients": "gradients=s={s}:r=25:speed=0.02:c0=0x10243a:c1=0x1f4d3a:c2=0x3a2a10:c3=0x102a4d:nb_colors=4:seed=1",
    "orange": "color=c=0xE07020:s={s}:r=25,noise=alls=25:allf=t",
    "teal": "color=c=0x208080:s={s}:r=25,noise=alls=25:allf=t",
}
AUDIO_SOURCES = {
    "silence": "anullsrc=r=44100:cl=stereo",
    "room_tone": "anoisesrc=color=brown:amplitude=0.02:r=44100:seed=1",
    "pink_noise": "anoisesrc=color=pink:amplitude=0.4:r=44100:seed=1",
    # Four chords, two seconds each, over a noise hi-hat on every half second.
    "synth_music": "aevalsrc='(0.18*sin(2*PI*F*t)+0.12*sin(2*PI*F*1.26*t)+0.12*sin(2*PI*F*1.5*t))*(0.6+0.4*sin(2*PI*4*t))+0.25*(random(0)-0.5)*exp(-40*mod(t,0.5))"
    ":s=44100'".replace("F", "220*if(lt(mod(t,8),2),1,if(lt(mod(t,8),4),1.335,if(lt(mod(t,8),6),1.498,1.189)))"),
}


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {proc.stderr.strip()[-600:]}")


def ffmpeg(*args: str) -> None:
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args])


def font_file(name: str) -> str:
    return subprocess.run(["fc-match", "-f", "%{file}", name], capture_output=True, text=True, check=True).stdout


def wav_seconds(path: Path) -> float:
    proc = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(proc.stdout.strip())


def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def download(url: str, dest: Path, sha1: str | None = None) -> Path:
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha1()
    with _get(url) as resp, open(part, "wb") as out:
        while chunk := resp.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if sha1 and digest.hexdigest() != sha1:
        part.unlink()
        raise RuntimeError(f"{url}: SHA-1 {digest.hexdigest()} does not match the published {sha1}")
    part.rename(dest)
    return dest


def fleurs_audio(spec: dict, parts: list[str], cache: Path) -> list[Path]:
    """Stream each language's dev.tar.gz only as far as needed to find the wanted files."""
    paths = [cache / "fleurs" / p for p in parts]
    by_lang: dict[str, set[str]] = {}
    for p, path in zip(parts, paths):
        if not path.is_file():
            lang, name = p.split("/")
            by_lang.setdefault(lang, set()).add(name)
    for lang, names in by_lang.items():
        (cache / "fleurs" / lang).mkdir(parents=True, exist_ok=True)
        with _get(spec["audio"].format(lang=lang)) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1]
                if name in names:
                    (cache / "fleurs" / lang / name).write_bytes(tar.extractfile(member).read())
                    names.discard(name)
                    if not names:
                        break
        if names:
            raise RuntimeError(f"FLEURS {lang}: not found in dev.tar.gz: {sorted(names)}")
    return paths


def tts(text: str, voice: str, dest: Path) -> Path:
    run(["espeak-ng", "-v", voice, "-s", "150", "-w", str(dest), text])
    return dest


def text_file(dest: Path, text: str) -> str:
    dest.write_text(text, encoding="utf-8")
    return str(dest).replace(":", "\\:")


def _drawtext(tf: str, font: str, size: int, x: str, y: str, enable: str, extra: str = "") -> str:
    return f"drawtext=fontfile='{font}':textfile='{tf}':fontsize={size}:fontcolor=white:x={x}:y={y}:enable='{enable}'{extra}"


def make_audio(case: dict, out: Path, cache: Path, sources: dict) -> dict:
    m = case["make"]
    secs = m["seconds"]
    if m["kind"] == "audio":
        lavfi = AUDIO_SOURCES[m["audio"]]
        ffmpeg("-f", "lavfi", "-i", f"{AUDIO_BG}:d={secs}", "-f", "lavfi", "-t", str(secs), "-i", lavfi, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out))
    else:
        src = sources[m["source"]]
        media = download(src["url"], cache / Path(src["url"].split("?")[0]).name, src.get("sha1"))
        if m["kind"] == "audio_from":
            ffmpeg("-f", "lavfi", "-i", f"{AUDIO_BG}:d={secs}", "-ss", str(m["offset"]), "-t", str(secs), "-i", str(media), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out))
        else:
            ffmpeg("-ss", str(m["offset"]), "-t", str(secs), "-i", str(media), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out))
    return {}


def make_fleurs(case: dict, out: Path, cache: Path, sources: dict) -> dict:
    m = case["make"]
    # A part is "lang/file.wav", or {"file": ..., "until": s} for the first s seconds of it after trimming.
    parts = [p if isinstance(p, str) else p["file"] for p in m["parts"]]
    until = [None if isinstance(p, str) else p["until"] for p in m["parts"]]
    wavs = fleurs_audio(sources["fleurs"], parts, cache)
    gap = m.get("gap", GAP_S)
    # "trim": cut the silence FLEURS leaves around each sentence, so with "gap": 0 one voice
    # follows the other with no pause at all, as in an edited reel.
    trim = f",{TRIM},areverse,{TRIM},areverse" if m.get("trim") else ""
    inputs, labels = [], []
    for i, w in enumerate(wavs):
        inputs += ["-i", str(w)]
        cut = f",atrim=end={until[i]}" if until[i] else ""
        # Some FLEURS recordings are very quiet (three of the four English ones average -50 to -66 dBFS,
        # below what any video would be published at): every part is brought to the same loudness.
        labels.append(f"[{i}:a]loudnorm=I=-23:TP=-2,aresample=16000{trim}{cut},apad=pad_dur={gap}[a{i}]")
    graph = ";".join(labels) + ";" + "".join(f"[a{i}]" for i in range(len(wavs))) + f"concat=n={len(wavs)}:v=0:a=1[a]"
    total = sum(wav_seconds(w) + gap for w in wavs)
    ffmpeg(*inputs, "-f", "lavfi", "-i", f"{AUDIO_BG}:d={total:.2f}", "-filter_complex", graph, "-map", f"{len(wavs)}:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out))
    return dict(case["truth"])


def make_slides(case: dict, out: Path, tmp: Path) -> dict:
    m = case["make"]
    w, h = (int(v) for v in m["size"].split("x"))
    font, size, per = font_file(m["font"]), m["fontsize"], m["seconds_per_slide"]
    filters, refs = [], []
    for i, lines in enumerate(m["slides"]):
        a, b = i * per, (i + 1) * per
        step = size * 1.6
        top = h / 2 - step * len(lines) / 2
        for j, line in enumerate(lines):
            tf = text_file(tmp / f"slide{i}_{j}.txt", line)
            filters.append(_drawtext(tf, font, size, "(w-tw)/2", f"{top + j * step:.0f}", f"gte(t,{a})*lt(t,{b})"))
            refs.append(line)
    secs = per * len(m["slides"])
    ffmpeg("-f", "lavfi", "-t", str(secs), "-i", SOURCES["gradients"].format(s=f"{w}x{h}"), "-vf", ",".join(filters), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out))
    return {"lines": refs}


def make_word_captions(case: dict, out: Path, tmp: Path) -> dict:
    m = case["make"]
    w, h = (int(v) for v in m["size"].split("x"))
    font, size, n = font_file(m["font"]), m["fontsize"], m["words_per_caption"]
    # Each line is spoken in one go, at a natural pace; its word groups share the line's time by length,
    # the way auto-captions show two words at a time for a fraction of a second each.
    t, wavs, filters, inputs, shown = 0.3, [], [], [], []
    for li, line in enumerate(m["lines"]):
        wav = tts(line, m["voice"], tmp / f"line{li}.wav")
        wavs.append((t, wav))
        words = line.split()
        groups = [" ".join(words[gi : gi + n]) for gi in range(0, len(words), n)]
        span, chars = wav_seconds(wav), sum(len(g) for g in groups)
        for gi, group in enumerate(groups):
            start, t = t, t + span * len(group) / chars
            tf = text_file(tmp / f"cap{li}_{gi}.txt", group)
            filters.append(_drawtext(tf, font, size, "(w-tw)/2", "h*0.70", f"gte(t,{start:.3f})*lt(t,{t:.3f})", ":borderw=6:bordercolor=black"))
            shown.append({"start": round(start, 3), "end": round(t, 3), "text": group})
        t += 0.6
    secs = round(t + 0.5, 2)
    for i, (start, wav) in enumerate(wavs):
        inputs += ["-i", str(wav)]
    mix = ";".join(f"[{i + 1}:a]aresample=44100,adelay={int(start * 1000)}:all=1[d{i}]" for i, (start, _) in enumerate(wavs))
    mix += ";" + "".join(f"[d{i}]" for i in range(len(wavs))) + f"amix=inputs={len(wavs)}:normalize=0,apad,atrim=0:{secs}[a]"
    ffmpeg("-f", "lavfi", "-t", str(secs), "-i", SOURCES["gradients"].format(s=f"{w}x{h}"), *inputs, "-filter_complex", f"[0:v]{','.join(filters)}[v];{mix}",
           "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out))
    return {"lines": m["lines"], "captions": shown}


def make_flashes(case: dict, out: Path, tmp: Path) -> dict:
    m = case["make"]
    w, h = (int(v) for v in m["size"].split("x"))
    font = font_file("DejaVu Sans:bold")
    filters = []
    for i, f in enumerate(m["flashes"]):
        on = f"gte(t,{f['t']})*lt(t,{f['t'] + f['dur']:.3f})"
        tf = text_file(tmp / f"flash{i}.txt", f["text"])
        filters.append(f"drawbox=x=0:y=0:w=iw:h=ih:color={FLASH_COLOR}:t=fill:enable='{on}'")
        filters.append(_drawtext(tf, font, int(min(w, h) / 9), "(w-tw)/2", "(h-th)/2", on).replace("fontcolor=white", "fontcolor=black"))
    ffmpeg("-f", "lavfi", "-t", str(m["seconds"]), "-i", SOURCES[m["background"]].format(s=f"{w}x{h}"), "-vf", ",".join(filters), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), str(out))
    return {"flashes": m["flashes"], "fps": FPS}


def make_montage(case: dict, out: Path, tmp: Path) -> dict:
    m = case["make"]
    size = m["size"]
    inputs, graph, edits = [], [], []
    for i, shot in enumerate(m["shots"]):
        inputs += ["-f", "lavfi", "-t", str(shot["seconds"]), "-i", SOURCES[shot["src"]].format(s=size)]
        graph.append(f"[{i}:v]format=yuv420p,setsar=1,fps={FPS},settb=1/{FPS}[s{i}]")
    length, prev = m["shots"][0]["seconds"], "s0"
    for i, shot in enumerate(m["shots"][1:], 1):
        if shot["in"] == "cut":
            graph.append(f"[{prev}][s{i}]concat=n=2:v=1:a=0,settb=1/{FPS}[m{i}]")
            edits.append({"kind": "cut", "t": round(length, 3)})
            length += shot["seconds"]
        else:
            d = shot["dur"]
            graph.append(f"[{prev}][s{i}]xfade=transition=fade:duration={d}:offset={length - d:.3f}[m{i}]")
            edits.append({"kind": "dissolve", "start": round(length - d, 3), "end": round(length, 3)})
            length += shot["seconds"] - d
        prev = f"m{i}"
    font = font_file("DejaVu Sans:bold")
    over = [
        _drawtext(text_file(tmp / f"text{j}.txt", x["text"]), font, 48, "(w-tw)/2", "h*0.75", f"gte(t,{x['start']})*lt(t,{x['end']})", ":box=1:boxcolor=black@0.6:boxborderw=20")
        for j, x in enumerate(m.get("text", []))
    ]
    graph.append(f"[{prev}]{','.join(over) or 'null'}[v]")
    n = len(m["shots"])
    speech = m.get("speech", [])
    audio_in = ["-f", "lavfi", "-t", f"{length:.3f}", "-i", "anullsrc=r=44100:cl=mono"]
    for j, s in enumerate(speech):
        audio_in += ["-i", str(tts(s["text"], s["voice"], tmp / f"say{j}.wav"))]
    mix = [f"[{n + 1 + j}:a]aresample=44100,adelay={int(s['start'] * 1000)}:all=1[say{j}]" for j, s in enumerate(speech)]
    graph += mix + [f"[{n}:a]" + "".join(f"[say{j}]" for j in range(len(speech))) + f"amix=inputs={1 + len(speech)}:normalize=0:duration=first[a]"]
    ffmpeg(*inputs, *audio_in, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", f"{length:.3f}", str(out))
    return {**case["truth"], "edits": edits, "duration": round(length, 3)}


def prepare(manifest: dict, work: Path, only: set[str] | None = None, log=print) -> dict[str, dict]:
    clips, cache = work / "clips", work / "downloads"
    clips.mkdir(parents=True, exist_ok=True)
    prepared = {}
    for case in manifest["cases"]:
        if only and case["id"] not in only and case["category"] not in only:
            continue
        out, truth_path = clips / f"{case['id']}.mp4", clips / f"{case['id']}.truth.json"
        if not (out.is_file() and truth_path.is_file()):
            log(f"prepare {case['id']}")
            tmp = work / "tmp" / case["id"]
            tmp.mkdir(parents=True, exist_ok=True)
            kind = case["make"]["kind"]
            if kind in ("audio", "audio_from", "video_from"):
                truth = make_audio(case, out, cache, manifest["sources"])
            elif kind == "fleurs":
                truth = make_fleurs(case, out, cache, manifest["sources"])
            elif kind == "slides":
                truth = make_slides(case, out, tmp)
            elif kind == "word_captions":
                truth = make_word_captions(case, out, tmp)
            elif kind == "flashes":
                truth = make_flashes(case, out, tmp)
            else:
                truth = make_montage(case, out, tmp)
            truth_path.write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
        prepared[case["id"]] = {"case": case, "clip": out, "truth": json.loads(truth_path.read_text(encoding="utf-8"))}
    return prepared
