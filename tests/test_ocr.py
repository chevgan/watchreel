import shutil
import subprocess
from pathlib import Path

import pytest

from watchreel.ocr import (
    Line,
    choose_device,
    fix_glyphs,
    group_boxes,
    has_cjk,
    is_low_information,
    merge,
    merge_cjk,
)


def test_repeated_text_merges_into_one_span():
    obs = [
        (1.0, []),
        (3.0, [("Как я смотрю видео", 0.95)]),
        (5.0, [("Как я смотрю видео", 0.9)]),
        (7.0, [("Kак я смотрю вилео", 0.8)]),  # OCR noise on the same caption
        (9.0, [("Claude Code", 0.97)]),
    ]
    spans = merge(obs)
    assert [(s.start, s.end, s.text, s.frames) for s in spans] == [
        (3.0, 7.0, "Как я смотрю видео", 3),
        (9.0, 9.0, "Claude Code", 1),
    ]


@pytest.mark.parametrize(("before", "after"), [
    ("git apply --stat changes.patch", "git apply --check changes.patch"),
    ("git apply changes.patch", "git apply --check changes.patch"),
    ("uv run tool --mode=fast", "uv run tool --mode=full"),
])
def test_different_long_options_stay_in_separate_spans(before, after):
    frames = [(float(i), [(line, 0.99)]) for i, line in enumerate([before, before, after, after])]
    assert [(s.start, s.end, s.text) for s in merge(frames)] == [(0.0, 1.0, before), (2.0, 3.0, after)]


def test_misread_in_path_with_same_option_still_merges():
    obs = [(0.0, [("git apply --check changes.patch", 0.99)]), (1.0, [("git apply --check changes.patoh", 0.9)])]
    assert len(merge(obs)) == 1


@pytest.mark.parametrize("misread", [
    "$ git apply -check changes.patch",  # one dash lost
    "$ git apply —check changes.patch",  # an em dash for two hyphens
    "$ git apply —-check changes.patch",
    "$ git apply −-check changes.patch",  # a minus sign
    "$ git apply --cheok changes.patch",  # a wrong letter in the option
    "$ git apply check changes.patch",  # the dashes not read at all
])
def test_option_read_wrong_on_some_frames_stays_one_span(misread):
    # A line in a scrolling terminal: the recognizer reads its "--" differently from frame to frame.
    right = "$ git apply --check changes.patch"
    frames = [(float(i), [(line, 0.95)]) for i, line in enumerate([right, right, misread, right, misread, right])]
    assert [(s.start, s.end, s.text) for s in merge(frames)] == [(0.0, 5.0, right)]


@pytest.mark.parametrize(("first", "second"), [
    ("$ git apply -stat changes.patch", "$ git apply −check changes.patch"),  # small type: no "--" is read right
    ("$ git apply —stat changes.patch", "$ git apply —check changes.patch"),
    ("$ docker run -d nginx", "$ docker run -it nginx"),  # short options count too
])
def test_options_with_misread_dashes_still_tell_commands_apart(first, second):
    frames = [(float(i), [(line, 0.95)]) for i, line in enumerate([first, first, second, second])]
    assert [(s.start, s.end, s.text) for s in merge(frames)] == [(0.0, 1.0, first), (2.0, 3.0, second)]


def test_one_missed_frame_does_not_split_span():
    obs = [(0.0, [("SALE 50%", 0.9)]), (1.0, []), (2.0, [("SALE 50%", 0.9)])]
    assert [(s.start, s.end) for s in merge(obs)] == [(0.0, 2.0)]


def test_long_absence_starts_new_span():
    obs = [(0.0, [("SALE 50%", 0.9)]), (1.0, []), (2.0, []), (3.0, [("SALE 50%", 0.9)])]
    assert [(s.start, s.end) for s in merge(obs)] == [(0.0, 0.0), (3.0, 3.0)]


def test_watermark_and_changing_captions_tracked_separately():
    obs = [
        (0.0, [("@creator", 0.9), ("первая фраза", 0.9)]),
        (2.0, [("@creator", 0.9), ("вторая мысль тут", 0.9)]),
        (4.0, [("@creator", 0.9), ("третья", 0.9)]),
    ]
    spans = merge(obs)
    assert ("@creator", 0.0, 4.0) in [(s.text, s.start, s.end) for s in spans]
    assert len(spans) == 4


def test_low_score_and_single_chars_dropped():
    obs = [(0.0, [("x", 0.99), ("blurry", 0.3), ("ok text", 0.9)])]
    assert [s.text for s in merge(obs)] == ["ok text"]


def test_short_fragments_need_higher_score():
    obs = [(0.0, [("нЦ", 0.66), ("OS", 0.67), ("UK", 0.9), ("professor", 0.63)])]
    assert [s.text for s in merge(obs)] == ["UK", "professor"]


def test_misread_far_below_the_rest_is_dropped():
    # VOA short: a logo half off screen read as "NGLISH V" at 0.74 among captions at 0.97+.
    captions = ["Dogs need sleep.", "Why? What did you do?", "I beat him at pool,", "by a lot.", "Some people hate to lose.", "That's not going to help."]
    obs = [(float(t), [("VOA English in a Minute:", 0.98), (c, 0.97)]) for t, c in enumerate(captions)]
    obs[3][1].append(("NGLISH V", 0.74))
    texts = [s.text for s in merge(obs)]
    assert "NGLISH V" not in texts
    assert "VOA English in a Minute:" in texts and len(texts) == 7


def test_low_scores_kept_when_the_whole_video_reads_low():
    # Hard-to-read text throughout: no line stands out, nothing is dropped.
    words = ["autumn sale", "free shipping", "new arrivals", "last chance", "gift cards", "visit us"]
    obs = [(float(t), [(w, 0.7), ("handwritten title", 0.72)]) for t, w in enumerate(words)]
    assert len(merge(obs)) == 7


def test_few_lines_are_not_judged_against_each_other():
    obs = [(0.0, [("SALE 50%", 0.98), ("promo code", 0.97)]), (1.0, [("KEY 909", 0.7)])]
    assert [s.text for s in merge(obs)] == ["SALE 50%", "promo code", "KEY 909"]


@pytest.mark.parametrize(
    "text",
    [
        "00 00 00 00 50",
        "a4 5b 2b 2b b7 5b 27 2b 99 5a 2b 2b da 0b 21 2a",
        "E9 02 09 T9 22 29 19 22 02 02 E2 69 99 h5 12 02",
        "0 00 0000G00600 00 00-00 -00 00-00 00 00-00",
        "10 11 12 13 14 15 16 17",
        "2007",
        "19.7",
        "14:50",
        "Cp C6 Bc",
    ],
)
def test_low_information_lines(text):
    assert is_low_information(text)


@pytest.mark.parametrize(
    "text",
    [
        "Is the UK going",
        "11.27%",
        "44 млн $",
        "Posted on 05.12.2026",
        "GTX580",
        "def spam():",
        "be",
        "8 декабря 1986 · Нижний Новгород",
        "my_list = [1,2,3]",
    ],
)
def test_informative_lines_kept(text):
    assert not is_low_information(text)


@pytest.mark.parametrize(("text", "height", "dropped"), [
    ("4417", 0.11, False),  # flashed full screen
    ("7395", 0.07, False),  # on a vertical video
    ("19.99", 0.08, False),
    ("4417", 0.03, True),  # small: a counter, a page number
    ("14:50", 0.2, True),  # a timer, however large
    ("10 11 12 13 14", 0.08, True),  # a row of a calendar
    ("0x3F2A", 0.1, False),  # has letters: decided by the other rules
])
def test_bare_number_kept_only_when_large_and_alone(text, height, dropped):
    assert is_low_information(text, height) is dropped


def test_large_bare_number_survives_merging():
    obs = [(47.2, [Line("4417", 0.99, 0.5, 0.12), Line("12", 0.99, 0.95, 0.02)])]
    assert [s.text for s in merge(obs)] == ["4417"]


def test_cjk_pass_replaces_misreads_and_ignores_latin():
    def square(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    eslav = [(square(100, 300, 700, 360), "]—", 0.55), (square(100, 50, 400, 90), "Quarterly report", 0.99)]
    ch = [(square(90, 290, 710, 370), "我们一起去公园散步", 1.0), (square(100, 50, 400, 90), "Quarterly report", 0.98), (square(0, 0, 10, 10), "风", 0.4)]
    texts = [t for _, t, _ in merge_cjk(eslav, ch)]
    assert texts == ["Quarterly report", "我们一起去公园散步"]
    assert has_cjk("東京は日本の首都です") and has_cjk("한국어") and not has_cjk("Привет, world")


def test_hex_dump_dropped_before_merging():
    obs = [(0.0, [("00 00 00 00 ff ff 00 00 68 00", 0.9), ("Transparency", 0.95)])]
    assert [s.text for s in merge(obs)] == ["Transparency"]


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        ("OpenAl ·2015", "OpenAI ·2015"),
        ("коллегам в OpenAl", "коллегам в OpenAI"),
        ("1 mлн $", "1 млн $"),
        ("TechCrunch, anpeль 2025", "TechCrunch, апрель 2025"),
        ("@ilуаsut", "@ilyasut"),
        ("Al Gore", "Al Gore"),
        ("Илья Суцкевер", "Илья Суцкевер"),
        ("Claude Code", "Claude Code"),
        # Real lines from a Russian/English reel: look-alikes on both sides, or Latin
        # letters the recognizer put inside Russian words.
        ("Всеm пrивеt! Это Стрит Смарт", "Всем привет! Это Стрит Смарт"),
        ("Всеm пrивет!", "Всем привет!"),
        ("OH носитель языка", "ОН носитель языка"),
        ("Я - твой russkiй переvодчик", "Я - твой russkiй переводчик"),
        ("Я- твой rусский ререводчик", "Я- твой русский ререводчик"),
        ("МoHpo", "МoHpo"),  # one word alone: nothing to tell its script by
        # A Russian word of look-alikes inside English text stays Russian.
        ("Learn the word сам today", "Learn the word сам today"),
        ("Hello, my name is Олег. I am from Москва", "Hello, my name is Олег. I am from Москва"),
        ("Скидка на iPhone 15", "Скидка на iPhone 15"),
    ],
)
def test_fix_glyphs(raw, fixed):
    assert fix_glyphs(raw) == fixed


def test_boxes_on_one_row_join_into_a_line():
    # Word-by-word captions: each word is its own box on the same row.
    boxes = [
        ([[100, 500], [160, 500], [160, 540], [100, 540]], "Is", 0.9),
        ([[175, 502], [240, 502], [240, 541], [175, 541]], "the", 0.9),
        ([[255, 500], [300, 500], [300, 540], [255, 540]], "UK", 0.8),
        ([[100, 560], [200, 560], [200, 600], [100, 600]], "going", 0.9),
        ([[600, 500], [700, 500], [700, 540], [600, 540]], "LIVE", 0.9),  # far right: separate
    ]
    lines = group_boxes(boxes, width=720, height=1280)
    assert [ln.text for ln in lines] == ["Is the UK", "LIVE", "going"]
    assert lines[0].score == pytest.approx(0.867, abs=0.001)
    assert 0.39 < lines[0].y < 0.41


def test_a_line_keeps_its_left_and_right_edges():
    boxes = [
        ([[100, 500], [160, 500], [160, 540], [100, 540]], "Is", 0.9),
        ([[175, 502], [240, 502], [240, 541], [175, 541]], "the", 0.9),
        ([[255, 500], [300, 500], [300, 540], [255, 540]], "UK", 0.8),
    ]
    (line,) = group_boxes(boxes, width=720, height=1280)
    assert line.box() == pytest.approx((100 / 720, 500 / 1280, 300 / 720, 541 / 1280))
    assert Line("no size", 0.9, 0.5).box() is None


def test_a_span_has_the_mean_box_of_its_frames():
    obs = [
        (0.0, [Line("Top title", 0.95, 0.1, 0.04, 0.2, 0.8), Line("Bottom caption", 0.95, 0.8, 0.04, 0.1, 0.9)]),
        (1.0, [Line("Top title", 0.95, 0.12, 0.04, 0.22, 0.82)]),
        (2.0, [Line("Read without a frame size", 0.95)]),
    ]
    spans = {s.text: s.box for s in merge(obs)}
    assert spans == {"Top title": [0.21, 0.09, 0.81, 0.13], "Bottom caption": [0.1, 0.78, 0.9, 0.82], "Read without a frame size": None}


def test_a_joined_caption_has_the_box_around_its_fragments():
    obs = [
        (0.0, [Line("Well,", 0.9, 0.7, 0.04, 0.4, 0.5)]),
        (1.0, [Line("Well, maybe", 0.9, 0.7, 0.04, 0.35, 0.6)]),
        (2.0, [Line("maybe not just yet.", 0.9, 0.71, 0.04, 0.3, 0.7)]),
    ]
    (caption,) = merge(obs, speech=[(0.0, 3.0, "Well, maybe not just yet.")])
    assert caption.parts > 1 and caption.box == [0.3, 0.68, 0.7, 0.73]


def test_markdown_lists_lines_of_one_screen_top_to_bottom_then_left_to_right():
    from watchreel.report import Ocr, OcrSpan, Report, SourceInfo

    def span(text, box):
        return OcrSpan(start=1.0, end=3.0, text=text, confidence=0.9, frames=2, box=box)

    r = Report(source=SourceInfo(input="clip.mp4", kind="file"))
    r.ocr = Ocr(engine="x", items=[span("bottom", [0.1, 0.8, 0.9, 0.85]), span("right", [0.6, 0.1, 0.9, 0.15]), span("left", [0.1, 0.1, 0.4, 0.15])])
    assert "[0:01–0:03] left | right | bottom" in r.to_markdown()
    # Four labels on one row, their tops 0.01 apart (as read on a real reel): still left to right.
    r.ocr.items = [span(f"MEC{i}", [x, y, x + 0.08, y + 0.02]) for i, x, y in ((1, 0.15, 0.35), (2, 0.36, 0.34), (3, 0.55, 0.34), (4, 0.76, 0.35))]
    assert "[0:01–0:03] MEC1 | MEC2 | MEC3 | MEC4" in r.to_markdown()


def test_word_captions_matching_speech_join_into_lines():
    # One word group per frame, at the same height, while the speaker says them.
    obs = [
        (0.0, [Line("BBC WEATHER", 0.9, 0.05)]),
        (1.0, [Line("BBC WEATHER", 0.9, 0.05), Line("range of", 0.9, 0.7)]),
        (2.0, [Line("supercomputer", 0.9, 0.7)]),
        (3.0, [Line("output from", 0.9, 0.72)]),
        (4.0, [Line("various", 0.9, 0.7)]),
        (9.0, [Line("Met Office", 0.9, 0.7)]),
    ]
    speech = [(0.5, 5.0, "A range of supercomputer output from various agencies"), (8.5, 10.0, "like the Met Office")]
    spans = merge(obs, speech=speech)
    got = [(s.text, s.start, s.end, s.parts) for s in spans]
    assert ("range of supercomputer output from various", 1.0, 4.0, 4) in got
    assert ("BBC WEATHER", 0.0, 1.0, 1) in got
    assert ("Met Office", 9.0, 9.0, 1) in got  # too far from the previous words
    assert len(got) == 3


def test_overlay_text_not_in_speech_is_not_joined():
    obs = [
        (10.0, [Line("EN ALIG", 0.9, 0.5)]),
        (12.0, [Line("Илью играет Юра Борисов", 0.95, 0.5)]),
    ]
    speech = [(11.0, 14.0, "В январе про него выходит фильм, Илью играет Юра Борисов.")]
    assert [s.text for s in merge(obs, speech=speech)] == ["EN ALIG", "Илью играет Юра Борисов"]


def test_slide_read_aloud_is_not_joined():
    # Several lines on the same frames, all spoken: a list on a slide, not a caption.
    lines = ["Simple is better than complex.", "Complex is better than complicated.", "Flat is better than nested."]
    obs = [(40.0, [Line(t, 0.99, 0.4 + 0.05 * i) for i, t in enumerate(lines)]), (44.0, [Line(t, 0.99, 0.4 + 0.05 * i) for i, t in enumerate(lines)])]
    speech = [(39.0, 46.0, "simple is better than complex complex is better than complicated flat is better than nested")]
    assert sorted(s.text for s in merge(obs, speech=speech)) == sorted(lines)


def test_repeated_words_of_an_animated_caption_are_not_doubled():
    obs = [
        (0.0, [Line("Well,", 0.9, 0.7)]),
        (1.0, [Line("Well, maybe", 0.9, 0.7)]),
        (2.0, [Line("maybe not just yet.", 0.9, 0.7)]),
    ]
    speech = [(0.0, 3.0, "Well, maybe not just yet.")]
    assert [s.text for s in merge(obs, speech=speech)] == ["Well, maybe not just yet."]


def test_word_captions_seen_on_three_frames_each_still_join():
    # A short clip sampled every 0.4 s: each two-word group stays about 1 s and is read on 3 frames.
    groups = [(0.5, "Это самый"), (1.3, "простой способ"), (2.1, "выучить язык"), (3.7, "Сохрани это"), (4.5, "видео себе")]
    obs = [(round(0.1 + 0.4 * i, 2), []) for i in range(16)]
    for start, text in groups:
        for t, lines in obs:
            if start <= t < start + 1.0:
                lines.append(Line(text, 0.95, 0.72))
    speech = [(0.0, 3.0, "Это самый простой способ выучить язык."), (3.0, 6.0, "Сохрани это видео себе.")]
    assert [s.text for s in merge(obs, speech=speech)] == ["Это самый простой способ выучить язык Сохрани это видео себе"]


def test_ocr_device_choice():
    cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert choose_device("auto", cuda) == "cuda"
    assert choose_device("cuda", cuda) == "cuda"
    assert choose_device("cpu", cuda) == "cpu"
    assert choose_device("auto", ["CPUExecutionProvider"]) == "cpu"
    assert choose_device("cuda", ["CPUExecutionProvider"]) == "cpu"  # OCR never fails for lack of a GPU


def test_ocr_falls_back_to_cpu_when_cuda_breaks(monkeypatch):
    from watchreel import ocr
    from watchreel.report import Frame

    class FakeEngine:
        def __init__(self, device="auto", cjk=False):
            self.device = "cpu" if device == "cpu" else "cuda"

        def check_device(self):
            if self.device == "cuda":
                raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
            return self.device

        def read(self, path):
            return [Line("hello world", 0.9, 0.5)]

    monkeypatch.setattr(ocr, "Engine", FakeEngine)
    spans, used = ocr.read_frames([Frame(t=0.0, path="f.jpg", reason="start")], device="auto")
    assert used == "cpu" and [s.text for s in spans] == ["hello world"]


def _font() -> str | None:
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial Unicode.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(path).exists():
            return path
    if shutil.which("fc-match"):
        out = subprocess.run(["fc-match", "-f", "%{file}", "sans:lang=ru"], capture_output=True, text=True, check=False).stdout.strip()
        return out or None
    return None


def _has_drawtext() -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, check=False).stdout
    return " drawtext " in out


def _ocr_models_downloaded() -> bool:
    # The real OCR downloads its models on first use; tests must not need the network.
    from watchreel.ocr import _cache_dir

    return all((_cache_dir() / name).exists() for name in ("ch_PP-OCRv5_det_mobile.onnx", "eslav_PP-OCRv5_rec_mobile.onnx"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None or not _ocr_models_downloaded(), reason="needs ffmpeg and the OCR models already downloaded")
def test_text_at_the_top_and_the_bottom_has_its_place_on_the_frame(tmp_path):
    import json
    from importlib.resources import files

    import numpy as np

    from watchreel.native import quiet_objc_duplicates

    with quiet_objc_duplicates():
        import cv2

    from watchreel.frames import extract
    from watchreel.ocr import read_frames
    from watchreel.report import Frames, Ocr, Report, SourceInfo

    jsonschema = pytest.importorskip("jsonschema")
    # OpenCV's built-in font: no font file or drawtext needed. A vertical 360x640 frame.
    picture = np.zeros((640, 360, 3), dtype=np.uint8)
    cv2.putText(picture, "TOP TITLE", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    cv2.putText(picture, "BOTTOM LINE", (20, 560), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    cv2.imwrite(str(tmp_path / "text.png"), picture)
    video = tmp_path / "text.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(tmp_path / "text.png"), "-t", "2", "-r", "25", "-vf", "format=yuv420p", str(video)],
        check=True,
    )
    frames = extract(video, tmp_path / "frames", duration=2.0, max_frames=3)
    spans, _ = read_frames(frames, device="cpu")
    boxes = {s.text: s.box for s in spans}
    assert set(boxes) == {"TOP TITLE", "BOTTOM LINE"}
    top, bottom = boxes["TOP TITLE"], boxes["BOTTOM LINE"]
    assert top[3] < 0.2 and bottom[1] > 0.8  # the text sits about 60-90 px from the top and 530-560 px down
    assert all(0 <= v <= 1 for v in top + bottom) and top[0] < top[2] and bottom[0] < bottom[2]
    report = Report(source=SourceInfo(input=str(video), kind="file"), frames=Frames(dir=str(tmp_path / "frames"), items=frames), ocr=Ocr(engine="x", device="cpu", items=spans), tool={"name": "watchreel", "version": "test"}, generated_at="2026-12-10T00:00:00+00:00")
    schema = json.loads(files("watchreel").joinpath("schema/report.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(json.loads(report.to_json()), schema)


@pytest.mark.skipif(not _has_drawtext() or _font() is None, reason="needs ffmpeg with drawtext and a Cyrillic font")
def test_cyrillic_and_latin_on_screen_text(tmp_path):
    from watchreel.frames import extract
    from watchreel.ocr import read_frames

    (tmp_path / "a.txt").write_text("Привет, мир!", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Claude Code", encoding="utf-8")
    font = _font()
    draw = "drawtext=fontfile='{f}':textfile='{t}':fontcolor=white:fontsize=72:x=(w-tw)/2:y=(h-th)/2"
    video = tmp_path / "text.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:d=4:r=25",
            "-f", "lavfi", "-i", "color=c=navy:s=1280x720:d=4:r=25",
            "-filter_complex",
            f"[0]{draw.format(f=font, t=tmp_path / 'a.txt')}[a];[1]{draw.format(f=font, t=tmp_path / 'b.txt')}[b];[a][b]concat=n=2:v=1,format=yuv420p",
            str(video),
        ],
        check=True,
    )
    frames = extract(video, tmp_path / "frames", duration=8.0, max_frames=8)
    spans, device = read_frames(frames)
    assert device in ("cuda", "cpu")
    texts = {s.text: s for s in spans}
    assert "Привет, мир!" in texts and "Claude Code" in texts
    assert texts["Привет, мир!"].start < 1.0 and 3.0 <= texts["Привет, мир!"].end < 4.0
    assert texts["Claude Code"].start >= 4.0
