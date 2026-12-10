from itertools import pairwise
from typing import ClassVar

import pytest

from watchreel.errors import (
    DownloadFailed,
    MissingDependency,
    NeedsCookies,
    SourceNotFound,
)
from watchreel.report import AudioRegion
from watchreel.segments import RawSegment
from watchreel.source import (
    FORMAT,
    FORMAT_SORT,
    explain_download_error,
    is_url,
    metadata_from_info,
    platform_of,
    run_key,
    slug_for,
)
from watchreel.speech import (
    DEFAULT_MODELS,
    default_model,
    fill_holes,
    is_light,
    language_runs,
    phrase_pieces,
    resolve_device,
    split_at_switches,
    summarize_languages,
)


def test_is_url_and_slug():
    assert is_url("https://www.instagram.com/reel/DfeCnF1O6U_/")
    assert not is_url("/tmp/video.mp4") and not is_url("C:\\video.mp4")
    assert slug_for("https://www.instagram.com/reel/DfeCnF1O6U_/") == "instagram_com_reel_DfeCnF1O6U_"
    assert slug_for("https://youtu.be/abc?t=5") == "youtu_be_abc_t_5"
    assert slug_for("/x/y/My clip.mp4") == "My_clip"


def test_run_key_tells_apart_files_with_the_same_name(tmp_path, monkeypatch):
    # Two different reel.mp4 must not share a default output folder.
    a, b = run_key("/one/reel.mp4"), run_key("/two/reel.mp4")
    assert a != b and a.startswith("reel-") and b.startswith("reel-")
    # The key follows the file, not how its path was spelled.
    monkeypatch.chdir(tmp_path)
    assert run_key("reel.mp4") == run_key(str(tmp_path / "reel.mp4"))
    assert run_key("https://youtu.be/abc") != run_key("https://youtu.be/abd")
    assert run_key("https://youtu.be/abc").startswith("youtu_be_abc-")


def test_instagram_login_wall_asks_for_cookies():
    msg = "ERROR: [Instagram] DfeCnF1O6U_: Requested content is not available, rate-limit reached or login required. Use --cookies, --cookies-from-browser"
    err = explain_download_error(msg, cookies_given=False)
    assert isinstance(err, NeedsCookies) and err.exit_code == 4
    assert str(err).startswith("this post needs cookies: pass --cookies FILE")


def test_rejected_cookies_are_reported_as_such():
    err = explain_download_error("ERROR: [twitter] 1: NSFW tweet requires authentication", cookies_given=True)
    assert isinstance(err, NeedsCookies) and "not accepted" in str(err)


def test_other_download_errors():
    assert isinstance(explain_download_error("ERROR: Unsupported URL: https://example.com", False), SourceNotFound)
    err = explain_download_error("ERROR: [youtube] x: Video unavailable. This video has been removed", False)
    assert isinstance(err, DownloadFailed) and err.exit_code == 5


def test_photo_post_says_there_is_no_video():
    msg = (
        "ERROR: [TikTok] 7715596235788307725: No video formats found!; please report this issue on  "
        "https://github.com/yt-dlp/yt-dlp/issues?q= , filling out the appropriate issue template. "
        "Confirm you are on the latest version using  yt-dlp -U"
    )
    err = explain_download_error(msg, cookies_given=False)
    assert isinstance(err, DownloadFailed) and err.exit_code == 5
    assert str(err).startswith("the post has no video to download")
    assert "report this issue" not in str(err) and "yt-dlp -U" not in str(err)


def test_metadata_mapping():
    info = {
        "extractor_key": "Youtube", "webpage_url": "https://www.youtube.com/watch?v=x", "id": "x",
        "title": "T", "uploader": "U", "channel": "C", "duration": 61.5, "upload_date": "20261201",
        "view_count": 10, "like_count": 2, "width": 1920, "height": 1080, "fps": 30,
    }
    m = metadata_from_info(info)
    assert (m.platform, m.upload_date, m.view_count, m.like_count, m.channel) == ("youtube", "2026-12-01", 10, 2, "C")
    assert platform_of({"extractor_key": "Twitter"}) == "x"
    assert platform_of({"extractor_key": "TikTok"}) == "tiktok"
    assert platform_of({"extractor_key": "Generic", "webpage_url": "https://www.example.org/a.mp4"}) == "example.org"
    assert metadata_from_info({"timestamp": 0}).upload_date == "1970-01-01"


def test_device_choice():
    assert resolve_device("auto", cuda_count=1, mps=False) == "cuda"
    assert resolve_device("auto", cuda_count=0, mps=False) == "cpu"
    assert resolve_device("auto", cuda_count=0, mps=True) == "mps"
    assert resolve_device("auto", cuda_count=1, mps=True) == "cuda"
    assert resolve_device("cpu", cuda_count=2, mps=True) == "cpu"
    assert resolve_device("mps", cuda_count=0, mps=True) == "mps"
    with pytest.raises(MissingDependency):
        resolve_device("mps", cuda_count=0, mps=False)
    with pytest.raises(MissingDependency):
        resolve_device("cuda", cuda_count=0)


def test_the_package_requires_a_ctranslate2_with_the_metal_backend():
    # CTranslate2 before 4.9 has no MPS backend: mps_available() is False and an Apple Silicon Mac uses the CPU.
    from importlib.metadata import requires

    assert "ctranslate2>=4.9" in requires("watchreel")


def test_watchreel_model_overrides_the_default_model(monkeypatch):
    monkeypatch.delenv("WATCHREEL_MODEL", raising=False)
    assert [default_model(d) for d in ("cuda", "mps", "cpu")] == ["large-v3", "large-v3-turbo", "large-v3-turbo"]
    monkeypatch.setenv("WATCHREEL_MODEL", "medium")
    assert [default_model(d) for d in DEFAULT_MODELS] == ["medium"] * len(DEFAULT_MODELS)
    monkeypatch.setenv("WATCHREEL_MODEL", "  ")
    assert default_model("cuda") == "large-v3"


def test_a_model_is_a_name_a_folder_or_a_repo_id(monkeypatch, tmp_path):
    from watchreel.errors import BadArguments
    from watchreel.speech import check_model

    monkeypatch.delenv("WATCHREEL_MODEL", raising=False)
    for good in (None, "small", "turbo", "large-v3-turbo", "distil-large-v3", str(tmp_path), "Systran/faster-whisper-small"):
        check_model(good)
    for bad in ("foo", "whisper-large-v3", "./models/foo", "a/b/c"):
        with pytest.raises(BadArguments, match=f"speech model '{bad}' is not a faster-whisper model name") as exc:
            check_model(bad)
        assert exc.value.exit_code == 2 and "WATCHREEL_MODEL" not in str(exc.value)
    # The environment variable is named, so the user knows where the name comes from.
    monkeypatch.setenv("WATCHREEL_MODEL", "foo")
    with pytest.raises(BadArguments, match=r"'foo' \(set in WATCHREEL_MODEL\)"):
        check_model(None)
    check_model("small")  # a model passed in wins over the variable


def test_a_repo_id_hugging_face_does_not_have_is_a_bad_argument(monkeypatch):
    import faster_whisper
    import numpy as np
    from huggingface_hub.utils import RepositoryNotFoundError

    from watchreel import speech
    from watchreel.errors import BadArguments

    def missing(name, **kw):
        exc = RepositoryNotFoundError.__new__(RepositoryNotFoundError)  # without the HTTP response it is made from
        Exception.__init__(exc, "Repository Not Found")
        raise exc

    monkeypatch.setattr(faster_whisper, "WhisperModel", missing)
    with pytest.raises(BadArguments, match="'someone/no-such-model' is not on Hugging Face"):
        speech._transcribe(np.zeros(16000, dtype=np.float32), [], "someone/no-such-model", "cpu")


def test_light_models():
    assert is_light("small") and is_light("base.en") and is_light("tiny")
    assert not is_light("large-v3-turbo") and not is_light("large-v3") and not is_light("medium")



@pytest.mark.parametrize(
    ("device", "error", "asked", "falls_back", "cpu_model"),
    [
        ("mps", "Metal command buffer failed", None, True, "large-v3-turbo"),
        ("mps", "MPS backend out of memory", "large-v3", True, "large-v3"),
        # A broken model file is not the GPU's fault: no CPU retry, no second download.
        ("mps", "Unable to open file 'model.bin' in model '/cache/large-v3-turbo'", None, False, None),
        # "mps" inside another word is not about the GPU.
        ("mps", "word_timestamps requires a list", None, False, None),
        ("mps", "Unable to open file 'model.bin' in model '/Users/lamps/large-v3-turbo'", None, False, None),
        ("cuda", "CUDA failed with error out of memory", None, True, "large-v3-turbo"),
        # On CUDA an error that is not about the GPU is a real error, not a reason to retry.
        ("cuda", "unsupported audio", None, False, None),
        ("cpu", "anything", None, False, None),
    ],
)
def test_a_gpu_failure_runs_speech_again_on_the_cpu(monkeypatch, device, error, asked, falls_back, cpu_model):
    from watchreel import speech

    monkeypatch.delenv("WATCHREEL_MODEL", raising=False)
    calls = []

    def fake(samples, timeline, model_name, dev):
        calls.append((model_name, dev))
        if dev != "cpu" or not falls_back:
            raise RuntimeError(error)
        return speech.Result(segments=[], language="ru", model=model_name, device=dev)

    monkeypatch.setattr(speech, "_transcribe", fake)
    warnings = []
    if not falls_back:
        with pytest.raises(RuntimeError):
            speech.transcribe(None, [], asked, device, warnings)
        assert len(calls) == 1 and warnings == []
        return
    result = speech.transcribe(None, [], asked, device, warnings)
    assert calls[-1] == (cpu_model, "cpu") and result.device == "cpu" and result.model == cpu_model
    assert len(warnings) == 1 and error in warnings[0]
    assert warnings[0].startswith(speech.GPU_NAMES[device] + " failed") and warnings[0].endswith(f"fell back to CPU with model {cpu_model}; --device cpu (MCP: device=\"cpu\") skips the GPU")


def test_an_mps_value_error_and_watchreel_model_on_the_fallback(monkeypatch):
    from watchreel import speech

    monkeypatch.setenv("WATCHREEL_MODEL", "medium")
    calls = []

    def fake(samples, timeline, model_name, dev):
        calls.append((model_name, dev))
        if dev == "mps":
            raise ValueError("MPS gather received invalid indices")
        return speech.Result(model=model_name, device=dev)

    monkeypatch.setattr(speech, "_transcribe", fake)
    warnings = []
    assert speech.transcribe(None, [], None, "mps", warnings).device == "cpu"
    assert calls == [("medium", "mps"), ("medium", "cpu")]

def test_language_summary():
    langs, mixed = summarize_languages([("ru", 0.99), ("ru", 0.97), ("en", 0.9), ("ru", 0.98)])
    assert langs[0].code == "ru" and mixed is True
    langs, mixed = summarize_languages([("ru", 0.99), ("ru", 0.97), ("ru", 0.9), ("ru", 0.8), ("ru", 0.9), ("en", 0.5)])
    assert mixed is False
    assert summarize_languages([]) == ([], False)
    assert summarize_languages([("es", 0.9)])[1] is False


def test_language_summary_of_phrases_weighs_length():
    # A 30 s clip, Russian and English sentence by sentence: weights are probability x seconds.
    langs, mixed = summarize_languages([("ru", 8.7), ("en", 2.8), ("en", 1.4), ("ru", 3.8), ("en", 2.3)])
    assert [x.code for x in langs] == ["ru", "en"] and mixed is True
    # One English term in a Russian reel is not a language switch.
    langs, mixed = summarize_languages([("ru", 8.4), ("ru", 10.9), ("en", 1.2), ("ru", 9.5)])
    assert mixed is False and langs[0].code == "ru"


def test_language_runs_cover_the_audio_and_keep_unsure_phrases_with_a_neighbour():
    phrases = [(100, 900, "ru"), (1000, 1100, None), (1300, 1500, "en"), (1600, 1700, "en"), (2000, 2600, "ru"), (2700, 2800, "uk")]
    runs = language_runs(phrases, 3000, {"ru", "en"})
    assert runs == [(0, 1200, "ru"), (1200, 1850, "en"), (1850, 3000, "ru")]
    # Leading unsure phrases belong to the first run, which starts at 0.
    assert language_runs([(0, 50, None), (100, 200, "es")], 300, {"es"}) == [(0, 300, "es")]
    assert language_runs([(0, 50, None)], 300, {"es"}) == []


def test_phrases_are_cut_into_pieces_of_about_two_seconds():
    sr = 16000
    # 14.3 s of speech without a pause: seven pieces of about 2 s that cover it exactly.
    pieces = phrase_pieces([(0, int(14.3 * sr))])
    assert len(pieces) == 7 and pieces[0][0] == 0 and pieces[-1][1] == int(14.3 * sr)
    assert all(b == c for (_, b), (c, _) in pairwise(pieces))
    assert all(1.9 * sr < b - a < 2.1 * sr for a, b in pieces)
    # Short phrases stay whole; pieces never get shorter than 2/3 of the size.
    assert phrase_pieces([(0, int(2.9 * sr)), (5 * sr, int(5.5 * sr))]) == [(0, int(2.9 * sr)), (5 * sr, int(5.5 * sr))]
    assert phrase_pieces([(0, int(3.1 * sr))]) == [(0, int(1.55 * sr)), (int(1.55 * sr), int(3.1 * sr))]


def test_short_phrases_are_joined_to_tell_their_language():
    sr = 16000
    # "You type," "are you an idiot?" "They get," then a long sentence: 0.7, 1.0 and 0.6 s with short pauses.
    phrases = [(0, int(0.7 * sr)), (int(0.7 * sr), int(1.7 * sr)), (int(1.9 * sr), int(2.5 * sr)), (int(2.6 * sr), int(4.5 * sr))]
    assert phrase_pieces(phrases) == [(0, int(1.7 * sr)), (int(1.9 * sr), int(4.5 * sr))]
    # Not across a pause of a second or more.
    assert phrase_pieces([(0, int(0.7 * sr)), (int(2.0 * sr), int(4.0 * sr))]) == [(0, int(0.7 * sr)), (int(2.0 * sr), int(4.0 * sr))]


def test_language_switch_is_placed_inside_the_piece_that_holds_it():
    # Russian until 26.0 s, English after; the piece 25.4-27.1 holds both and was named ru.
    truth = lambda a, b: "ru" if b <= 260 else "en" if a >= 260 else None  # times in 0.1 s
    pieces = [(227, 254, "ru"), (254, 271, "ru"), (272, 289, "en"), (291, 317, "en")]
    assert split_at_switches(pieces, truth) == [(227, 254, "ru"), (254, 262, "ru"), (262, 271, "en"), (272, 289, "en"), (291, 317, "en")]
    # English until 17.0 s; the piece 16.2-17.8 holds both and was named ru: its first half is English.
    truth = lambda a, b: "en" if b <= 170 else "ru" if a >= 170 else None
    pieces = [(145, 162, "en"), (162, 178, "ru"), (178, 226, "ru")]
    assert split_at_switches(pieces, truth) == [(145, 162, "en"), (162, 170, "en"), (170, 178, "ru"), (178, 226, "ru")]
    # A switch right at the edge of two pieces stays where it is; unsure pieces are skipped.
    truth = lambda a, b: "ru" if b <= 89 else "en" if a >= 89 else None
    pieces = [(74, 89, "ru"), (89, 95, None), (95, 108, "en")]
    assert split_at_switches(pieces, truth) == pieces


class FakeModel:
    """Whisper stand-in: English is the likelier of ru/en everywhere; says `text` for a stretch."""

    def __init__(self, text):
        self.text, self.calls = text, []

    def detect_language(self, audio):
        return "de", 0.4, [("de", 0.4), ("en", 0.35), ("ru", 0.1)]

    def transcribe(self, audio, **kw):
        from types import SimpleNamespace

        self.calls.append((len(audio) / 16000, kw["language"]))
        segs = [SimpleNamespace(start=0.0, end=len(audio) / 16000, text=self.text, avg_logprob=-0.5, no_speech_prob=0.1, compression_ratio=1.0, words=None)] if self.text else []
        return iter(segs), None


def test_speech_in_the_other_language_left_without_text_is_transcribed_on_its_own():
    import numpy as np

    samples = np.zeros(20 * 16000, dtype=np.float32)
    timeline = [AudioRegion(0, 13.5, "speech", 0.84), AudioRegion(13.5, 14.5, "music", 0.6), AudioRegion(14.5, 20, "speech", 0.9)]
    # o1TNt71Bk8M: the Russian run held "No worries." (12.24-13.76 s) and Whisper skipped it.
    raw = [RawSegment(9.74, 12.24, " Не беспокойся об этом."), RawSegment(14.24, 16.94, " Никаких беспокойств.")]
    phrases = [(9.7, 12.2), (12.24, 13.76), (14.2, 17.0), (17.0, 17.4)]
    model = FakeModel(" No worries.")
    out = fill_holes(model, samples, raw, phrases, timeline, [(0.0, 9.7, "en"), (9.7, 20.0, "ru")])
    assert [(round(s.start, 2), round(s.end, 2), s.text) for s in out] == [
        (9.74, 12.24, " Не беспокойся об этом."),
        (12.24, 13.76, " No worries."),
        (14.24, 16.94, " Никаких беспокойств."),
    ]
    # Told between the clip's own languages only; the 0.4 s tail past the last segment is too short to tell.
    assert model.calls == [(1.52, "en")]
    # When the stretch gives no text either, nothing is added (it is marked later).
    assert fill_holes(FakeModel(""), samples, raw, phrases, timeline, [(0.0, 9.7, "en"), (9.7, 20.0, "ru")]) == raw


class FakeWordModel(FakeModel):
    """Whisper stand-in with word times: says the words of `segments` (start, end, text; seconds into the decoded audio) that end inside it."""

    def __init__(self, *segments):
        super().__init__("")
        self.segments = segments

    def transcribe(self, audio, **kw):
        from types import SimpleNamespace

        n = round(len(audio) / 16000, 2)
        self.calls.append((n, kw["language"]))
        out = []
        for seg in self.segments:
            ws = [SimpleNamespace(start=a, end=b, word=t, probability=0.9) for a, b, t in seg if b <= n]
            if ws:
                text = "".join(w.word for w in ws)
                out.append(SimpleNamespace(start=ws[0].start, end=ws[-1].end, text=text, avg_logprob=-0.3, no_speech_prob=0.05, compression_ratio=1.0, words=ws))
        return iter(out), None


def test_a_hole_runs_on_over_the_stretched_first_word_of_the_next_segment():
    import numpy as np

    samples = np.zeros(20 * 16000, dtype=np.float32)
    timeline = [AudioRegion(0, 10, "speech", 0.9)]
    # The benchmark's mixed_ru_en_inserts on large-v3: word times start «Испанцы» at 4.74 s,
    # over the end of the English insert ("sense" is 4.70-4.90 s; the word itself starts
    # about 5.06 s). Cut at 4.74 s the insert came back as "you that didn't seem to make".
    raw = [
        RawSegment(0.0, 3.62, " Результаты размещены на сайте.", words=[(0.0, 0.52, " Результаты", 1.0), (3.2, 3.62, " сайте.", 1.0)]),
        RawSegment(4.74, 8.44, " Испанцы начали период.", words=[(4.74, 5.58, " Испанцы", 0.98), (5.58, 6.06, " начали", 1.0), (6.06, 8.44, " период.", 1.0)]),
    ]
    insert = [(0.1, 0.36, " That"), (0.36, 0.7, " didn't"), (0.7, 0.82, " seem"), (0.82, 0.94, " to"), (0.94, 1.08, " make"), (1.08, 1.28, " sense."), (1.44, 1.62, " Ис")]
    model = FakeWordModel(insert)
    out = fill_holes(model, samples, raw, [(0.0, 9.0)], timeline, [(0.0, 8.48, "ru"), (8.48, 10.0, "en")])
    # Decoded up to 0.5 s into the next segment's first word; a word that ends more than 0.3 s
    # past the hole ("Ис", 5.06-5.24 s, past 5.04 s) is the next segment's.
    assert model.calls == [(1.62, "en")]
    assert [(round(s.start, 2), round(s.end, 2), s.text) for s in out] == [
        (0.0, 3.62, " Результаты размещены на сайте."),
        (3.72, 4.9, " That didn't seem to make sense."),
        (4.9, 8.44, " Испанцы начали период."),
    ]
    # The next segment now starts where the insert ends, and so does its first word.
    assert out[2].words[0] == (4.9, 5.58, " Испанцы", 0.98)
    # With large-v3-turbo "sense" came out at 4.78-4.98 s, after the hole's end and 0.24 s past it.
    mac = [(0.1, 0.48, " That"), (0.48, 0.74, " didn't"), (0.74, 0.86, " seem"), (0.86, 1.0, " to"), (1.0, 1.16, " make"), (1.16, 1.36, " sense.")]
    out = fill_holes(FakeWordModel(mac), samples, raw, [(0.0, 9.0)], timeline, [(0.0, 8.48, "ru"), (8.48, 10.0, "en")])
    assert out[1].text == " That didn't seem to make sense." and round(out[2].start, 2) == 4.98
    # A hole before a segment without word times is not extended.
    raw[1].words = None
    model = FakeWordModel(insert)
    fill_holes(model, samples, raw, [(0.0, 9.0)], timeline, [(0.0, 8.48, "ru"), (8.48, 10.0, "en")])
    assert model.calls == [(1.12, "en")]


def test_a_first_word_in_its_place_is_not_taken_into_the_hole_before_it():
    import numpy as np

    samples = np.zeros(10 * 16000, dtype=np.float32)
    timeline = [AudioRegion(0, 10, "speech", 0.9)]

    def fill(model, first, word, rest=" мир.", start=3.0):
        # A hole from `start` to 4.0 s, then a segment whose first word is `word` (start, end).
        raw = [RawSegment(0.0, start, " Start.", words=[(0.0, start, " Start.", 1.0)]), RawSegment(word[0], 6.0, first + rest, words=[(*word, first, 1.0), (word[1], 6.0, rest, 1.0)])]
        out = fill_holes(model, samples, raw, [(0.0, 6.0)], timeline, [(0.0, 4.0, "en"), (4.0, 10.0, "ru")])
        return [(round(s.start, 2), round(s.end, 2), s.text) for s in out]

    hello = [(0.1, 0.5, " Hello"), (0.5, 0.8, " there.")]
    # «Приветствую» is where it is (4.0-4.8 s); decoded in English its start comes back as
    # "Privet" over 3.92-4.40 s. It ends more than 0.3 s past the hole, so it is not the hole's.
    model = FakeWordModel([*hello, (0.92, 1.4, " Privet")])
    assert fill(model, " Приветствую", (4.0, 4.8)) == [(0.0, 3.0, " Start."), (3.1, 3.8, " Hello there."), (4.0, 6.0, " Приветствую мир.")]
    assert model.calls == [(1.5, "en")]
    # Neither is a fragment that starts after the hole, next to a long first word in its place.
    assert fill(FakeWordModel([*hello, (1.05, 1.45, " New")]), " Ну-у-у", (4.0, 5.2))[1:] == [(3.1, 3.8, " Hello there."), (4.0, 6.0, " Ну-у-у мир.")]
    # The hole's own last word, aligned past that, is cut at the hole's end, as without the run-on.
    assert fill(FakeWordModel([(0.1, 0.5, " Hello"), (0.5, 1.4, " there.")]), " Приветствую", (4.0, 4.8))[1:] == [(3.1, 4.0, " Hello there."), (4.0, 6.0, " Приветствую мир.")]
    # Not when its start takes in the pause before it, with most of it past the hole.
    assert fill(FakeWordModel([*hello, (0.8, 1.5, " Privet")]), " Приветствую", (4.0, 4.8))[1:] == [(3.1, 3.8, " Hello there."), (4.0, 6.0, " Приветствую мир.")]
    # A first word under 0.6 s is not run over: «И» (0.08 s) would be decoded again in the hole.
    model = FakeWordModel([(0.1, 0.4, " Смотрите"), (0.4, 0.7, " на"), (0.7, 1.0, " сайте."), (1.0, 1.08, " и")])
    assert fill(model, " И", (4.0, 4.08), " дальше.")[1:] == [(3.1, 4.0, " Смотрите на сайте."), (4.0, 6.0, " И дальше.")]
    assert model.calls == [(1.0, "en")]
    # A last word that the next one starts with is dropped only when it starts at the hole's end:
    # "can" before «Canada» and «да» before «Давай» are words of their own.
    assert fill(FakeWordModel([(0.1, 0.4, " Yes"), (0.4, 0.6, " we"), (0.6, 0.95, " can")]), " Canada", (4.0, 4.7))[1][2] == " Yes we can"
    assert fill(FakeWordModel([(0.1, 0.4, " Он"), (0.4, 0.9, " сказал"), (0.9, 1.15, " да.")]), " Давай", (4.0, 4.7))[1][2] == " Он сказал да."
    out = fill(FakeWordModel([(0.1, 0.4, " Yes"), (0.4, 0.6, " we"), (0.6, 0.95, " can"), (0.98, 1.15, " Ca")]), " Canada", (4.0, 4.7))
    assert out[1][2] == " Yes we can" and out[2][0] == 4.0
    # A first word with no length is not run over; the hole is cut where it was (2.0 + 0.78 > 2.78 in floats).
    model = FakeWordModel([(0.1, 0.5, " Hello"), (0.5, 0.78, " there.")])
    raw = [RawSegment(0.0, 2.0, " Start.", words=[(0.0, 2.0, " Start.", 1.0)]), RawSegment(2.78, 6.0, " Ну мир.", words=[(2.78, 2.78, " Ну", 0.1), (2.78, 6.0, " мир.", 1.0)])]
    out = fill_holes(model, samples, raw, [(0.0, 6.0)], timeline, [(0.0, 2.0, "en"), (2.0, 10.0, "ru")])
    assert out[1].text == " Hello there." and model.calls == [(0.78, "en")]


def test_a_short_hole_in_the_run_s_own_language_is_left_alone():
    import numpy as np

    samples = np.zeros(20 * 16000, dtype=np.float32)
    timeline = [AudioRegion(0, 10, "speech", 0.9)]
    # chunks_4_5s: the switch to English was placed at 5.3 s, so the Russian run swallowed
    # "I watched Durov's" (4.52-5.21 s): 0.69 s, English in a Russian run, decoded alone.
    raw = [RawSegment(2.24, 4.52, " Рождается мальчик."), RawSegment(5.21, 8.67, " whole keynote.")]
    model = FakeModel(" I watched Durov's")
    out = fill_holes(model, samples, raw, [(2.2, 5.21), (5.21, 9.0)], timeline, [(0.0, 5.3, "ru"), (5.3, 10.0, "en")])
    assert [s.text for s in out] == [" Рождается мальчик.", " I watched Durov's", " whole keynote."]
    # The same 0.69 s at the end of an English sentence is a timestamp that ends early, not lost speech.
    model = FakeModel(" keynote.")
    out = fill_holes(model, samples, raw, [(2.2, 4.4), (5.21, 9.36)], timeline, [(0.0, 5.0, "ru"), (5.0, 10.0, "en")])
    assert out == raw and model.calls == []
    # From 0.8 s it is lost speech even in the run's own language (a real mixed-language reel: "Telegram needs...").
    model = FakeModel(" Telegram needs...")
    out = fill_holes(model, samples, raw, [(2.2, 4.4), (5.21, 9.6)], timeline, [(0.0, 5.0, "ru"), (5.0, 10.0, "en")])
    assert [s.text for s in out] == [" Рождается мальчик.", " whole keynote.", " Telegram needs..."] and model.calls == [(0.93, "en")]


class FakeWhisper:
    """WhisperModel stand-in for _transcribe. Sample values carry the second they are at (a 1/100 per second),
    so a detection or a decode knows where its audio starts. `langs(second)` gives (language, probability)."""

    loaded: ClassVar[list] = []

    def __init__(self, name, device, compute_type, langs=None, fail=False):
        if fail:
            raise OSError(f"{name} is not downloaded")
        self.name, self.langs, self.detected, self.decoded = name, langs, [], []
        FakeWhisper.loaded.append(self)

    def detect_language(self, audio):
        second = round(float(audio[0]) * 100)
        lang, prob = self.langs(second)
        self.detected.append(second)
        return lang, prob, [(lang, prob), ("ru" if lang != "ru" else "en", 1 - prob)]

    def transcribe(self, audio, **kw):
        from types import SimpleNamespace

        start = round(float(audio[0]) * 100)
        self.decoded.append((start, round(len(audio) / 16000), kw["language"]))
        self.word_timestamps = kw.get("word_timestamps")
        word = SimpleNamespace(start=0.5, end=1.0, word=f" [{kw['language']}]", probability=0.9)
        seg = SimpleNamespace(start=0.0, end=len(audio) / 16000, text=f" [{kw['language']}]", avg_logprob=-0.3, no_speech_prob=0.05, compression_ratio=1.2, words=[word])
        return iter([seg]), SimpleNamespace(language=kw["language"] or "ru", language_probability=0.9)


def _transcribe_with(monkeypatch, langs, model="large-v3-turbo", device="mps", detector_fails=False, model_langs=None):
    import faster_whisper
    import numpy as np

    from watchreel import speech

    FakeWhisper.loaded = []

    def make(name, device, compute_type):
        heard = model_langs if model_langs and name == model else langs
        return FakeWhisper(name, device, compute_type, heard, fail=detector_fails and name == speech.DETECT_MODEL)

    monkeypatch.setattr(faster_whisper, "WhisperModel", make)
    # 30 s of speech in phrases of 2 s, as the voice detector would cut them.
    monkeypatch.setattr(speech, "speech_phrases", lambda samples: [(s * 16000, (s + 2) * 16000) for s in range(0, 30, 2)])
    samples = (np.repeat(np.arange(30), 16000) / 100).astype(np.float32)
    return speech._transcribe(samples, [AudioRegion(0, 30, "speech", 0.9)], model, device)


def test_a_confident_piece_in_a_minor_language_is_decoded_in_that_language(monkeypatch):
    # One English sentence (8-10 s) in 30 s of Russian: 7 % of the speech, under MIXED_SHARE.
    # Decoded in Russian as one clip, it came back translated into Russian.
    result = _transcribe_with(monkeypatch, lambda s: ("en", 0.99) if 8 <= s < 10 else ("ru", 0.98), model="small")
    decoder = FakeWhisper.loaded[0]
    assert result.mixed is False and result.language == "ru" and [x.code for x in result.languages] == ["ru", "en"]
    assert [lang for _, _, lang in decoder.decoded] == ["ru", "en", "ru"]
    en = next((start, length) for start, length, lang in decoder.decoded if lang == "en")
    assert en[0] <= 8 and en[0] + en[1] >= 10
    assert [s.text for s in result.segments] == [" [ru]", " [en]", " [ru]"]


def test_an_unsure_piece_in_a_minor_language_does_not_split_the_clip(monkeypatch):
    result = _transcribe_with(monkeypatch, lambda s: ("en", 0.7) if 8 <= s < 10 else ("ru", 0.98), model="small")
    assert FakeWhisper.loaded[0].decoded == [(0, 30, "ru")] and result.mixed is False


@pytest.mark.parametrize(
    ("model", "device", "detector"),
    [
        ("large-v3-turbo", "mps", "small"),
        ("large-v3-turbo", "cpu", "small"),
        ("medium", "mps", "small"),
        ("large-v3", "cuda", "large-v3"),  # the decoding model is cheap to tell the language with on CUDA
        ("small", "mps", "small"),  # already light: no second model
        ("medium.en", "mps", "medium.en"),  # English only: as before
    ],
)
def test_the_language_is_told_by_small_on_the_apple_gpu_and_the_cpu(monkeypatch, model, device, detector):
    _transcribe_with(monkeypatch, lambda s: ("ru", 0.98), model=model, device=device)
    teller = [m for m in FakeWhisper.loaded if m.detected]
    assert [m.name for m in FakeWhisper.loaded] == ([model, detector] if detector != model else [model])
    assert [m.name for m in teller] == [detector] and FakeWhisper.loaded[0].decoded == [(0, 30, "ru")]


def test_segment_and_word_times_are_plain_floats():
    # faster-whisper aligns words with numpy; a numpy float in the report broke the batch table.
    from types import SimpleNamespace

    import numpy as np

    from watchreel.speech import _raw

    word = SimpleNamespace(start=np.float64(0.5), end=np.float64(1.0), word=" Hi", probability=np.float64(0.9))
    seg = SimpleNamespace(start=np.float64(0.5), end=np.float64(1.0), text=" Hi", avg_logprob=-0.2, no_speech_prob=0.1, compression_ratio=1.0, words=[word])
    raw = _raw(seg, 2.0)
    assert [type(v) for v in (raw.start, raw.end, *raw.words[0][:2], raw.words[0][3])] == [float] * 5
    assert (raw.start, raw.words[0][0]) == (2.5, 2.5)


def test_each_word_keeps_its_time_in_the_whole_clip(monkeypatch):
    # Runs are decoded one by one; a word 0.5 s into a run starts 0.5 s after the run does.
    result = _transcribe_with(monkeypatch, lambda s: ("en", 0.99) if 8 <= s < 10 else ("ru", 0.98))
    decoder = FakeWhisper.loaded[0]
    assert decoder.word_timestamps is True
    runs = [(s.start, s.words) for s in result.segments if s.words]
    assert [(start, [(round(a, 2), round(b, 2), w.strip()) for a, b, w, _ in words]) for start, words in runs][:3] == [
        (0.0, [(0.5, 1.0, "[ru]")]),
        (8.0, [(8.5, 9.0, "[en]")]),
        (10.0, [(10.5, 11.0, "[ru]")]),
    ]


def test_small_tells_the_pieces_and_the_decoding_model_confirms_the_island_and_places_the_switches(monkeypatch):
    _transcribe_with(monkeypatch, lambda s: ("en", 0.99) if 8 <= s < 10 else ("ru", 0.98))
    decoder, small = FakeWhisper.loaded
    assert small.name == "small" and small.detected == list(range(0, 30, 2))
    # 8: the island checked again; 7-10: the halves around the two switches.
    assert sorted(decoder.detected) == [7, 8, 8, 9, 10]
    assert [lang for _, _, lang in decoder.decoded] == ["ru", "en", "ru"]


def test_stderr_gets_a_short_language_line_and_the_pieces_go_to_the_debug_log(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.DEBUG, logger="watchreel")
    _transcribe_with(monkeypatch, lambda s: ("en", 0.99) if 8 <= s < 10 else ("ru", 0.98))
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and r.getMessage().startswith("language:")]
    assert info == ["language: ru 93%, en 7% (15 pieces, 0 unsure); runs in en, ru"]
    assert not any("pieces: [" in r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any(m.startswith("language pieces: [(0.0, 'ru', 0.98)") for m in debug)


@pytest.mark.parametrize(
    ("cached", "stages"),
    [
        ({"large-v3-turbo", "small"}, []),
        ({"large-v3-turbo"}, ["downloading small (about 0.5 GB, once)", "transcribing locally"]),
        (set(), ["downloading large-v3-turbo (about 1.6 GB, once)", "transcribing locally", "downloading small (about 0.5 GB, once)", "transcribing locally"]),
    ],
)
def test_a_model_download_is_a_stage_of_its_own(monkeypatch, caplog, cached, stages):
    # The MCP server shows stage lines as progress; a first download used to show as "transcribing".
    import logging

    from watchreel import speech

    monkeypatch.setattr(speech, "model_cached", lambda name: name in cached)
    caplog.set_level(logging.INFO, logger="watchreel")
    _transcribe_with(monkeypatch, lambda s: ("ru", 0.98))
    assert [r.getMessage().removeprefix("stage speech: ") for r in caplog.records if r.getMessage().startswith("stage ")] == stages


def test_a_model_in_a_folder_is_never_downloaded(tmp_path):
    from watchreel.speech import model_cached

    assert model_cached(str(tmp_path))


def test_the_language_line_stays_short_on_two_minutes_of_speech():
    from watchreel.report import Language
    from watchreel.speech import language_summary

    # 60 pieces of 2 s: the raw list was about 1.1 KB on one line.
    pieces = [(i, i + 1, "ru" if i % 3 else "en", 0.9 if i % 7 else 0.4) for i in range(60)]
    langs = [Language(code=c, share=x) for c, x in (("ru", 0.6), ("en", 0.3), ("uk", 0.05), ("de", 0.03), ("pl", 0.02))]
    line = language_summary(langs, True, pieces, 0, {"ru", "en"})
    assert line == "language: ru 60%, en 30%, uk 5%, de 3%, ... (60 pieces, 9 unsure); mixed" and len(line) < 120
    assert language_summary(langs[:1], False, [], 6, {"ru"}) == "language: ru 60% (6 windows)"


def test_an_island_the_decoding_model_does_not_hear_is_dropped(monkeypatch):
    # small heard English (0.84) in a Russian sentence full of English terms; turbo hears Russian there.
    # Cut into runs, the Russian run spelled the terms in Cyrillic.
    result = _transcribe_with(monkeypatch, lambda s: ("en", 0.84) if 8 <= s < 10 else ("ru", 0.98), model_langs=lambda s: ("ru", 0.65))
    assert FakeWhisper.loaded[0].decoded == [(0, 30, "ru")] and FakeWhisper.loaded[0].detected == [8]
    assert [x.code for x in result.languages] == ["ru", "en"] and result.mixed is False


def test_when_small_cannot_be_loaded_the_decoding_model_tells_the_language(monkeypatch):
    result = _transcribe_with(monkeypatch, lambda s: ("ru", 0.98), detector_fails=True)
    assert [m.name for m in FakeWhisper.loaded] == ["large-v3-turbo"] and FakeWhisper.loaded[0].detected
    assert result.model == "large-v3-turbo" and result.language == "ru"


def _pick_format(formats):
    import yt_dlp

    info = {"id": "x", "title": "t", "extractor": "generic", "extractor_key": "Generic", "webpage_url": "https://example.invalid", "formats": formats}
    with yt_dlp.YoutubeDL({"format": FORMAT, "format_sort": FORMAT_SORT, "quiet": True, "simulate": True}) as ydl:
        return ydl.process_ie_result(info, download=False)["format_id"]


def _video(fid, w, h, tbr):
    return {"format_id": fid, "url": f"https://example.invalid/{fid}", "ext": "mp4", "width": w, "height": h, "vcodec": "avc1", "acodec": "none", "tbr": tbr, "protocol": "https"}


def _audio(fid, abr, language=None, language_preference=-1):
    return {
        "format_id": fid, "url": f"https://example.invalid/{fid}", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2",
        "abr": abr, "tbr": abr, "protocol": "https", "language": language, "language_preference": language_preference,
    }


def test_download_prefers_720p_and_modest_audio():
    vertical = [_video("v360", 360, 640, 300), _video("v720", 720, 1280, 900), _video("v1080", 1080, 1920, 2000), _video("v2160", 2160, 3840, 8000)]
    assert _pick_format([*vertical, _audio("a128", 128), _audio("a256", 256)]) == "v720+a128"
    wide = [_video("w480", 854, 480, 500), _video("w720", 1280, 720, 900), _video("w1080", 1920, 1080, 2000)]
    assert _pick_format([*wide, _audio("a128", 128)]) == "w720+a128"


def test_download_takes_the_closest_larger_format_when_there_is_no_720p():
    formats = [_video("v1080", 1080, 1920, 2000), _video("v2160", 2160, 3840, 8000), _audio("a256", 256)]
    assert _pick_format(formats) == "v1080+a256"


def test_download_keeps_the_original_audio_over_a_dubbed_one():
    # YouTube's automatic dubbing: the original track has the highest language_preference.
    formats = [
        _video("v720", 720, 1280, 900),
        _audio("dub-id", 150, "id", -1),
        _audio("orig-high", 256, "en-US", 10),
        _audio("orig", 128, "en-US", 10),
    ]
    assert _pick_format(formats) == "v720+orig"


def test_download_skips_youtubes_stable_volume_audio():
    # Real numbers of a YouTube short: the DRC copy is 0.002 kbps larger, so the bitrate sort took it,
    # and the report gave -19.0 LUFS for audio uploaded at -23.5.
    drc = {**_audio("140-drc", 129.588, "en-US", 10), "quality": 2.5}
    orig = {**_audio("140-12", 129.586, "en-US", 10), "quality": 3.0}
    assert _pick_format([_video("398", 720, 1280, 900), drc, orig]) == "398+140-12"
    assert _pick_format([_video("398", 720, 1280, 900), drc]) == "398+140-drc"
