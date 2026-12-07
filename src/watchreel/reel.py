"""Reel mode: deterministic facts about a short vertical video.

Only measurements and pattern matches: the hook window, cuts, speech pace,
how much of the time there is text on screen, word-by-word captions, the
ending and calls to action, and whether the video loops. Why a reel works
is for the reader (an agent with the watchreel skill) to argue from these
facts; nothing here calls a model.
"""

from __future__ import annotations

import re
from bisect import bisect_right

from .report import (
    Cta,
    Hook,
    Loudness,
    Mention,
    Pauses,
    Reel,
    ReelWindow,
    Report,
    Said,
    Span,
)

HOOK_S = 3.0
ENDING_S = 5.0
CUT_MIN_SCORE = 0.15  # ffmpeg scene score (frames compared at 4 fps) that counts as an edit; dissolves score 0.15-0.25
CUT_MERGE_S = 0.5  # scores this close together are one cut (a fast pan scores on several frames)
WORD_CAPTION_MIN_FRAGMENTS = 5
LOOP_SIMILARITY = 0.9
PAUSE_BUCKETS = (("0.3-0.7", 0.7), ("0.7-1.5", 1.5), ("1.5-3", 3.0), ("3+", float("inf")))

# Where a call to action leads: @accounts, links and hashtags.
# Any of these after a dot in a full URL or a domain with a path ("t.me/channel", "bit.ly/x");
# a bare domain or a spoken one only with the _BARE_TLD, so "Follow.me", "Ok.so" and
# "the red dot to start" are not links.
_TLD = r"(?:com|org|net|io|ru|kz|by|ua|me|co|tv|app|dev|ai|gg|ly|link|info|shop|store|site|online|xyz|so|to|uk|de|eu|us|fm|pro|gov|edu|tech|live)"
_BARE_TLD = r"(?:com|org|net|io|ru|kz|by|ua|tv|app|dev|ai|gg|link|info|shop|store|site|online|xyz|uk|eu|fm|pro|gov|edu|tech|live)"
_ACCOUNT = re.compile(r"(?<![\w.@/])@([A-Za-z0-9_](?:[A-Za-z0-9_.]{0,28}[A-Za-z0-9_])?)")
_URL = re.compile(
    rf"(?i)\bhttps?://[^\s<>\"'«»]+"
    rf"|(?<![\w@.-])(?:www\.)(?:[a-z0-9-]+\.)+{_TLD}\b(?:/[^\s<>\"'«»]*)?"
    rf"|(?<![\w@.-])(?:[a-z0-9-]+\.)+{_TLD}/[^\s<>\"'«»]*"
    rf"|(?<![\w@.-])(?:[a-z0-9-]+\.)+{_BARE_TLD}\b(?![\w-]|\.\w)"
)
_HASHTAG = re.compile(r"(?<![\w&#/])#(\w*[^\W\d_]\w*)")
# Spoken links: "librivox dot org", «сайт точка ру».
# A Latin name before "dot" / «точка»: "librivox dot org", «watchreel точка ру»; not "the dot com bubble".
_SPOKEN_DOT = re.compile(rf"(?i)\b(?!(?:the|a|an|this|that|my|your|our|his|her|its|their|red|blue|green|black|white|little)\b)([a-z0-9-]+)\s+(?:dot|точка)\s+({_BARE_TLD}|ру|ком|орг|кз)\b")
_SPOKEN_TLD = {"ру": "ru", "ком": "com", "орг": "org", "кз": "kz"}

# Matched on casefolded text with "ё" as "е".
_CHANNEL_RU = r"(телеграм\w*|телег\w*|тг|канал\w*|чат\w*|клуб\w*|сообществ\w*|комьюнити|бот\w*|групп\w*|приват\w*|дискорд\w*|telegram|discord|youtube)\b"
_CHANNEL_EN = r"(telegram|discord|channel|community|club|newsletter|patreon|server|group|chat|substack|website|site|blog|github)\b"
_MY_RU = r"((мой|мою|мое|моем|моего|наш|нашу|наше|нашем|нашего|закрыт\w*|приватн\w*|бесплатн\w*)\s+)?"  # "заходи в мой телеграм", not "в настройки телеграма"
_CTA = [
    # "Comment below", "leave a comment", not the noun in "respond to the comment section" or "no comment".
    ("comment", (
        r"\b(leave|drop|write|post|add)\s+(a|your|me a)\s+comment\b"
        r"|(?<!\bthe )(?<!\ba )(?<!\bno )(?<!\bthis )(?<!\bthat )(?<!\byour )(?<!\bmy )(?<!\bour )(?<!\bhis )(?<!\bher )(?<!\btheir )(?<!\bevery )(?<!\beach )"
        r"\bcomment\b(?!\s+(section|sections|box|thread|on)\b)"
        r"|\bin the comments\b"
        # «Пиши в комментариях», «оставь коммент», not the word alone, as in the app's «Комментарии» on screen.
        r"|\b(в|во)\s+коммент\w*|\b(оставь|оставьте|оставляй|оставляйте|кинь|киньте|кидай|кидайте|пиши|пишите|напиши|напишите)\s+(свой\s+|ваш\s+)?коммент\w*"
    )),
    ("follow", r"\bfollow (me|us|for|along)\b|\bhit (the )?follow\b"),
    ("subscribe", r"\bsubscribe\b|\bподпиш(ись|итесь)\b|\bподписыва(йся|йтесь)\b|\bподписаться\b"),
    ("like", r"\blike (and|&) (subscribe|follow)\b|\bставь(те)? лайк|\bлайкни"),
    ("link", (
        r"\blink in (my |the )?(bio|description|profile)\b|\bссылк\w* (в|во) (профиле|шапке|описании|био|bio)\b|\b(переходи|переходите|жми|жмите)\s+(по|на)\s+ссылк"
        # "please visit librivox dot org", "visit our website", "заходи на мой сайт"
        r"|\bvisit\s+(us\s+at\s+)?[\w-]+(\.|\s+dot\s+)(org|com|net|io|ru|me|co|tv|app)\b|\bvisit\s+(my|our)\s+(website|site|page|store|shop)\b"
        r"|\b(заходи|заходите|переходи|переходите)\s+на\s+((мой|наш)\s+)?сайт\b"
    )),
    ("save", r"\bsave (this|it) (for|to)\b|\bсохрани(те)?\b"),
    ("share", r"\bshare (this|it) with\b|\bподелись\b|\bподелитесь\b|\bотправь(те)? (это |этот ролик )?(другу|подруге|друзьям)\b"),
    ("dm", r"\bdm me\b|\bsend me a dm\b|\bв директ\b|\bв личк"),
    # Go to or join a channel, chat or community: "залетай в чёрный ящик", "заходи в мой телеграм",
    # "всё лежит в моём канале", "join my Discord", "everything I use is on my Telegram".
    # Plain "заходи в настройки" or "переходи к следующему шагу" is an instruction, not a call to action:
    # those verbs count only before a channel word.
    ("channel", (
        r"\b(залетай|залетайте|врывайся|врывайтесь|вступай|вступайте|присоединяйся|присоединяйтесь)\s+(в|во|на|к)\b(\s+[^\s.,!?]+){0,2}"
        rf"|\b(заходи|заходите|переходи|переходите|приходи|приходите|подключайся|подключайтесь)\s+(в|на|к)\s+{_MY_RU}{_CHANNEL_RU}"
        rf"|\b(все|ссылк\w*|промпт\w*|шаблон\w*|материал\w*|подробност\w*|гайд\w*|исходник\w*)\b[^.!?]{{0,40}}?\b(в|на)\s+(моем|нашем)\s+{_MY_RU}{_CHANNEL_RU}"
        rf"|\bjoin\s+(my|our)\s+(\w+\s+)?{_CHANNEL_EN}|\bjoin\s+(me|us)\s+(on|in)\b"
        rf"|\b(everything|all|links?|prompts?|code|templates?|resources|details)\b[^.!?]{{0,40}}?\b(is|are)\s+(on|in)\s+(my|our)\s+(\w+\s+)?{_CHANNEL_EN}"
        rf"|\b(go|head)( over)? to (my|our)\s+(\w+\s+)?{_CHANNEL_EN}"
    )),
    # Take the product or the offer: "So come and get StreetSmart", "check it out", "sign up today",
    # «записывайся на курс», «забирай гайд». Plain "попробуй" or "get" is too common in instructions.
    ("offer", (
        r"\bcome (and|&) (get|grab|join|try)\b|\bcheck (it|us|me|this|them) out\b|\bsign up (for|now|today|here|at)\b"
        r"|\bget yours\b|\bgrab yours\b|\b(try|get) it (now|today|for free)\b"
        r"|\b(записывайся|записывайтесь|запишись|запишитесь|регистрируйся|регистрируйтесь)\b"
        r"|\b(забирай|забирайте)\s+(свой|свою|бесплатн\w*|гайд\w*|подар\w*|бонус\w*|скидк\w*|чек-?лист\w*|промокод\w*)"
    )),
]
_CTA_RE = [(kind, re.compile(rx)) for kind, rx in _CTA]
# "Comment GUIDE", "напиши «ИИ»", "пиши кодовое слово БОТ": a quoted or all-caps word after the verb.
_CODE_WORD = re.compile(
    r"(?i:\b(?:comment|type|write|dm me|reply|напиши|пиши|напишите|пишите|отправь|отправьте)\s+"
    r"(?:(?:the\s+)?word\s+|кодовое\s+слово\s+|слово\s+)?)"
    r"(?:[«\"“'](?P<quoted>[^»\"”'\s]{1,20})[»\"”']|(?P<caps>[A-ZА-ЯЁ0-9]{2,})\b)"
)
# "Пиши YouTube в комментариях", "comment guide below": one word between the verb and where to write it.
_CODE_WORD_BEFORE_PLACE = re.compile(
    r"(?i:\b(?:comment|type|write|напиши|пиши|напишите|пишите)\s+)"
    r"(?!(?i:мне|нам|им|me|us|it|this|that)\b)"
    r"(?P<word>[^\s,.!?«»\"“”']{2,20})"
    r"(?i:\s+(?:в\s+коммент\w*|в\s+директ|below|in\s+the\s+comments|down\s+below)\b)"
)


def find_cta(text: str) -> list[tuple[str, str, str | None]]:
    """(kind, matched phrase, code word or None) for every call to action in `text`."""
    return [(kind, phrase, word) for _, _, kind, phrase, word in _cta_matches(text)]


def _cta_matches(text: str) -> list[tuple[int, int, str, str, str | None]]:
    """(start, end, kind, phrase, code word or None) of every call to action in `text`."""
    found = []
    for m in _CODE_WORD.finditer(text):
        found.append((m.start(), m.end(), "code_word", m.group(0), m.group("quoted") or m.group("caps")))
    if not found:
        for m in _CODE_WORD_BEFORE_PLACE.finditer(text):
            found.append((m.start(), m.end(), "code_word", m.group(0), m.group("word")))
    low = text.casefold().replace("ё", "е")
    for kind, rx in _CTA_RE:
        for m in rx.finditer(low):
            found.append((m.start(), m.end(), kind, text[m.start() : m.end()], None))
    return found


def find_mentions(text: str, spoken: bool = False) -> list[tuple[str, str]]:
    """(kind, value) of every @account, link and #hashtag in `text`; `spoken` also reads "name dot com"."""
    if spoken:
        text = _SPOKEN_DOT.sub(lambda m: f"{m.group(1)}.{_SPOKEN_TLD.get(m.group(2).lower(), m.group(2))}", text)
    found = [(m.start(), "account", "@" + m.group(1)) for m in _ACCOUNT.finditer(text)]
    found += [(m.start(), "url", m.group(0).rstrip(".,;:!?)]}")) for m in _URL.finditer(text)]
    found += [(m.start(), "hashtag", "#" + m.group(1)) for m in _HASHTAG.finditer(text)]
    return [(kind, value) for _, kind, value in sorted(found)]


def _mentions(report: Report, said: list[Said]) -> list[Mention]:
    out: list[Mention] = []
    seen: set[tuple[str, str, str]] = set()

    def add(text: str | None, source: str, t: float | None, spoken: bool = False) -> None:
        for kind, value in find_mentions(text or "", spoken):
            key = (kind, value.casefold(), source)
            if key not in seen:
                seen.add(key)
                out.append(Mention(kind=kind, value=value, source=source, t=t))

    add(report.metadata.title, "title", None)
    add(report.metadata.description, "description", None)
    for s in said:
        add(s.text, "speech", s.start, spoken=True)
    for span in report.ocr.items:
        add(span.text, "text", span.start)
    return out


def pause_stats(pauses: list[tuple[float, float]]) -> Pauses:
    by_length = {name: 0 for name, _ in PAUSE_BUCKETS}
    for a, b in pauses:
        by_length[next(name for name, top in PAUSE_BUCKETS if b - a < top)] += 1
    longest = max(pauses, key=lambda p: p[1] - p[0], default=None)
    return Pauses(
        count=len(pauses),
        total=round(sum(b - a for a, b in pauses), 2),
        longest=Span(*longest) if longest else None,
        by_length=by_length,
    )


def count_cuts(scenes: list[tuple[float, float]], min_score: float = CUT_MIN_SCORE, merge_s: float = CUT_MERGE_S) -> list[float]:
    cuts: list[float] = []
    for t, score in sorted(scenes):
        if score < min_score:
            continue
        if cuts and t - cuts[-1] < merge_s:
            continue
        cuts.append(round(t, 2))
    return cuts


def build(
    report: Report,
    scenes: list[tuple[float, float]],
    loop_similarity: float | None,
    pauses: list[tuple[float, float]] | None = None,
    loudness: dict | None = None,
) -> Reel:
    """The reel section. `pauses` come from audio.voice_pauses (None: no audio or no voice) and `loudness` from media.loudness."""
    duration = report.metadata.duration or 0.0
    said = [Said(s.start, s.end, s.text) for s in report.transcript.segments if s.cls == "speech" and not s.suspect and s.text]
    spans = report.ocr.items

    def window(cls, start: float, end: float, **kw):
        return cls(
            start=round(start, 2),
            end=round(end, 2),
            speech=[s for s in said if s.start < end and s.end > start],
            text=[s.text for s in spans if s.start <= end and s.end >= start],
            **kw,
        )

    frames = report.frames.items
    first = next((f for f in frames if f.reason == "start"), frames[0] if frames else None)
    cuts = count_cuts(scenes)
    first_text = None
    if first and report.ocr.engine:
        first_text = [s.text for s in spans if s.start <= first.t + 0.01 <= s.end + 0.02]
    hook = window(
        Hook,
        0.0,
        min(HOOK_S, duration) if duration else HOOK_S,
        first_frame=first.path if first else None,
        first_frame_text=first_text,
        speech_starts=said[0].start if said else None,
        first_cut=cuts[0] if cuts else None,
    )
    ending = window(ReelWindow, max(0.0, duration - ENDING_S), duration)

    words = sum(len(s.text.split()) for s in said)
    talk_s = said[-1].end - said[0].start if said else 0.0

    text_share = None
    if frames and report.ocr.engine:
        with_text = sum(1 for f in frames if any(s.start - 0.01 <= f.t <= s.end + 0.01 for s in spans))
        text_share = round(with_text / len(frames), 2)
    fragments = sum(s.parts for s in spans if s.parts > 1)

    cta = []
    # Speech is matched as one text: subtitle cues and recognizer segments often cut a call to
    # action in two ("Everything I use" | "is on my Telegram"). Its time is the segment it starts in.
    joined, offsets = "", []
    for s in said:
        offsets.append(len(joined))
        joined += s.text.strip() + " "
    for start, end, kind, phrase, word in _cta_matches(joined):
        first, last = said[bisect_right(offsets, start) - 1], said[bisect_right(offsets, end - 1) - 1]
        cta.append(Cta(t=first.start, source="speech", kind=kind, phrase=phrase, code_word=word, in_ending=last.end > ending.start))
    for s in spans:
        for kind, phrase, word in find_cta(s.text):
            cta.append(Cta(t=s.start, source="text", kind=kind, phrase=phrase, code_word=word, in_ending=s.end >= ending.start))
    cta.sort(key=lambda c: c.t)

    return Reel(
        duration=report.metadata.duration,
        hook=hook,
        ending=ending,
        cuts=cuts,
        cuts_per_10s=round(len(cuts) / duration * 10, 2) if duration else None,
        speech_words=words,
        words_per_minute=round(words / talk_s * 60, 1) if words and talk_s > 0 else None,
        on_screen_text_share=text_share,
        caption_fragments=fragments,
        word_captions=fragments >= WORD_CAPTION_MIN_FRAGMENTS,
        cta=cta,
        loop_similarity=loop_similarity,
        loops=None if loop_similarity is None else loop_similarity >= LOOP_SIMILARITY,
        pauses=None if pauses is None else pause_stats(pauses),
        loudness=Loudness(**loudness) if loudness else None,
        mentions=_mentions(report, said),
    )
