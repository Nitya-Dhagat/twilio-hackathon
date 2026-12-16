"""Make LLM text safe and natural for text-to-speech, and cut streams into speakable chunks.

ElevenLabs text normalization is turned off in TwiML for lower latency, so we
spell out numbers, units, times and abbreviations here.
"""

from __future__ import annotations

import re

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}
_MONTHS = "January February March April May June July August September October November December".split()


def number_to_words(n: int) -> str:
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else "-" + _ONES[o])
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + ("" if r == 0 else " " + number_to_words(r))
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return number_to_words(th) + " thousand" + ("" if r == 0 else " " + number_to_words(r))
    return str(n)


def ordinal_words(n: int) -> str:
    w = number_to_words(n)
    head, sep, last = w.rpartition("-") if "-" in w else w.rpartition(" ")
    if last in _ORD:
        last = _ORD[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return f"{head}{sep}{last}" if sep else last


def year_to_words(y: int) -> str:
    if 2000 <= y < 2010:
        return number_to_words(y)
    hi, lo = divmod(y, 100)
    if lo == 0:
        return number_to_words(hi) + " hundred"
    if lo < 10:
        return number_to_words(hi) + " oh " + number_to_words(lo)
    return number_to_words(hi) + " " + number_to_words(lo)


_EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f000-\U0001f2ff]+")
_UNITS = [
    (re.compile(r"(\d)\s*mg\b", re.I), r"\1 milligrams"),
    (re.compile(r"(\d)\s*mcg\b", re.I), r"\1 micrograms"),
    (re.compile(r"(\d)\s*ml\b", re.I), r"\1 milliliters"),
    (re.compile(r"(\d)\s*(lbs?|pounds?)\b", re.I), r"\1 pounds"),
    (re.compile(r"(\d)\s*%"), r"\1 percent"),
    (re.compile(r"(\d)\s*°\s*F\b"), r"\1 degrees"),
]
_ABBREV = [
    (re.compile(r"\bDr\.\s*"), "Doctor "),
    (re.compile(r"\bappt\b", re.I), "appointment"),
    (re.compile(r"\bmeds\b", re.I), "medicines"),
    (re.compile(r"\bER\b"), "E R"),
    (re.compile(r"\bBP\b"), "blood pressure"),
    (re.compile(r"\be\.g\.\s*", re.I), "for example "),
    (re.compile(r"\bi\.e\.\s*", re.I), "that is "),
    (re.compile(r"\bvs\.?\s", re.I), "versus "),
    (re.compile(r"\s&\s"), " and "),
]
_TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?(?=\W|$)", re.I)
_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
_YEAR = re.compile(r"\b(19[0-9]{2}|20[0-9]{2})\b")
_NUMBER = re.compile(r"\b\d{1,6}(?:\.\d+)?\b")
_PHONE_911 = re.compile(r"\b911\b")
_PHONE_988 = re.compile(r"\b988\b")


def _time_sub(m: re.Match[str]) -> str:
    h = int(m.group(1))
    mins = m.group(2)
    ampm = "a.m." if m.group(3).lower() == "a" else "p.m."
    if mins and mins != "00":
        mm = int(mins)
        mw = ("oh " + number_to_words(mm)) if mm < 10 else number_to_words(mm)
        return f"{number_to_words(h)} {mw} {ampm}"
    return f"{number_to_words(h)} {ampm}"


def _date_sub(m: re.Match[str]) -> str:
    mo, d = int(m.group(1)), int(m.group(2))
    if 1 <= mo <= 12 and 1 <= d <= 31:
        return f"{_MONTHS[mo - 1]} {ordinal_words(d)}"
    return m.group(0)


def _num_sub(m: re.Match[str]) -> str:
    s = m.group(0)
    if "." in s:
        whole, frac = s.split(".", 1)
        return number_to_words(int(whole)) + " point " + " ".join(_ONES[int(c)] for c in frac)
    return number_to_words(int(s))


def normalize_for_tts(text: str) -> str:
    """Return plain spoken English: no markdown, emoji, brackets or bare digits."""
    t = _EMOJI.sub("", text)
    t = re.sub(r"[*_#`>|~]+", "", t)
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)
    t = re.sub(r"\s*\(([^)]*)\)", r", \1,", t)  # parentheses become a spoken aside
    t = t.replace("[", "").replace("]", "")
    for pat, rep in _ABBREV:
        t = pat.sub(rep, t)
    for pat, rep in _UNITS:
        t = pat.sub(rep, t)
    t = _TIME.sub(_time_sub, t)
    t = _DATE.sub(_date_sub, t)
    t = _PHONE_911.sub("nine one one", t)
    t = _PHONE_988.sub("nine eight eight", t)
    t = _YEAR.sub(lambda m: year_to_words(int(m.group(0))), t)
    t = _NUMBER.sub(_num_sub, t)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\s+([,.?!])", r"\1", t)
    return re.sub(r"[ \t]+", " ", t.replace("\n", " ")).strip()


class SpeechChunker:
    """Accumulate streamed LLM text and release speakable chunks.

    The first chunk is released early at a clause boundary to minimise time to
    first audio; later chunks are released on sentence boundaries.
    """

    _SENT_END = re.compile(r"[.?!](?=\s|$)")
    _CLAUSE_END = re.compile(r"[,;:—](?=\s)")
    _ABBR_BEFORE = re.compile(r"\b(Dr|Mr|Mrs|Ms|St|Jr|Sr|vs|a\.m|p\.m|e\.g|i\.e)\.$", re.I)

    def __init__(self, first_min_chars: int = 18, max_chars: int = 160) -> None:
        self._buf = ""
        self._emitted_any = False
        self.first_min_chars = first_min_chars
        self.max_chars = max_chars

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self._buf = self._buf[:cut], self._buf[cut:]
            piece = normalize_for_tts(piece)
            if piece:
                out.append(piece + " ")
                self._emitted_any = True
        return out

    def _find_cut(self) -> int | None:
        b = self._buf
        for m in self._SENT_END.finditer(b):
            if m.end() < 2 or self._ABBR_BEFORE.search(b[: m.end()]):
                continue
            if m.end() == len(b):
                return None  # wait: the next token may show this is not a boundary
            return m.end()
        if not self._emitted_any and len(b) >= self.first_min_chars:
            m = None
            for cand in self._CLAUSE_END.finditer(b):
                m = cand
            if m and m.end() >= self.first_min_chars:
                return m.end()
        if len(b) > self.max_chars:
            sp = b.rfind(" ", 0, self.max_chars)
            return sp if sp > 0 else None
        return None

    def flush(self) -> str:
        piece, self._buf = normalize_for_tts(self._buf), ""
        return piece
