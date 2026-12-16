"""Small deterministic parsers for the scripted parts of the call (identity, consent, repeats)."""

from __future__ import annotations

import re

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}


def _two_digit(words: list[str]) -> tuple[int | None, int]:
    """Parse a 0-99 number from the start of words; return (value, words consumed)."""
    if not words:
        return None, 0
    w = words[0]
    if w in ("oh", "o") and len(words) > 1 and words[1] in _UNITS and _UNITS[words[1]] < 10:
        return _UNITS[words[1]], 2
    if w in _UNITS:
        return _UNITS[w], 1
    if w in _TENS:
        if len(words) > 1 and words[1] in _UNITS and 0 < _UNITS[words[1]] < 10:
            return _TENS[w] + _UNITS[words[1]], 2
        return _TENS[w], 1
    return None, 0


def parse_birth_year(text: str) -> int | None:
    """Find a plausible birth year (1900-2015) in digits or spoken words."""
    t = text.lower().replace("-", " ").replace(",", " ")
    m = re.search(r"\b(19\d\d|20[01]\d)\b", t)
    if m:
        return int(m.group(1))
    digits = re.findall(r"\b\d\b", t)
    if len(digits) >= 4:  # "1 9 4 8"
        cand = int("".join(digits[:4]))
        if 1900 <= cand <= 2015:
            return cand
    words = re.findall(r"[a-z]+", t)
    for i, w in enumerate(words):
        if w == "nineteen" or (w == "twenty" and i + 1 < len(words) and words[i + 1] in ("oh", "o", "ten")):
            century = 1900 if w == "nineteen" else 2000
            rest = words[i + 1 :]
            if rest and rest[0] == "hundred":
                return century
            val, used = _two_digit(rest)
            if val is not None:
                return century + val
    # "forty eight" alone -> assume 19xx (common for older patients)
    for i in range(len(words)):
        if words[i] in _TENS and (i == 0 or words[i - 1] not in ("nineteen", "twenty")):
            val, _ = _two_digit(words[i:])
            if val is not None and val >= 20:
                return 1900 + val
    return None


_WRONG_PERSON = re.compile(
    r"\b(wrong number|not (her|him|me|them)|this is (his|her|their) (wife|husband|daughter|son|caregiver|friend|neighbor|sister|brother)|"
    r"(she|he)('s| is) not (here|home|available)|(she|he) (can't|cannot) come to the phone|who is this|nobody by that name|no one by that name|"
    r"you have the wrong|i'm (his|her) (wife|husband|daughter|son|caregiver))\b",
    re.I,
)
_YES = re.compile(r"\b(yes|yeah|yep|yup|sure|okay|ok|alright|all right|fine|go ahead|of course|that's fine|i can|go on|sounds good|please do|speaking|it is|that's me|this is (she|he|her|him))\b", re.I)
_NO = re.compile(r"\b(no|nope|not now|not a good time|busy|can't talk|call (me )?(back|later)|later|another time|driving)\b", re.I)
_REPEAT = re.compile(
    r"^\s*(what|huh|pardon|sorry|excuse me|come again|say (that|it) again|repeat (that|it)|i didn't (hear|catch|get) (that|you)|"
    r"can you repeat( that)?|what did you say|i can't hear you|speak up)\W*(\s*(please|sorry|dear|what was that))?\W*$",
    re.I,
)
_HUMAN = re.compile(r"\b(real person|human|talk to (a|my) (nurse|person|doctor)|speak (to|with) (a|my) (nurse|person|doctor)|operator|representative)\b", re.I)
_ARE_YOU_HUMAN = re.compile(r"\b(are you (a )?(real|human|person|robot|computer|machine|bot|ai)|is this (a )?(robot|recording|computer|real person))\b", re.I)


def is_wrong_person(text: str) -> bool:
    return bool(_WRONG_PERSON.search(text))


def mentions_name(text: str, first_name: str) -> bool:
    return bool(re.search(rf"\b{re.escape(first_name)}\b", text, re.I))


def yes_no(text: str) -> bool | None:
    no, yes = bool(_NO.search(text)), bool(_YES.search(text))
    if no and not yes:
        return False
    if yes and not no:
        return True
    if yes and no:
        # "yes, no problem" -> yes; "no, call me later" -> no
        return bool(re.search(r"\bno (problem|worries)\b", text, re.I)) or None
    return None


def asks_to_repeat(text: str) -> bool:
    return bool(_REPEAT.match(text))


def asks_for_human(text: str) -> bool:
    return bool(_HUMAN.search(text))


def asks_if_human(text: str) -> bool:
    return bool(_ARE_YOU_HUMAN.search(text))


def looks_garbled(text: str) -> bool:
    """Heuristic for unusable recognizer output (empty, or mostly non-words)."""
    t = text.strip()
    if not t:
        return True
    words = re.findall(r"[A-Za-z0-9']+", t)
    return len(words) == 0
