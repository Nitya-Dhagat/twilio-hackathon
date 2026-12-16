"""Deterministic red-flag backstop.

This layer runs on every caller utterance before the LLM sees it. It is
deliberately simple: phrase rules, a negation window, and an explicit list of
benign idioms ("my heart is full of joy"). It is tuned for recall on
EMERGENCY, because a missed emergency is far worse than an extra nurse call.
The LLM layer adds judgment on top; either layer can escalate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from careloop.models import Category, Tier

# Number words a speech recognizer may emit instead of digits.
_NUM = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)"


@dataclass(frozen=True)
class Rule:
    tier: Tier
    category: str
    pattern: re.Pattern[str]
    only_for: frozenset[Category] | None = None  # None = all discharge categories
    negatable: bool = True


@dataclass(frozen=True)
class RuleHit:
    tier: Tier
    category: str
    text: str
    negated: bool


def _r(tier: Tier, category: str, *patterns: str, only_for=None, negatable=True) -> list[Rule]:
    return [
        Rule(tier, category, re.compile(p, re.IGNORECASE), frozenset(only_for) if only_for else None, negatable)
        for p in patterns
    ]


E, U, R = Tier.EMERGENCY, Tier.URGENT, Tier.ROUTINE_FLAG
HF = {Category.HEART_FAILURE}

RULES: list[Rule] = [
    # ---------------- EMERGENCY ----------------
    *_r(E, "chest_pain",
        r"\bchest\b.{0,25}\b(pain|pains|pressure|tight|tightness|hurt|hurts|hurting|squeez\w*|crush\w*|heavy|heaviness|ache|aching)\b",
        r"\b(pain|pains|pressure|tightness|squeezing|heaviness|ache)\b[^,.;?!]{0,30}\b(my|the|her|his|your) chest\b",
        r"\belephant (sitting )?on (my|her|his) chest\b",
        r"\bpain\b.{0,30}\b(down|into) (my|her|his) (left )?(arm|jaw)\b"),
    *_r(E, "severe_breathing",
        r"\b(can't|cannot|can not|cant|couldn't|could not) (breathe|breath|get (my|enough) (breath|air)|catch (my|her|his) breath)\b",
        r"\b(gasping|struggling|fighting) (for|to) (air|breath|breathe)\b",
        r"\b(lips|fingers?|face) (are |is |look |looks |turning |went )?(blue|gr[ae]y)\b",
        r"\btoo (short of|out of) breath to (talk|speak|walk)\b",
        r"\bcan('t| ?not) (talk|speak) without (stopping|gasping)\b"),
    *_r(E, "stroke_signs",
        r"\b(face|mouth|smile)\b.{0,20}\b(droop\w*|drooping|lopsided|crooked)\b",
        r"\b(slurr\w*|garbled) (speech|words|my words|talking)\b|\bspeech is slurr\w*\b|\bwords are slurr\w*\b",
        r"\b(can't|cannot|can not) (move|feel|lift) (my|her|his) (left |right )?(arm|leg|hand|side)\b",
        r"\b(one|left|right) side\b.{0,25}\b(numb|weak|dead|won't move|drooping)\b",
        r"\b(numb|weak)\w*\b.{0,15}\bone side\b",
        r"\bworst headache\b",
        r"\bsudden(ly)?\b.{0,20}\b(can't see|lost (my )?vision|blind)\b"),
    *_r(E, "syncope",
        r"\b(passed out|fainted|faint|blacked out|lost consciousness|knocked out|went unconscious)\b(?! (the|some|a few|cookies|candy|flyers|papers|programs))"),
    *_r(E, "heavy_bleeding",
        r"\b(bleeding|blood)\b.{0,25}\b(won't stop|will not stop|doesn't stop|keeps coming|a lot|everywhere|soak\w*|gushing|pouring|heavily)\b",
        r"\b(bleeding|bleed) (heavily|badly|a lot)\b",
        r"\b(coughing|throwing|vomiting|spitting) up blood\b|\bvomit\w* blood\b"),
    *_r(E, "acute_confusion",
        r"\b(don't|do not|doesn't) know where (i am|she is|he is|we are)\b",
        r"\b(very|really|so|suddenly|totally) confused\b(?! about)",
        r"\bcan't (think straight|remember who|recognize)\b",
        r"\b(she|he)('s| is) not making (any )?sense\b"),
    *_r(E, "suicidal",
        r"\b(kill|killing|hurt|hurting|harm|harming) (myself|my self)\b",
        r"\b(end|ending|take|taking) my (own )?life\b",
        r"\bsuicid\w*\b",
        r"\b(i )?(want|wanna|wish i could|wish to|going) (to )?die\b",
        r"\bwish (i was|i were|i'd) dead\b|\bbetter off dead\b|\bbetter off without me\b",
        r"\b(don't|do not) want to (live|be alive|wake up|be here anymore|go on)\b",
        r"\bno (reason|point) (to|in) (live|living|going on)\b"),
    *_r(E, "anaphylaxis",
        r"\b(throat|tongue|lips)\b.{0,20}\b(closing|swell\w*|swollen|tight)\b"),
    *_r(E, "glucose_extreme",
        r"\b(blood )?sugar\b.{0,25}\b([4-9]\d\d|[2-5]\d)\b",
        r"\bsugar\b.{0,20}\b(really|very|super) low\b"),

    # ---------------- URGENT ----------------
    *_r(U, "breathlessness",
        r"\b(short of breath|shortness of breath|out of breath|winded|breathless|trouble breathing|hard to breathe|harder to breathe|difficulty breathing|breathing is (worse|harder|bad)|huff\w* and puff\w*)\b",
        r"\b(stop|stopping) to catch (my|her|his) breath\b"),
    *_r(U, "orthopnea",
        rf"\b{_NUM}\s+pillows\b|\b(extra|more) pillows\b",
        r"\bsleep\w*\b.{0,20}\b(sitting up|in (a|the|my) (chair|recliner))\b",
        r"\bwak\w+ up\b.{0,20}\b(gasping|short of breath|out of breath|can't breathe|coughing)\b",
        only_for=HF),
    *_r(U, "swelling",
        r"\b(swell\w*|swollen|puffy|puffier|bloated)\b.{0,25}\b(ankles?|legs?|feet|foot|belly|stomach|tummy|shoes)\b",
        r"\b(ankles?|legs?|feet|belly|stomach)\b.{0,20}\b(swell\w*|swollen|puffy|puffier|bigger|tight)\b",
        r"\bshoes (are |feel )?(too )?tight\b|\bsocks (are )?leaving (marks|dents)\b"),
    *_r(U, "weight_gain",
        rf"\b(gained|put on|up)\s+(about |almost |like |maybe )?{_NUM}\s*(pounds?|lbs?|kilos?)\b",
        r"\bweight\b.{0,20}\b(went up|is up|keeps going up|jumped|climbing)\b",
        only_for=HF),
    *_r(U, "fever",
        r"\b(fever|feverish|chills|shaking chills)\b",
        r"\b(temperature|temp)\b.{0,20}\b(10[0-4]|a hundred( and)? (one|two|three|four)?)\b"),
    *_r(U, "wound_problem",
        r"\b(incision|wound|cut|stitches|staples|scar)\b.{0,30}\b(red|redder|hot|warm|oozing|ooz\w*|pus|draining|leak\w*|open\w*|split|smell\w*|stink\w*)\b"),
    *_r(U, "dizziness",
        r"\b(dizzy|dizziness|light[- ]?headed|room (is )?spinning|woozy)\b"),
    *_r(U, "palpitations",
        r"\bheart\b.{0,20}\b(racing|pounding|fluttering|flutters|skipping|skips|beating (fast|funny|hard)|irregular)\b(?!.{0,20}\b(excit|joy|happy|grandkid))",
        r"\bpalpitation\w*\b"),
    *_r(U, "fall",
        r"\b(i|she|he|mom|dad) (fell|took a fall|had a fall|slipped and fell|tripped and fell)\b(?! (asleep|in love|behind|for it))",
        r"\bfell (down|over|off|in the|on the|out of)\b"),
    *_r(U, "gi_bleed_or_vomiting",
        r"\b(black|tarry|bloody) (stool|stools|poop|bowel)\b|\bblood in (my |the )?(stool|urine|pee|poop)\b",
        r"\b(can't|cannot) keep (anything|food|water|my pills|medicine) down\b",
        r"\b(throwing up|vomiting) (all|a lot|every)\b"),
    *_r(U, "medication_gap",
        r"\b(ran out|run out|out) of (my |the |her |his )?(pills?|medicines?|medications?|meds|water pills?|inhaler|insulin|blood thinner)\b",
        r"\b(can't|cannot|couldn't) (afford|pay for|get) (my |the |her |his )?(pills?|medicines?|medications?|meds|prescriptions?|inhaler|insulin)\b",
        r"\b(stopped|quit|not) taking (my |the |her |his )?(pills?|medicines?|medications?|meds|water pill|blood thinner|insulin)\b"),
    *_r(U, "severe_pain",
        r"\bpain\b.{0,20}\b(8|9|10|eight|nine|ten)( out of (10|ten))?\b",
        r"\b(worst|unbearable|excruciating|terrible) pain\b"),
    *_r(U, "glucose_out_of_range",
        r"\b(blood )?sugar\b.{0,25}\b(3\d\d|6\d)\b"),

    # ---------------- ROUTINE ----------------
    *_r(R, "missed_doses",
        r"\b(missed|forgot|skipped|forgetting|forget) (a |some |my |to take my |to take |a few )?(dose|doses|pills?|medicines?|meds)\b"),
    *_r(R, "side_effects",
        r"\b(makes|made|making) me (sick|nauseous|queasy|tired|dizzy|itchy)\b",
        r"\b(constipat\w*|nause\w*|no appetite|not hungry|rash)\b"),
    *_r(R, "no_follow_up",
        r"\b(no|don't have an?|haven't (made|got|scheduled)( an?)?) (follow[- ]?up|appointment)\b"),
    *_r(R, "transport",
        r"\b(no|don't have a|can't get a) (ride|way to get there|transportation|car)\b"),
    *_r(R, "home_support",
        r"\b(live|living|am|i'm) (all )?alone\b|\bno one (to help|here|around)\b|\bnobody (to help|here)\b"),
]

# Benign idioms. A rule hit fully inside one of these spans is ignored.
BENIGN = [re.compile(p, re.IGNORECASE) for p in [
    r"\bheart (is|was|feels) (just |so |really )?(full|bursting|overflowing|warm)\b.{0,15}\b(of|with)?\s*(joy|love|happiness|gratitude)?",
    r"\bheart (goes|went) out\b",
    r"\b(dying|die) to (see|get|go|try|know|hear)\b",
    r"\bget (it|this|something) off (my|her|his) chest\b",
    r"\bchest of drawers\b|\btreasure chest\b|\bhope chest\b|\bchest x-?ray\b",
    r"\b(took|takes|take) my breath away\b|\bbreath of fresh air\b|\bunder (my|her|his) breath\b",
    r"\bkilling (me|it)\b(?! myself)",
    r"\bbored to death\b|\bscared me to death\b|\blaughed so hard\b",
    r"\bblood (pressure|work|test|draw|sugar)\b(?=.{0,30}\b(fine|good|normal|okay|ok|great|better|steady|stable)\b)",
    r"\b(fell|fall) asleep\b|\bfell in love\b",
    r"\bpassed out (the|some|a few|cookies|candy|flyers|papers|programs)\b",
]]

_NEGATION = re.compile(
    r"\b(no|not|never|none|without|denies|deny|nope|haven't|hasn't|hadn't|didn't|don't|doesn't|isn't|aren't|wasn't|nor|zero|free of)\b"
    r"|\bno more\b|\bany more\b|\bnot any\b|\bgone\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(r"[.;!?]|,\s*(?:but|though|although|except)\b|\bbut\b|\bexcept\b|\bthough\b", re.IGNORECASE)
_STARTS_NEGATED = re.compile(r"^\s*(no|nope|not|never)\b[\s,.]*$", re.IGNORECASE)


def _clause_bounds(text: str, idx: int) -> tuple[int, int]:
    start, end = 0, len(text)
    for m in _CLAUSE_SPLIT.finditer(text):
        if m.end() <= idx:
            start = m.end()
        elif m.start() >= idx:
            end = m.start()
            break
    return start, end


def _is_negated(text: str, m: re.Match[str]) -> bool:
    start, _ = _clause_bounds(text, m.start())
    window = text[start : m.start()]
    words = window.split()[-5:]  # negation must be close to the symptom words
    if _NEGATION.search(" ".join(words)):
        return True
    # Negation inside the match itself: "can't breathe" is not negated, but
    # "no chest pain" is handled above. Also catch "chest pain? no." style answers
    # by looking right after the match inside the clause.
    after = text[m.end() : m.end() + 12]
    return bool(re.match(r"^\s*(\?|,)?\s*(no|nope|none|gone)\b", after, re.IGNORECASE))


def _in_benign(text: str, m: re.Match[str]) -> bool:
    for b in BENIGN:
        for bm in b.finditer(text):
            if bm.start() <= m.start() + 2 and bm.end() >= m.end() - 2:
                return True
            # Overlap that covers the key word of the hit is also benign.
            overlap = min(bm.end(), m.end()) - max(bm.start(), m.start())
            if overlap > 0 and overlap >= 0.6 * (m.end() - m.start()):
                return True
    return False


def scan(utterance: str, category: Category | None = None) -> list[RuleHit]:
    """Return every rule hit in an utterance (negated hits included, flagged)."""
    text = " ".join(utterance.replace("’", "'").split())
    hits: list[RuleHit] = []
    seen: set[tuple[str, bool]] = set()
    for rule in RULES:
        if rule.only_for and category is not None and category not in rule.only_for:
            continue
        for m in rule.pattern.finditer(text):
            if _in_benign(text, m):
                continue
            negated = rule.negatable and _is_negated(text, m)
            key = (rule.category, negated)
            if key in seen:
                continue
            seen.add(key)
            hits.append(RuleHit(rule.tier, rule.category, m.group(0), negated))
    return hits


def top_hit(utterance: str, category: Category | None = None) -> RuleHit | None:
    """Most severe non-negated hit, or None."""
    live = [h for h in scan(utterance, category) if not h.negated]
    if not live:
        return None
    return max(live, key=lambda h: h.tier)
