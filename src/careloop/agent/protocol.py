"""Check-in protocol: phases, topics per discharge category, and turn budgets.

Code owns the structure of the call; the LLM only writes the words.
"""

from __future__ import annotations

from dataclasses import dataclass

from careloop.models import Category, Phase

SYMPTOM_TOPICS: dict[Category, list[tuple[str, str]]] = {
    Category.HEART_FAILURE: [
        ("breathing", "breathing, including at night and lying flat"),
        ("swelling", "swelling in ankles, legs or belly"),
        ("weight", "today's weight on the scale"),
        ("chest", "any chest pain, pressure or racing heart"),
        ("energy", "energy, dizziness or lightheadedness"),
    ],
    Category.POST_SURGICAL: [
        ("pain", "pain level from zero to ten and whether it is getting better"),
        ("wound", "the incision: redness, warmth, drainage or opening"),
        ("fever", "fever or chills"),
        ("mobility", "getting around, walking, any falls"),
        ("bowels", "eating, bowels and passing urine"),
    ],
    Category.COPD_PNEUMONIA: [
        ("breathing", "breathing compared with when they left the hospital"),
        ("cough", "cough and the color of anything coughed up"),
        ("fever", "fever or chills"),
        ("inhaler", "inhaler or oxygen use and whether it helps"),
        ("energy", "energy and eating"),
    ],
    Category.DIABETES: [
        ("blood_sugar", "recent blood sugar readings"),
        ("low_sugar", "shaky, sweaty or confused spells"),
        ("feet", "feet or any wound that is not healing"),
        ("eating", "eating and drinking"),
        ("energy", "energy and dizziness"),
    ],
}

MEDICATION_TOPICS = [
    ("med_adherence", "taking each medicine as prescribed, and missed doses"),
    ("side_effects", "side effects"),
    ("refills", "having enough medicine and any trouble getting refills"),
]

APPOINTMENT_TOPICS = [
    ("follow_up", "the follow-up appointment and whether they can get there"),
    ("home_support", "who is at home to help"),
    ("falls", "falls or feeling unsteady at home"),
]

WRAPUP_TOPICS = [("questions", "anything else they want the nurse to know")]

ALL_TOPICS: list[str] = sorted(
    {t for topics in SYMPTOM_TOPICS.values() for t, _ in topics}
    | {t for t, _ in MEDICATION_TOPICS + APPOINTMENT_TOPICS + WRAPUP_TOPICS}
    | {"other"}
)

TURN_BUDGET = {
    Phase.SYMPTOMS: 9,
    Phase.MEDICATIONS: 5,
    Phase.APPOINTMENTS: 5,
    Phase.WRAPUP: 4,
}
MAX_LLM_TURNS = 26
NEXT_PHASE = {
    Phase.SYMPTOMS: Phase.MEDICATIONS,
    Phase.MEDICATIONS: Phase.APPOINTMENTS,
    Phase.APPOINTMENTS: Phase.WRAPUP,
    Phase.WRAPUP: Phase.DONE,
}


@dataclass(frozen=True)
class PhasePlan:
    phase: Phase
    topics: list[tuple[str, str]]


def topics_for(phase: Phase, category: Category) -> list[tuple[str, str]]:
    if phase == Phase.SYMPTOMS:
        return SYMPTOM_TOPICS[category]
    if phase == Phase.MEDICATIONS:
        return MEDICATION_TOPICS
    if phase == Phase.APPOINTMENTS:
        return APPOINTMENT_TOPICS
    if phase == Phase.WRAPUP:
        return WRAPUP_TOPICS
    return []
