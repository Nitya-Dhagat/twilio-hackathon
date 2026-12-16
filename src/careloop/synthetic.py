"""Synthetic demo patients. Every name, number and record here is invented.

Phone numbers use the reserved 555-01xx range so they can never reach a real person.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from careloop.models import Category, Finding, Medication, Patient, PatientContext, PriorCall, Tier

TODAY = date.today

HOSPITAL = "Riverside General Hospital"


def _d(days_ago: int) -> date:
    return TODAY() - timedelta(days=days_ago)


MARGARET = Patient(
    id="pt-margaret", first_name="Margaret", last_name="Ellis", birth_year=1948, phone="+15555550101",
    category=Category.HEART_FAILURE, diagnosis_plain="a stay for heart failure", discharge_date=_d(7),
    hospital=HOSPITAL,
    medications=(
        Medication("furosemide", "forty milligrams", "every morning", "a water pill that keeps fluid off"),
        Medication("metoprolol", "twenty-five milligrams", "twice a day", "for the heart"),
        Medication("lisinopril", "ten milligrams", "every morning", "for blood pressure and the heart"),
    ),
    follow_up="Doctor Patel, the heart doctor, next Tuesday at ten in the morning",
    lives_with="her husband Frank", baseline_weight_lb=168,
)

ROBERT = Patient(
    id="pt-robert", first_name="Robert", last_name="Chen", birth_year=1956, phone="+15555550102",
    category=Category.POST_SURGICAL, diagnosis_plain="a hip replacement surgery", discharge_date=_d(2),
    hospital=HOSPITAL,
    medications=(
        Medication("oxycodone", "five milligrams", "every six hours if needed", "for pain"),
        Medication("apixaban", "two and a half milligrams", "twice a day", "a blood thinner to prevent clots"),
        Medication("acetaminophen", "five hundred milligrams", "every six hours", "for pain"),
    ),
    follow_up="the surgery clinic in two weeks to check the incision",
    lives_with="alone, with his daughter visiting in the evenings",
)

DOLORES = Patient(
    id="pt-dolores", first_name="Dolores", last_name="Ramirez", birth_year=1951, phone="+15555550103",
    category=Category.COPD_PNEUMONIA, diagnosis_plain="pneumonia on top of C O P D", discharge_date=_d(14),
    hospital=HOSPITAL,
    medications=(
        Medication("tiotropium inhaler", "one puff", "every morning", "to keep the airways open"),
        Medication("albuterol inhaler", "two puffs", "when short of breath", "a rescue inhaler"),
        Medication("prednisone", "twenty milligrams", "every morning for two more days", "a steroid"),
    ),
    follow_up="the lung clinic on Thursday afternoon",
    lives_with="her son Luis", language="en-US",
)

JAMES = Patient(
    id="pt-james", first_name="James", last_name="Walker", birth_year=1960, phone="+15555550104",
    category=Category.DIABETES, diagnosis_plain="very high blood sugar", discharge_date=_d(2),
    hospital=HOSPITAL,
    medications=(
        Medication("insulin glargine", "twenty units", "at bedtime", "long-acting insulin"),
        Medication("metformin", "five hundred milligrams", "twice a day with food", "for blood sugar"),
    ),
    follow_up="the diabetes educator on Monday",
    lives_with="his wife Denise",
)

DEMO_PATIENTS = {p.id: p for p in (MARGARET, ROBERT, DOLORES, JAMES)}


def demo_context(patient_id: str = "pt-margaret") -> PatientContext:
    """Patient context for the demo line, including memory of earlier calls."""
    p = DEMO_PATIENTS[patient_id]
    if p.id == "pt-margaret":
        prior = [PriorCall(
            day=2,
            summary=("breathing was okay; some swelling in both ankles by evening; weight 168 pounds; "
                     "taking all medicines; Frank is helping at home"),
            findings=[
                Finding("breathing", "Breathing okay at rest", "none"),
                Finding("swelling", "Mild ankle swelling in the evening", "mild"),
                Finding("weight", "Weight 168 lb", "none", 168, "lb"),
            ],
            tier=Tier.ROUTINE_FLAG,
        )]
        return PatientContext(p, day_since_discharge=7, prior_calls=prior, next_call_day=14, demo=True)
    if p.id == "pt-dolores":
        prior = [PriorCall(day=7, summary="breathing a bit better; cough with clear mucus; using rescue inhaler twice a day",
                           findings=[Finding("breathing", "Breathing improving", "mild"),
                                     Finding("cough", "Cough with clear mucus", "mild")])]
        return PatientContext(p, day_since_discharge=14, prior_calls=prior, next_call_day=30, demo=True)
    days = (TODAY() - p.discharge_date).days
    return PatientContext(p, day_since_discharge=days, prior_calls=[], next_call_day=7, demo=True)


# ---------------------------------------------------------------- dashboard seed

_FIRST = ["Harold", "Ruth", "Walter", "Evelyn", "George", "Betty", "Frank", "Dorothy", "Arthur", "Helen",
          "Eugene", "Mildred", "Albert", "Irene", "Howard", "Gloria", "Leonard", "Shirley", "Ernest", "Marion"]
_LAST = ["Bishop", "Okafor", "Lindqvist", "Nakamura", "Brennan", "Delgado", "Fischer", "Abbott", "Sorensen",
         "Whitaker", "Moreau", "Kowalski", "Haddad", "Pruitt", "Castillo", "Yamada", "Gallagher", "Osei"]

_SEED_FINDINGS = {
    Category.HEART_FAILURE: [
        ("breathing", "More short of breath walking to the mailbox", "moderate", Tier.URGENT, "breathlessness"),
        ("weight", "Weight up 4 lb since last call", "moderate", Tier.URGENT, "weight_gain_trend"),
        ("swelling", "Ankles slightly puffy at night", "mild", Tier.ROUTINE_FLAG, "swelling"),
        ("breathing", "Breathing fine, sleeping flat", "none", Tier.NONE, ""),
    ],
    Category.POST_SURGICAL: [
        ("wound", "Incision red and warm with some drainage", "moderate", Tier.URGENT, "wound_problem"),
        ("pain", "Pain 3 out of 10 and improving", "mild", Tier.NONE, ""),
        ("mobility", "Walking with walker, no falls", "none", Tier.NONE, ""),
    ],
    Category.COPD_PNEUMONIA: [
        ("fever", "Temperature 101 last night with chills", "moderate", Tier.URGENT, "fever"),
        ("inhaler", "Ran out of rescue inhaler", "moderate", Tier.URGENT, "medication_gap"),
        ("breathing", "Breathing back to usual", "none", Tier.NONE, ""),
    ],
    Category.DIABETES: [
        ("blood_sugar", "Sugars 90 to 140", "none", Tier.NONE, ""),
        ("low_sugar", "Shaky and sweaty before lunch twice", "moderate", Tier.URGENT, "hypoglycemia"),
        ("med_adherence", "Missed evening metformin a few times", "mild", Tier.ROUTINE_FLAG, "missed_doses"),
    ],
}


def seed_queue(n: int = 18, rng_seed: int = 7) -> list[dict]:
    """Deterministic fake recent calls so the dashboard queue is not empty on first load."""
    rng = random.Random(rng_seed)
    out = []
    cats = list(Category)
    for i in range(n):
        cat = cats[i % len(cats)]
        fname, lname = rng.choice(_FIRST), rng.choice(_LAST)
        topic, summary, sev, tier, esc_cat = rng.choice(_SEED_FINDINGS[cat])
        out.append({
            "patient_id": f"seed-{i:02d}",
            "name": f"{fname} {lname}",
            "category": cat.value,
            "day": rng.choice([2, 7, 14]),
            "minutes_ago": rng.randint(5, 60 * 30),
            "finding": Finding(topic, summary, sev),
            "tier": tier,
            "esc_category": esc_cat,
        })
    return out
