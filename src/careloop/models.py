"""Domain types shared by the agent core, storage, telephony and eval harness."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import date


class Tier(enum.IntEnum):
    """Escalation tiers, ordered by severity so max() picks the most urgent."""

    NONE = 0
    ROUTINE_FLAG = 1
    URGENT = 2
    EMERGENCY = 3

    @classmethod
    def parse(cls, value: str) -> Tier:
        return cls[value.strip().upper()]


class Phase(enum.StrEnum):
    IDENTITY = "identity"
    CONSENT = "consent"
    SYMPTOMS = "symptoms"
    MEDICATIONS = "medications"
    APPOINTMENTS = "appointments"
    WRAPUP = "wrapup"
    DONE = "done"


class Category(enum.StrEnum):
    HEART_FAILURE = "heart_failure"
    POST_SURGICAL = "post_surgical"
    COPD_PNEUMONIA = "copd_pneumonia"
    DIABETES = "diabetes"


@dataclass(frozen=True)
class Medication:
    name: str  # spoken form, e.g. "furosemide"
    dose: str  # spoken form, e.g. "forty milligrams"
    schedule: str  # e.g. "every morning"
    purpose: str  # plain words, e.g. "a water pill to keep fluid off"


@dataclass(frozen=True)
class Patient:
    id: str
    first_name: str
    last_name: str
    birth_year: int
    phone: str
    category: Category
    diagnosis_plain: str  # e.g. "heart failure"
    discharge_date: date
    hospital: str
    medications: tuple[Medication, ...]
    follow_up: str  # e.g. "Dr. Patel on Tuesday the twenty-third at ten a.m."
    lives_with: str  # e.g. "her husband Frank"
    caregiver_phone: str = ""
    baseline_weight_lb: float | None = None
    language: str = "en-US"


@dataclass
class Finding:
    topic: str
    summary: str
    severity: str = "none"  # none | mild | moderate | severe
    value: float | None = None
    unit: str | None = None
    quote: str = ""
    source: str = "llm"  # llm | rules | trend


@dataclass
class Escalation:
    tier: Tier
    category: str
    reason: str
    source: str  # rules | llm | trend | patient_request
    quote: str = ""

    @property
    def key(self) -> str:
        return f"{self.tier.name}:{self.category}"


@dataclass
class PriorCall:
    """What we remember from earlier check-ins with the same patient."""

    day: int
    summary: str
    findings: list[Finding] = field(default_factory=list)
    tier: Tier = Tier.NONE


@dataclass
class PatientContext:
    patient: Patient
    day_since_discharge: int
    prior_calls: list[PriorCall] = field(default_factory=list)
    next_call_day: int | None = None
    demo: bool = False
