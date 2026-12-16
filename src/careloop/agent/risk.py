"""Cross-call trend detection, risk scoring and call summaries."""

from __future__ import annotations

from collections.abc import Iterable

from careloop.models import Escalation, Finding, PatientContext, Tier

SEVERITY_RANK = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}


def _prior_findings(ctx: PatientContext, topic: str) -> list[tuple[int, Finding]]:
    out = []
    for call in ctx.prior_calls:
        for f in call.findings:
            if f.topic == topic:
                out.append((call.day, f))
    return out


def detect_trends(ctx: PatientContext, f: Finding) -> tuple[list[Escalation], str | None]:
    """Compare a new finding with earlier calls. Returns escalations and a note for the agent."""
    escs: list[Escalation] = []
    notes: list[str] = []
    prior = _prior_findings(ctx, f.topic)
    last_day, last = prior[-1] if prior else (None, None)

    if f.topic == "weight" and f.value is not None and (f.unit or "lb").lower().startswith("lb"):
        ref_val, ref_label = None, ""
        if last is not None and last.value is not None:
            ref_val, ref_label = last.value, f"the day {last_day} call"
            days = max(1, ctx.day_since_discharge - (last_day or 0))
        elif ctx.patient.baseline_weight_lb:
            ref_val, ref_label = ctx.patient.baseline_weight_lb, "discharge"
            days = max(1, ctx.day_since_discharge)
        if ref_val is not None:
            gain = f.value - ref_val
            if gain >= 5 or (gain >= 2 and days <= 1) or (gain >= 3 and days <= 3):
                escs.append(Escalation(Tier.URGENT, "weight_gain_trend",
                                       f"Weight up {gain:g} lb since {ref_label} ({ref_val:g} to {f.value:g}).",
                                       "trend"))
                notes.append(f"weight is up {gain:g} pounds since {ref_label}")

    if last is not None:
        new_r, old_r = SEVERITY_RANK.get(f.severity, 0), SEVERITY_RANK.get(last.severity, 0)
        if new_r > old_r and new_r >= 2:
            escs.append(Escalation(Tier.URGENT, f"worsening_{f.topic}",
                                   f"{f.topic} worse than day {last_day}: {last.severity} to {f.severity}.", "trend"))
            notes.append(f"{f.topic} is worse than on day {last_day}")
        if (f.value is not None and last.value is not None and (f.unit or "").startswith("score")
                and f.value - last.value >= 2):
            tier = Tier.URGENT if f.value >= 6 else Tier.ROUTINE_FLAG
            escs.append(Escalation(tier, f"rising_{f.topic}_score",
                                   f"{f.topic} score {last.value:g} to {f.value:g} since day {last_day}.", "trend"))
            notes.append(f"{f.topic} score went from {last.value:g} to {f.value:g}")
    note = None
    if notes:
        note = "[Trend across calls: " + "; ".join(notes) + ". This has been flagged for the nurse. Mention it gently.]"
    return escs, note


def risk_score(findings: Iterable[Finding], escalations: Iterable[Escalation],
               trend_count: int = 0, lives_alone: bool = False) -> int:
    """0-100 score used to order the nurse queue. Simple, explainable, monotone."""
    escalations = list(escalations)
    top = max((e.tier for e in escalations), default=Tier.NONE)
    base = {Tier.NONE: 5, Tier.ROUTINE_FLAG: 25, Tier.URGENT: 60, Tier.EMERGENCY: 95}[top]
    extra = 0
    for f in findings:
        extra += {"moderate": 4, "severe": 8}.get(f.severity, 0)
    extra += 3 * max(0, len(escalations) - 1)
    extra += 6 * trend_count
    if lives_alone:
        extra += 4
    return min(100, base + extra)


def summarize(findings: Iterable[Finding]) -> str:
    """Deterministic one-paragraph summary used as memory for the next call."""
    parts = []
    for f in findings:
        if f.topic == "other" and f.severity == "none":
            continue
        parts.append(f"{f.topic.replace('_', ' ')}: {f.summary.rstrip('.')}")
    return "; ".join(parts) + "." if parts else "No issues recorded."
