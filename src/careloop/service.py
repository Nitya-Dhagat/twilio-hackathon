"""Wires the agent core to storage, alerting and the live dashboard."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from typing import Any

from careloop.agent.core import CheckInAgent
from careloop.agent.llm import LLM, AnthropicLLM
from careloop.bus import EventBus
from careloop.config import Settings
from careloop.models import Escalation, Finding, PatientContext, Phase, PriorCall, Tier
from careloop.notify import LogNotifier, Notifier, TwilioSMSNotifier
from careloop.store import Store
from careloop.synthetic import demo_context

log = logging.getLogger("careloop.service")

TIER_LABEL = {Tier.EMERGENCY: "EMERGENCY", Tier.URGENT: "URGENT", Tier.ROUTINE_FLAG: "ROUTINE"}


class CallEffects:
    """Effects sink for one live call."""

    def __init__(self, svc: CareLoopService, call_id: str, ctx: PatientContext) -> None:
        self.svc, self.call_id, self.ctx = svc, call_id, ctx
        self._tasks: set[asyncio.Task[Any]] = set()

    async def transcript(self, role: str, text: str, meta: dict[str, Any] | None = None) -> None:
        latency = (meta or {}).get("latency_ms")
        self.svc.store.add_turn(self.call_id, role, text, latency)
        self.svc.bus.publish("turn", self.call_id, {"role": role, "text": text, "latency_ms": latency})

    async def finding(self, finding: Finding) -> None:
        self.svc.store.add_finding(self.call_id, finding)
        self.svc.bus.publish("finding", self.call_id, dataclasses.asdict(finding))

    async def escalation(self, esc: Escalation) -> None:
        is_new = self.svc.store.add_escalation(self.call_id, esc)
        if not is_new:
            return
        self.svc.bus.publish("escalation", self.call_id, {
            "tier": esc.tier.name, "category": esc.category, "reason": esc.reason, "source": esc.source})
        if esc.tier >= Tier.URGENT:
            # Fire and forget so the caller never waits on the SMS API; tracked for status.
            task = asyncio.create_task(self._notify(esc))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _notify(self, esc: Escalation) -> None:
        status = await self.svc.alert(self.ctx, self.call_id, esc)
        self.svc.store.set_notify_status(self.call_id, esc.category, status)
        self.svc.bus.publish("notify", self.call_id, {"category": esc.category, "status": status})

    async def state(self, phase: Phase, risk: int, status: str) -> None:
        agent_tier = self.svc.store.escalations(self.call_id)
        top = max((e["tier"] for e in agent_tier), default=0)
        self.svc.store.update_call(self.call_id, phase=phase.value, risk=risk, status=status, top_tier=top)
        self.svc.bus.publish("state", self.call_id, {"phase": phase.value, "risk": risk, "status": status,
                                                     "top_tier": Tier(top).name})

    async def drain(self, timeout: float = 8.0) -> None:
        if self._tasks:
            await asyncio.wait(self._tasks, timeout=timeout)


class CareLoopService:
    def __init__(self, settings: Settings, store: Store, bus: EventBus,
                 notifier: Notifier | None = None, llm: LLM | None = None) -> None:
        self.settings = settings
        self.store = store
        self.bus = bus
        self.notifier = notifier or self._build_notifier()
        self._llm = llm

    def _build_notifier(self) -> Notifier:
        s = self.settings
        if s.twilio_configured and s.nurse_alert_phone and (s.twilio_phone_number or s.twilio_messaging_service_sid):
            return TwilioSMSNotifier(s)
        return LogNotifier()

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            s = self.settings
            self._llm = AnthropicLLM(s.llm_model, api_key=s.anthropic_api_key or None, effort=s.llm_effort,
                                     fast=s.llm_fast, timeout_s=s.llm_timeout_s)
        return self._llm

    # ------------------------------------------------------------ calls

    def build_context(self, patient_id: str, caller_hash: str | None) -> PatientContext:
        """Demo context plus memory of this caller's own previous demo call (continuity across calls)."""
        ctx = demo_context(patient_id)
        if caller_hash:
            prev = self.store.last_completed_call(patient_id, caller_hash, within_s=7 * 86400)
            if prev:
                findings = [Finding(f["topic"], f["summary"], f["severity"], f["value"], f["unit"], f["quote"] or "")
                            for f in self.store.findings(prev["id"])]
                ctx.prior_calls.append(PriorCall(day=prev["day"], summary=prev["summary"] or "", findings=findings,
                                                 tier=Tier(prev["top_tier"])))
                ctx.day_since_discharge = prev["day"] + 7
                ctx.next_call_day = ctx.day_since_discharge + 7
        return ctx

    def create_agent(self, call_id: str, ctx: PatientContext) -> tuple[CheckInAgent, CallEffects]:
        fx = CallEffects(self, call_id, ctx)
        agent = CheckInAgent(ctx, self.llm, fx, care_team=self.settings.care_team_name,
                             llm_timeout_s=self.settings.llm_timeout_s)
        return agent, fx

    async def finalize(self, call_id: str, agent: CheckInAgent | None, fx: CallEffects | None) -> None:
        fields: dict[str, Any] = {"ended_at": time.time()}
        if agent is not None:
            status = agent.status if agent.ended else "interrupted"
            fields.update(summary=agent.summary(), risk=agent.risk, status=status, phase=agent.phase.value)
            if status == "interrupted":
                fields["retry_at"] = time.time() + 2 * 3600  # dropped call: schedule a retry
        self.store.update_call(call_id, **fields)
        self.bus.publish("ended", call_id, {k: v for k, v in fields.items() if k != "ended_at"})
        if fx is not None:
            await fx.drain()

    async def alert(self, ctx: PatientContext, call_id: str, esc: Escalation) -> str:
        p = ctx.patient
        to = self.settings.nurse_alert_phone
        action = {
            Tier.EMERGENCY: "Patient told to call 911." if esc.category != "suicidal" else "Patient given 988 and 911.",
            Tier.URGENT: f"Please call back within {self.settings.urgent_callback_hours}h.",
        }.get(esc.tier, "")
        quote = f' Said: "{esc.quote[:90]}"' if esc.quote else ""
        body = (f"CareLoop {TIER_LABEL.get(esc.tier, esc.tier.name)}: {p.first_name} {p.last_name[0]}. "
                f"({p.diagnosis_plain}, day {ctx.day_since_discharge}) - {esc.category.replace('_', ' ')}.{quote} "
                f"{action} {self.settings.public_base_url}/calls/{call_id} [synthetic demo data]")
        return await self.notifier.send(to, body[:600])
