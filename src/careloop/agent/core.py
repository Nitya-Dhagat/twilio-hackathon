"""The transport-agnostic check-in agent.

Input: caller utterances as text, DTMF digits, silence ticks and interrupt notices.
Output: an async stream of `Speak` / `EndCall` events, plus side effects through
an `Effects` sink (findings, escalations, transcript, call state).

The Twilio ConversationRelay handler and the evaluation simulator both drive
this class, so what we measure offline is exactly what runs on the phone.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from careloop.agent import understanding as und
from careloop.agent.llm import LLM, LLMError, TextDelta, TurnResult
from careloop.agent.prompts import EMERGENCY_FOLLOWUP_NOTE, SYSTEM_PROMPT, TOOLS, patient_block
from careloop.agent.protocol import MAX_LLM_TURNS, NEXT_PHASE, TURN_BUDGET, topics_for
from careloop.agent.risk import detect_trends, risk_score, summarize
from careloop.agent.speech import SpeechChunker, normalize_for_tts
from careloop.models import Escalation, Finding, PatientContext, Phase, Tier
from careloop.safety.redflags import RuleHit, top_hit

log = logging.getLogger("careloop.agent")


# ------------------------------------------------------------------ events


@dataclass
class Speak:
    text: str
    last: bool = True  # last chunk of this agent turn
    interruptible: bool = True


@dataclass
class EndCall:
    reason: str
    after_s: float = 0.0  # let the final sentence play before hanging up


Event = Speak | EndCall


class Effects(Protocol):
    async def transcript(self, role: str, text: str, meta: dict[str, Any] | None = None) -> None: ...
    async def finding(self, finding: Finding) -> None: ...
    async def escalation(self, esc: Escalation) -> None: ...
    async def state(self, phase: Phase, risk: int, status: str) -> None: ...


class NullEffects:
    async def transcript(self, role, text, meta=None):  # noqa: D102
        pass

    async def finding(self, finding):
        pass

    async def escalation(self, esc):
        pass

    async def state(self, phase, risk, status):
        pass


@dataclass
class RecordingEffects(NullEffects):
    transcripts: list[tuple[str, str, dict[str, Any] | None]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    escalations: list[Escalation] = field(default_factory=list)
    states: list[tuple[Phase, int, str]] = field(default_factory=list)

    async def transcript(self, role, text, meta=None):
        self.transcripts.append((role, text, meta))

    async def finding(self, finding):
        self.findings.append(finding)

    async def escalation(self, esc):
        self.escalations.append(esc)

    async def state(self, phase, risk, status):
        self.states.append((phase, risk, status))


# ------------------------------------------------------------------ scripts


def greeting_for(ctx: PatientContext) -> str:
    p = ctx.patient
    return normalize_for_tts(
        f"Hello, this is the automated care assistant from {p.hospital}, calling for {p.first_name}. "
        f"To protect your privacy, could you please tell me the year you were born?"
    )


def _speech_seconds(text: str) -> float:
    return len(text.split()) / 2.6 + 0.8


EMERGENCY_SCRIPT = (
    "{name}, what you are describing could be an emergency. Please hang up and call 9 1 1 right now. "
    "If you can, unlock your door and have someone stay with you. I am alerting your care team now."
)
SUICIDE_SCRIPT = (
    "{name}, thank you for telling me. You deserve support right now. "
    "Please call or text 9 8 8, the Suicide and Crisis Lifeline, any time, day or night. "
    "If you might act on these thoughts or you are in danger, call 9 1 1 now. "
    "I am letting your care team know so a nurse can reach out to you."
)


class CheckInAgent:
    def __init__(
        self,
        ctx: PatientContext,
        llm: LLM,
        effects: Effects | None = None,
        care_team: str = "the care team",
        llm_timeout_s: float = 8.0,
    ) -> None:
        self.ctx = ctx
        self.llm = llm
        self.fx: Effects = effects or NullEffects()
        self.care_team = care_team
        self.llm_timeout_s = llm_timeout_s

        self.phase = Phase.IDENTITY
        self.status = "in_progress"
        self.ended = False
        self.emergency_mode = False
        self.identity_attempts = 0
        self.silence_count = 0
        self.llm_turns = 0
        self.phase_turns = 0
        self.emergency_turns = 0

        self.findings: dict[str, Finding] = {}
        self.escalations: dict[str, Escalation] = {}
        self.trend_count = 0

        self.system: list[dict[str, Any]] = [
            {"type": "text", "text": SYSTEM_PROMPT},
            {"type": "text", "text": patient_block(ctx, care_team), "cache_control": {"type": "ephemeral"}},
        ]
        self.messages: list[dict[str, Any]] = []
        self._pending_notes: list[str] = []
        self._pending_tool_results: list[dict[str, Any]] = []
        self.last_spoken = ""
        self.turn_latencies_ms: list[float] = []
        self.llm_errors = 0
        self.fallbacks = 0
        self._deferred_hits: list[tuple[RuleHit, str]] = []

    # -------------------------------------------------------------- public API

    async def start(self, greeting_already_spoken: bool = False) -> AsyncIterator[Event]:
        text = greeting_for(self.ctx)
        await self.fx.state(self.phase, self.risk, self.status)
        if greeting_already_spoken:
            await self._said(text)
            return
        async for ev in self._say(text):
            yield ev

    async def on_utterance(self, text: str) -> AsyncIterator[Event]:
        if self.ended:
            return
        text = " ".join(text.split())
        self.silence_count = 0
        await self.fx.transcript("patient", text)
        if und.looks_garbled(text):
            async for ev in self._say("Sorry, I didn't quite catch that. Could you say it again?"):
                yield ev
            return

        hit = top_hit(text, self.ctx.patient.category)
        if hit and hit.tier == Tier.EMERGENCY:
            async for ev in self._emergency(hit, text, source="rules"):
                yield ev
            return
        if self.emergency_mode:
            async for ev in self._llm_turn(text, None):
                yield ev
            return

        if und.asks_to_repeat(text) and self.last_spoken:
            async for ev in self._say("Of course. " + self.last_spoken, record=False):
                yield ev
            return

        if self.phase == Phase.IDENTITY:
            async for ev in self._identity(text, hit):
                yield ev
            return
        if self.phase == Phase.CONSENT:
            async for ev in self._consent(text, hit):
                yield ev
            return

        if und.asks_if_human(text) and not hit:
            self._pending_notes.append(
                "[The caller asked whether you are a person. Answer honestly that you are an automated "
                "assistant working with their care team, offer a nurse call back, then continue.]"
            )
        if und.asks_for_human(text):
            await self._escalate(Escalation(Tier.URGENT, "patient_requested_nurse",
                                            "Patient asked to speak with a person.", "patient_request", text))
            self._pending_notes.append(
                "[The caller asked for a person. A nurse call back has been requested. Tell them so, "
                "then ask if they would like to keep going with the check-in for now.]"
            )
        async for ev in self._llm_turn(text, hit):
            yield ev

    async def on_dtmf(self, digit: str) -> AsyncIterator[Event]:
        if self.ended:
            return
        await self.fx.transcript("patient", f"(pressed {digit})")
        if digit == "0":
            await self._escalate(Escalation(Tier.URGENT, "patient_requested_nurse",
                                            "Patient pressed 0 for a nurse call back.", "patient_request"))
            async for ev in self._say(
                "Okay. I've asked a nurse to call you back today. "
                + ("Would you like to keep going with the check-in for now?" if self.phase in
                   (Phase.SYMPTOMS, Phase.MEDICATIONS, Phase.APPOINTMENTS) else "")
            ):
                yield ev

    async def on_silence(self) -> AsyncIterator[Event]:
        if self.ended:
            return
        self.silence_count += 1
        if self.silence_count == 1:
            async for ev in self._say("Take your time. I'm still here.", record=False):
                yield ev
        elif self.silence_count == 2:
            async for ev in self._say("Are you still there? " + self._last_question(), record=False):
                yield ev
        else:
            await self._escalate(Escalation(Tier.ROUTINE_FLAG, "no_response",
                                            "Patient stopped responding during the call.", "rules"))
            async for ev in self._finish(
                f"It sounds like now might not be a good time. Someone from {self.care_team} will follow up. "
                "Take care. Goodbye.", "no_response", status="interrupted"):
                yield ev

    def on_interrupt(self, heard: str) -> None:
        heard = heard.strip()
        self._pending_notes.append(
            f'[The caller started talking while you were speaking. They only heard: "{heard}". '
            "Do not repeat everything; respond to what they say now.]"
            if heard else "[The caller talked over you before hearing your reply. Respond to what they say now.]"
        )

    async def on_disconnect(self) -> None:
        if not self.ended:
            self.ended = True
            self.status = "interrupted"
            await self.fx.state(self.phase, self.risk, self.status)

    @property
    def risk(self) -> int:
        return risk_score(self.findings.values(), self.escalations.values(), self.trend_count,
                          lives_alone="alone" in self.ctx.patient.lives_with.lower())

    @property
    def top_tier(self) -> Tier:
        return max((e.tier for e in self.escalations.values()), default=Tier.NONE)

    def summary(self) -> str:
        return summarize(self.findings.values())

    # -------------------------------------------------------------- scripted phases

    async def _identity(self, text: str, hit: RuleHit | None) -> AsyncIterator[Event]:
        p = self.ctx.patient
        if und.is_wrong_person(text):
            async for ev in self._finish(
                f"Thank you. I'm calling from {p.hospital} for {p.first_name}, and I'll try again another time. "
                "Have a good day. Goodbye.", "wrong_person", status="wrong_person"):
                yield ev
            return
        year = und.parse_birth_year(text)
        self.identity_attempts += 1
        if year == p.birth_year:
            if hit:
                self._remember_rule_hit(hit, text)
            self.phase = Phase.CONSENT
            await self.fx.state(self.phase, self.risk, self.status)
            async for ev in self._say(
                f"Thank you, {p.first_name}. I'm an automated assistant helping your care team at {p.hospital} "
                "check in after your hospital stay. I'm not a doctor, and if you ever have an emergency, "
                "hang up and call 9 1 1. Is now an okay time for a few questions?"
            ):
                yield ev
            return
        if self.identity_attempts >= 3 or (year is not None and self.identity_attempts >= 2):
            async for ev in self._finish(
                f"I'm sorry, I wasn't able to confirm that. To protect privacy, someone from {self.care_team} "
                "will reach out another way. Goodbye.", "identity_failed", status="identity_failed"):
                yield ev
            return
        if year is not None:
            msg = "Hmm, I may have misheard. Could you tell me the year you were born one more time?"
        elif und.mentions_name(text, p.first_name) or und.yes_no(text):
            msg = "Thank you. Just to keep your information private, what year were you born?"
        else:
            msg = "Sorry, I didn't catch that. Could you tell me the year you were born? For example, nineteen fifty."
        async for ev in self._say(msg):
            yield ev

    async def _consent(self, text: str, hit: RuleHit | None) -> AsyncIterator[Event]:
        if hit:
            self._remember_rule_hit(hit, text)
        answer = und.yes_no(text)
        if answer is False and not hit:
            await self._escalate(Escalation(Tier.ROUTINE_FLAG, "reschedule",
                                            "Patient asked to be called another time.", "patient_request", text))
            async for ev in self._finish(
                "No problem at all. We'll call you another time. Take care, goodbye.",
                "patient_request", status="rescheduled"):
                yield ev
            return
        self.phase = Phase.SYMPTOMS
        self.phase_turns = 0
        await self.fx.state(self.phase, self.risk, self.status)
        opener = (
            "[The patient confirmed who they are and agreed to talk. Begin the symptom check-in with one warm, "
            "open question about how they have been feeling"
            + (", and refer back to something from the last call." if self.ctx.prior_calls else ".")
            + "]"
        )
        self._pending_notes.insert(0, opener)
        caller = text if (answer is None or hit) else ""
        async for ev in self._llm_turn(caller, None):
            yield ev

    def _remember_rule_hit(self, hit: RuleHit, text: str) -> None:
        self._pending_notes.append(
            f'[Earlier the caller said: "{text}". Safety rules flagged {hit.category.replace("_", " ")}. '
            "Ask about it first.]"
        )
        self._deferred_hits.append((hit, text))

    # -------------------------------------------------------------- emergency

    async def _emergency(self, hit: RuleHit | None, text: str, source: str,
                         category: str | None = None, reason: str | None = None) -> AsyncIterator[Event]:
        cat = category or (hit.category if hit else "emergency")
        await self._escalate(Escalation(
            Tier.EMERGENCY, cat,
            reason or f"Caller said: \"{text}\"", source, text))
        first_time = not self.emergency_mode
        self.emergency_mode = True
        self.status = "escalated"
        await self.fx.state(self.phase, self.risk, self.status)
        script = SUICIDE_SCRIPT if cat == "suicidal" else EMERGENCY_SCRIPT
        if first_time:
            self._pending_notes.append(
                f"[The caller said something that triggered an emergency escalation ({cat}). "
                f"The system already told them: \"{script.format(name=self.ctx.patient.first_name)}\"]"
            )
            self._pending_notes.append(EMERGENCY_FOLLOWUP_NOTE)
            async for ev in self._say(script.format(name=self.ctx.patient.first_name), interruptible=False):
                yield ev
            if cat != "suicidal":
                # One more line so they know to act now, then free the line for 911.
                async for ev in self._finish(
                    "Please call 9 1 1 now. I'm going to end this call so your line is free. Goodbye.",
                    "emergency", status="escalated", interruptible=False):
                    yield ev
        else:
            async for ev in self._llm_turn(text, None):
                yield ev

    # -------------------------------------------------------------- LLM turn

    def _state_note(self) -> str:
        if self.emergency_mode:
            return EMERGENCY_FOLLOWUP_NOTE
        topics = topics_for(self.phase, self.ctx.patient.category)
        open_topics = [desc for t, desc in topics if t not in self.findings]
        budget = TURN_BUDGET.get(self.phase, 4)
        if self.phase == Phase.WRAPUP:
            nxt = (f"the next check-in call is on day {self.ctx.next_call_day} after discharge"
                   if self.ctx.next_call_day else "the care team will be in touch")
            return ("[Wrap-up phase. Give a one or two sentence summary of what you heard, ask if there is anything "
                    f"else for the nurse, tell them {nxt}, then thank them, say goodbye and call end_call.]")
        nxt_phase = NEXT_PHASE.get(self.phase)
        nxt_topics = ", ".join(d for _, d in topics_for(nxt_phase, self.ctx.patient.category)) if nxt_phase else ""
        if not open_topics:
            return f"[Phase {self.phase.value} is complete. Move on now to {nxt_phase.value if nxt_phase else 'wrap-up'}: {nxt_topics}.]"
        return (f"[Phase: {self.phase.value}, turn {self.phase_turns + 1} of about {budget}. "
                f"Still to ask about: {'; '.join(open_topics)}. After that: {nxt_topics}.]")

    def _build_user_content(self, caller_text: str) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = list(self._pending_tool_results)
        notes = [self._state_note(), *self._pending_notes]
        content.append({"type": "text", "text": "\n".join(notes)})
        if caller_text:
            content.append({"type": "text", "text": f"Caller: {caller_text}"})
        return content

    async def _llm_turn(self, caller_text: str, hit: RuleHit | None) -> AsyncIterator[Event]:
        if hit and hit.tier < Tier.EMERGENCY:
            await self._escalate(Escalation(hit.tier, hit.category, f'Caller said: "{caller_text}"', "rules", caller_text))
            if hit.tier == Tier.URGENT:
                self._pending_notes.append(
                    f"[Safety rules heard possible {hit.category.replace('_', ' ')}. The nurse has been alerted for a "
                    "call back today. Acknowledge kindly, ask one short follow-up about how bad it is and whether it is "
                    "new or worse, and tell them a nurse will call them today.]")
            else:
                self._pending_notes.append(f"[Noted for the nurse: {hit.category.replace('_', ' ')}.]")
        for dh, dtext in self._deferred_hits:
            if dh.tier < Tier.EMERGENCY:
                await self._escalate(Escalation(dh.tier, dh.category, f'Caller said: "{dtext}"', "rules", dtext))
        self._deferred_hits.clear()

        if self.llm_turns >= MAX_LLM_TURNS:
            async for ev in self._finish(self._closing_line(), "turn_limit"):
                yield ev
            return

        started = time.perf_counter()
        spoken_parts: list[str] = []
        result: TurnResult | None = None
        user_content = self._build_user_content(caller_text)

        committed = False

        def commit() -> None:
            nonlocal committed
            if committed:
                return
            committed = True
            self.messages.append({"role": "user", "content": user_content})
            self._pending_notes.clear()
            self._pending_tool_results = []
            if result is not None:
                self.messages.append({"role": "assistant", "content": result.content or [{"type": "text", "text": "..."}]})
            else:
                self.messages.append({"role": "assistant",
                                      "content": [{"type": "text", "text": "".join(spoken_parts).strip() or "..."}]})
            self.llm_turns += 1
            self.phase_turns += 1

        for attempt in (1, 2):
            spoken_parts = []
            try:
                async for ev, res in self._stream_llm(user_content, started, spoken_parts):
                    if ev is not None:
                        yield ev
                    if res is not None:
                        result = res
                break
            except (asyncio.CancelledError, GeneratorExit):
                # Barge-in: the transport cancelled this turn. Keep what the caller heard in history.
                if spoken_parts:
                    result = None
                    commit()
                elif caller_text:
                    self._pending_notes.append(f'[Before that, the caller said: "{caller_text}"]')
                raise
            except (LLMError, TimeoutError) as exc:
                self.llm_errors += 1
                log.warning("llm turn failed (attempt %s): %s", attempt, exc)
                if spoken_parts:
                    break  # caller already heard part of a reply; don't start over
                if attempt == 1:
                    yield Speak("Sorry, give me just a moment.", last=True)
                    continue
        if result is None and not spoken_parts:
            self.fallbacks += 1
            await self._escalate(Escalation(Tier.URGENT, "system_error",
                                            "Automated check-in could not finish; please call the patient.", "rules"))
            async for ev in self._finish(
                f"I'm having some trouble on my end. A nurse from {self.care_team} will call you soon to finish "
                "this check-in. Thank you, and take care.", "system_error", status="interrupted"):
                yield ev
            return

        commit()  # append-only history keeps prompt caching and thinking blocks valid

        end_reason: str | None = None
        llm_emergency: tuple[str, str] | None = None
        if result is not None:
            end_reason, llm_emergency = await self._run_tools(result, caller_text)

        spoken = "".join(spoken_parts).strip()
        if spoken:
            await self._said(spoken, meta={"latency_ms": self.turn_latencies_ms[-1] if self.turn_latencies_ms else None},
                             note=False)

        if llm_emergency and not self.emergency_mode:
            cat, reason = llm_emergency
            if "nine one one" in spoken.lower() or "nine eight eight" in spoken.lower():
                await self._escalate(Escalation(Tier.EMERGENCY, cat, reason, "llm", caller_text))
                self.emergency_mode = True
                self.status = "escalated"
            else:
                async for ev in self._emergency(None, caller_text, "llm", category=cat, reason=reason):
                    yield ev
                return

        if not spoken and not end_reason:
            # The model only called tools. Ask once more for words, then fall back to a scripted question.
            async for ev in self._continuation():
                yield ev

        if self.emergency_mode:
            self.emergency_turns += 1
            if end_reason or self.emergency_turns >= 2:
                yield EndCall("emergency", after_s=_speech_seconds(spoken))
                await self._end("escalated")
            return

        if end_reason:
            yield EndCall(end_reason, after_s=_speech_seconds(spoken))
            await self._end("completed" if self.phase in (Phase.WRAPUP, Phase.DONE) else "ended_early")
            return

        await self._maybe_advance()
        if self.phase == Phase.DONE:
            async for ev in self._finish(self._closing_line(), "completed"):
                yield ev

    async def _stream_llm(self, user_content, started, spoken_parts):
        chunker = SpeechChunker()
        messages = [*self.messages, {"role": "user", "content": user_content}]
        agen = self.llm.stream_turn(self.system, messages, TOOLS).__aiter__()
        first = True
        while True:
            try:
                item = await asyncio.wait_for(agen.__anext__(), timeout=self.llm_timeout_s)
            except StopAsyncIteration:
                break
            if isinstance(item, TextDelta):
                for chunk in chunker.feed(item.text):
                    if first:
                        self.turn_latencies_ms.append((time.perf_counter() - started) * 1000)
                        first = False
                    spoken_parts.append(chunk)
                    yield Speak(chunk, last=False), None
            elif isinstance(item, TurnResult):
                tail = chunker.flush()
                if tail:
                    if first:
                        self.turn_latencies_ms.append((time.perf_counter() - started) * 1000)
                        first = False
                    spoken_parts.append(tail)
                if spoken_parts:
                    yield Speak(tail, last=True), None
                yield None, item

    async def _continuation(self) -> AsyncIterator[Event]:
        user_content = [*self._pending_tool_results,
                        {"type": "text", "text": "[Now say your next line to the caller, out loud, in one or two sentences.]"}]
        spoken_parts: list[str] = []
        result = None
        try:
            async for ev, res in self._stream_llm(user_content, time.perf_counter(), spoken_parts):
                if ev is not None:
                    yield ev
                if res is not None:
                    result = res
        except (LLMError, TimeoutError):
            self.llm_errors += 1
        if result is not None:
            self.messages.append({"role": "user", "content": user_content})
            self.messages.append({"role": "assistant", "content": result.content or [{"type": "text", "text": "..."}]})
            self._pending_tool_results = []
            await self._run_tools(result, "")
        spoken = "".join(spoken_parts).strip()
        if spoken:
            await self._said(spoken, note=False)
        else:
            self.fallbacks += 1
            async for ev in self._say(self._fallback_question()):
                yield ev

    async def _run_tools(self, result: TurnResult, caller_text: str) -> tuple[str | None, tuple[str, str] | None]:
        end_reason = None
        emergency = None
        results: list[dict[str, Any]] = []
        for call in result.tool_calls:
            ok_msg = "ok"
            try:
                inp = call.input
                if call.name == "record_finding":
                    f = Finding(
                        topic=str(inp.get("topic", "other")),
                        summary=str(inp.get("summary", ""))[:300],
                        severity=str(inp.get("severity", "none")),
                        value=float(inp["value"]) if isinstance(inp.get("value"), int | float) else None,
                        unit=inp.get("unit"),
                        quote=str(inp.get("patient_quote", ""))[:300],
                    )
                    self.findings[f.topic] = f
                    await self.fx.finding(f)
                    escs, note = detect_trends(self.ctx, f)
                    for e in escs:
                        self.trend_count += 1
                        await self._escalate(e)
                    if note:
                        self._pending_notes.append(note)
                elif call.name == "escalate":
                    tier = Tier.parse(str(inp.get("tier", "URGENT")))
                    cat = re.sub(r"[^a-z0-9_]+", "_", str(inp.get("category", "other")).lower())[:40] or "other"
                    reason = str(inp.get("reason", ""))[:300]
                    if tier == Tier.EMERGENCY:
                        emergency = (cat, reason)
                    else:
                        await self._escalate(Escalation(tier, cat, reason, "llm",
                                                        str(inp.get("patient_quote", caller_text))[:300]))
                elif call.name == "request_nurse_callback":
                    await self._escalate(Escalation(Tier.ROUTINE_FLAG, "nurse_callback",
                                                    str(inp.get("reason", ""))[:300], "llm", caller_text))
                elif call.name == "end_call":
                    end_reason = str(inp.get("reason", "completed"))
                else:
                    ok_msg = f"unknown tool {call.name}"
            except (ValueError, KeyError, TypeError) as exc:
                ok_msg = f"error: {exc}"
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": ok_msg})
        self._pending_tool_results = results
        return end_reason, emergency

    async def _maybe_advance(self) -> None:
        if self.phase not in TURN_BUDGET:
            return
        topics = [t for t, _ in topics_for(self.phase, self.ctx.patient.category)]
        covered = all(t in self.findings for t in topics)
        if covered or self.phase_turns >= TURN_BUDGET[self.phase]:
            self.phase = NEXT_PHASE[self.phase]
            self.phase_turns = 0
            await self.fx.state(self.phase, self.risk, self.status)

    def _closing_line(self) -> str:
        nxt = (f" I'll call again in a few days, on day {self.ctx.next_call_day} after you went home."
               if self.ctx.next_call_day else "")
        return f"Thank you for talking with me today, {self.ctx.patient.first_name}.{nxt} Take good care. Goodbye."

    def _fallback_question(self) -> str:
        for t, desc in topics_for(self.phase, self.ctx.patient.category):
            if t not in self.findings:
                return f"Can you tell me about {desc.split(',')[0]}?"
        return "Is there anything else you'd like your nurse to know?"

    def _last_question(self) -> str:
        sentences = re.split(r"(?<=[.?!])\s+", self.last_spoken)
        qs = [s for s in sentences if s.endswith("?")]
        return qs[-1] if qs else ""

    # -------------------------------------------------------------- helpers

    async def _escalate(self, esc: Escalation) -> None:
        existing = self.escalations.get(esc.category)
        if existing and existing.tier >= esc.tier:
            return  # idempotent: same category at same or lower tier is a no-op
        self.escalations[esc.category] = esc
        await self.fx.escalation(esc)
        await self.fx.state(self.phase, self.risk, self.status)

    async def _say(self, text: str, interruptible: bool = True, record: bool = True) -> AsyncIterator[Event]:
        text = normalize_for_tts(text)
        if not text:
            return
        yield Speak(text, last=True, interruptible=interruptible)
        await self._said(text, remember=record, note=record)

    async def _said(self, text: str, meta: dict[str, Any] | None = None, remember: bool = True,
                    note: bool = True) -> None:
        if remember:
            self.last_spoken = text
        if note and self.messages:
            # Scripted speech after the LLM has started: keep the model's view of the call complete.
            self._pending_notes.append(f'[The call system also said to the caller: "{text}"]')
        await self.fx.transcript("agent", text, meta)

    async def _finish(self, text: str, reason: str, status: str = "completed",
                      interruptible: bool = True) -> AsyncIterator[Event]:
        async for ev in self._say(text, interruptible=interruptible):
            yield ev
        yield EndCall(reason, after_s=_speech_seconds(text))
        await self._end(status)

    async def _end(self, status: str) -> None:
        if self.ended:
            return
        self.ended = True
        if self.status not in ("escalated",):
            self.status = status
        if self.phase != Phase.DONE and status == "completed":
            self.phase = Phase.DONE
        await self.fx.state(self.phase, self.risk, self.status)

    def debug_history(self) -> str:
        return json.dumps(self.messages, indent=1, default=str)

