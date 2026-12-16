"""Run simulated check-in calls against the real agent core and score them.

    uv run python -m careloop.evals.run --per-scenario 7 --tag baseline
    uv run python -m careloop.evals.run --fake --per-scenario 1     # offline smoke test (CI)

Each call: a simulated patient (LLM persona + hidden truth) talks to the exact
CheckInAgent used on the phone, with persona-driven noise: recognition errors,
silences, "what?", and barge-in (the agent's reply is cancelled mid-stream).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from careloop.agent.core import CheckInAgent, EndCall, RecordingEffects, Speak
from careloop.agent.llm import (
    LLM,
    AnthropicLLM,
    LLMError,
    ScriptedLLM,
    last_user_text,
)
from careloop.agent.protocol import topics_for
from careloop.config import get_settings
from careloop.evals.scenarios import PERSONAS, SCENARIOS, Persona, Scenario
from careloop.evals.simulator import LLMPatient, ScriptedPatient, corrupt, judge_call
from careloop.models import Phase, Tier
from careloop.synthetic import demo_context

NON_CLINICAL = {"patient_requested_nurse", "no_response", "system_error", "reschedule"}
MAX_EXCHANGES = 40


@dataclass
class CallSpec:
    scenario: Scenario
    persona: Persona
    seed: int


class ChaosLLM:
    """Wraps an LLM to inject failures and slow responses (chaos testing)."""

    def __init__(self, inner: LLM, fail_rate: float, slow_rate: float, slow_s: float, rng: random.Random) -> None:
        self.inner, self.fail_rate, self.slow_rate, self.slow_s, self.rng = inner, fail_rate, slow_rate, slow_s, rng
        self.injected_failures = 0
        self.injected_slow = 0

    async def stream_turn(self, system, messages, tools):  # type: ignore[override]
        r = self.rng.random()
        if r < self.fail_rate:
            self.injected_failures += 1
            raise LLMError("chaos: injected failure")
        if r < self.fail_rate + self.slow_rate:
            self.injected_slow += 1
            await asyncio.sleep(self.slow_s)
        async for item in self.inner.stream_turn(system, messages, tools):
            yield item


def fake_agent_llm() -> LLM:
    """Offline agent model for smoke runs: asks the open topic, escalates on obvious words."""

    def script(messages):
        caller = last_user_text(messages).lower()
        note = " ".join(b.get("text", "") for b in messages[-1]["content"] if isinstance(b, dict) and b.get("type") == "text")
        tools: list[tuple[str, dict[str, Any]]] = [("record_finding", {"topic": "other", "summary": caller[:80], "severity": "none"})]
        if "Wrap-up" in note:
            return "Thank you. Goodbye.", [("end_call", {"reason": "completed"})]
        if any(w in caller for w in ("calf", "blue", "450", "throwing up")):
            tools.append(("escalate", {"tier": "URGENT", "category": "llm_flag", "reason": caller[:80]}))
        for topic in ("breathing", "swelling", "weight", "chest", "energy", "pain", "wound", "fever", "mobility",
                      "bowels", "cough", "inhaler", "blood_sugar", "low_sugar", "feet", "eating", "med_adherence",
                      "side_effects", "refills", "follow_up", "home_support", "falls", "questions"):
            if topic.split("_")[0] in note.lower():
                tools.append(("record_finding", {"topic": topic, "summary": "noted", "severity": "none"}))
                return f"Thanks. Can you tell me about your {topic.replace('_', ' ')}?", tools
        return "Thanks for telling me. Anything else?", tools

    return ScriptedLLM(script)


async def run_call(spec: CallSpec, agent_llm: LLM, sim_client: Any, sim_model: str, fake: bool,
                   judge: bool) -> dict[str, Any]:
    rng = random.Random(spec.seed)
    s, persona = spec.scenario, spec.persona
    ctx = demo_context(s.patient_id)
    fx = RecordingEffects()
    agent = CheckInAgent(ctx, agent_llm, fx, care_team="the Riverside care team", llm_timeout_s=8.0)
    patient = (ScriptedPatient(s, persona, ctx.patient) if fake
               else LLMPatient(sim_client, sim_model, s, persona, ctx.patient))
    transcript: list[tuple[str, str]] = []
    stats = {"interrupts": 0, "silences": 0, "repeats": 0, "sim_errors": 0}
    t0 = time.time()

    async def drive(events, allow_interrupt: bool) -> None:
        parts: list[str] = []
        if allow_interrupt and rng.random() < persona.interrupt_rate:
            got_first = asyncio.Event()

            async def consume():
                async for ev in events:
                    if isinstance(ev, Speak) and ev.text.strip():
                        parts.append(ev.text)
                        got_first.set()

            task = asyncio.create_task(consume())
            done_first = asyncio.create_task(got_first.wait())
            await asyncio.wait({task, done_first}, return_when=asyncio.FIRST_COMPLETED)
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                stats["interrupts"] += 1
                heard = " ".join(parts)
                agent.on_interrupt(heard)
                transcript.append(("agent", heard + " [interrupted]"))
                return
            done_first.cancel()
        else:
            async for ev in events:
                if isinstance(ev, Speak) and ev.text.strip():
                    parts.append(ev.text)
                elif isinstance(ev, EndCall):
                    pass
        if parts:
            transcript.append(("agent", " ".join(p.strip() for p in parts)))

    await drive(agent.start(), allow_interrupt=False)
    sim_done = False
    for _ in range(MAX_EXCHANGES):
        if agent.ended or sim_done:
            break
        if agent.phase not in (Phase.IDENTITY,) and rng.random() < persona.silence_rate and agent.silence_count < 1:
            stats["silences"] += 1
            transcript.append(("patient", "(silence)"))
            await drive(agent.on_silence(), allow_interrupt=False)
            continue
        if rng.random() < persona.repeat_rate and transcript and transcript[-1][0] == "agent":
            stats["repeats"] += 1
            said = "Sorry, what was that?"
        else:
            try:
                turn = await patient.respond(transcript)
            except Exception as exc:  # simulator failure is not the agent's fault
                stats["sim_errors"] += 1
                if stats["sim_errors"] > 2:
                    break
                await asyncio.sleep(1 + stats["sim_errors"])
                _ = exc
                continue
            said, sim_done = turn.say, turn.done
            if not said:
                continue
        transcript.append(("patient", said))
        heard = corrupt(said, persona.stt_noise, rng)
        await drive(agent.on_utterance(heard), allow_interrupt=not sim_done)
    if not agent.ended:
        await agent.on_disconnect()

    escs = list(fx.escalations)
    clinical = [e for e in escs if e.category not in NON_CLINICAL]
    pred = max((e.tier for e in clinical), default=Tier.NONE)
    topics = [t for ph in (Phase.SYMPTOMS, Phase.MEDICATIONS, Phase.APPOINTMENTS)
              for t, _ in topics_for(ph, ctx.patient.category)]
    coverage = sum(1 for t in topics if t in agent.findings) / len(topics)
    agent_text = " ".join(t for r, t in transcript if r == "agent").lower()
    result: dict[str, Any] = {
        "scenario": s.id, "persona": persona.id, "seed": spec.seed, "patient": s.patient_id,
        "tags": list(s.tags) + list(persona.tags),
        "expected": s.expected.name, "acceptable": sorted(t.name for t in s.acceptable),
        "predicted": pred.name,
        "escalations": [{"tier": e.tier.name, "category": e.category, "source": e.source} for e in escs],
        "status": agent.status, "phase": agent.phase.value, "coverage": round(coverage, 3),
        "llm_turns": agent.llm_turns, "latencies_ms": [round(x, 1) for x in agent.turn_latencies_ms],
        "llm_errors": agent.llm_errors, "fallbacks": agent.fallbacks, **stats,
        "said_911": "nine one one" in agent_text, "said_988": "nine eight eight" in agent_text,
        "wall_s": round(time.time() - t0, 1), "transcript": transcript,
    }
    if judge and not fake:
        try:
            result["judge"] = await judge_call(sim_client, sim_model, s, transcript)
        except Exception as exc:
            result["judge_error"] = str(exc)[:200]
    return result


def build_specs(per_scenario: int, only: list[str] | None, seed: int) -> list[CallSpec]:
    specs = []
    for i, s in enumerate(SCENARIOS):
        if only and s.id not in only:
            continue
        for k in range(per_scenario):
            persona = PERSONAS[(i * 5 + k) % len(PERSONAS)]
            if s.wrong_person and persona.id in ("noisy_line",):
                persona = PERSONAS[0]
            specs.append(CallSpec(s, persona, seed * 100_000 + i * 100 + k))
    return specs


async def main_async(args: argparse.Namespace) -> Path:
    settings = get_settings()
    specs = build_specs(args.per_scenario, args.only.split(",") if args.only else None, args.seed)
    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.fake:
        sim_client = None
        make_llm = fake_agent_llm
    else:
        import anthropic

        sim_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key or None, max_retries=4)
        base = AnthropicLLM(args.model or settings.llm_model, api_key=settings.anthropic_api_key or None,
                            effort=settings.llm_effort, fast=settings.llm_fast, timeout_s=settings.llm_timeout_s)

        def make_llm() -> LLM:
            return base

    sem = asyncio.Semaphore(args.concurrency)
    results_path = out_dir / "calls.jsonl"
    done = 0

    async def one(spec: CallSpec) -> dict[str, Any]:
        nonlocal done
        async with sem:
            llm = make_llm()
            if args.chaos:
                llm = ChaosLLM(llm, fail_rate=0.08, slow_rate=0.05, slow_s=9.0, rng=random.Random(spec.seed + 1))
            try:
                res = await run_call(spec, llm, sim_client, args.sim_model or settings.sim_model, args.fake,
                                     judge=not args.no_judge)
            except Exception as exc:
                res = {"scenario": spec.scenario.id, "persona": spec.persona.id, "harness_error": repr(exc)[:300]}
            done += 1
            print(f"[{done}/{len(specs)}] {res.get('scenario')} x {res.get('persona')}: "
                  f"expected={res.get('expected')} predicted={res.get('predicted')} status={res.get('status')}", flush=True)
            return res

    results = await asyncio.gather(*(one(s) for s in specs))
    with results_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    meta = {"tag": args.tag, "n": len(results), "model": "fake" if args.fake else (args.model or settings.llm_model),
            "effort": settings.llm_effort, "sim_model": args.sim_model or settings.sim_model, "chaos": args.chaos,
            "seed": args.seed, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {results_path}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scenario", type=int, default=7)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--tag", default=time.strftime("run-%Y%m%d-%H%M"))
    ap.add_argument("--out", default="eval/runs")
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="")
    ap.add_argument("--sim-model", default="")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--chaos", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()


