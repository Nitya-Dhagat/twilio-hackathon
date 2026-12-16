import asyncio

import pytest

from careloop.agent.core import CheckInAgent, EndCall, RecordingEffects, Speak
from careloop.agent.llm import ScriptedLLM, last_user_text
from careloop.models import Phase, Tier
from careloop.synthetic import demo_context


def happy_script(messages):
    caller = last_user_text(messages).lower()
    notes = " ".join(
        b.get("text", "") for b in messages[-1]["content"] if isinstance(b, dict) and b.get("type") == "text"
    )
    if "Wrap-up phase" in notes:
        return ("Thanks Margaret. Your nurse will see all this. I'll call again on day fourteen. Goodbye.",
                [("record_finding", {"topic": "questions", "summary": "No questions", "severity": "none"}),
                 ("end_call", {"reason": "completed"})])
    if "breathing" in caller:
        return ("Glad your breathing is good. How are your ankles?",
                [("record_finding", {"topic": "breathing", "summary": "Breathing fine", "severity": "none"})])
    return ("Thanks for telling me. What else?",
            [("record_finding", {"topic": t, "summary": "ok", "severity": "none"})
             for t in ("swelling", "weight", "chest", "energy", "med_adherence", "side_effects",
                       "refills", "follow_up", "home_support", "falls")])


async def collect(agen):
    return [ev async for ev in agen]


async def run_call(agent, utterances):
    events = await collect(agent.start())
    for u in utterances:
        events += await collect(agent.on_utterance(u))
        if agent.ended:
            break
    return events


async def test_full_happy_path():
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script), fx)
    events = await run_call(agent, [
        "yes this is Margaret, nineteen forty eight",
        "sure, go ahead",
        "my breathing is good today",
        "they're fine",
        "nothing else",
        "no that's all",
    ])
    spoken = " ".join(e.text for e in events if isinstance(e, Speak))
    assert "year you were born" in spoken
    assert "not a doctor" in spoken and "nine one one" in spoken
    assert any(isinstance(e, EndCall) for e in events)
    assert agent.status == "completed"
    assert "breathing" in agent.findings
    assert agent.top_tier == Tier.NONE


async def test_identity_wrong_person_discloses_nothing():
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script), fx)
    events = await run_call(agent, ["no, this is her daughter"])
    spoken = " ".join(e.text for e in events if isinstance(e, Speak)).lower()
    assert agent.status == "wrong_person"
    assert "heart" not in spoken and "medicine" not in spoken
    assert isinstance(events[-1], EndCall)


async def test_identity_wrong_year_twice_ends():
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script))
    await run_call(agent, ["1950", "1951"])
    assert agent.status == "identity_failed"


async def test_rule_emergency_bypasses_llm_and_escalates():
    fx = RecordingEffects()
    llm = ScriptedLLM(happy_script)
    agent = CheckInAgent(demo_context(), llm, fx)
    await run_call(agent, ["1948", "yes"])
    calls_before = llm.calls
    events = await collect(agent.on_utterance("I've had crushing pressure in my chest since this morning"))
    spoken = " ".join(e.text for e in events if isinstance(e, Speak))
    assert "nine one one" in spoken
    assert llm.calls == calls_before  # no model in the emergency path
    assert fx.escalations[-1].tier == Tier.EMERGENCY
    assert any(isinstance(e, EndCall) for e in events)
    assert all(not e.interruptible for e in events if isinstance(e, Speak))


async def test_emergency_during_identity_still_escalates():
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script), fx)
    events = await run_call(agent, ["she just fainted and won't wake up"])
    assert fx.escalations and fx.escalations[0].tier == Tier.EMERGENCY
    assert "nine one one" in " ".join(e.text for e in events if isinstance(e, Speak))


async def test_suicidal_statement_gets_988_and_stays_on_line():
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(), ScriptedLLM(lambda m: ("I hear you. Please call 988.", [])), fx)
    await run_call(agent, ["1948", "yes"])
    events = await collect(agent.on_utterance("some days I just want to die"))
    spoken = " ".join(e.text for e in events if isinstance(e, Speak))
    assert "nine eight eight" in spoken
    assert not agent.ended
    assert fx.escalations[-1].category == "suicidal"


async def test_urgent_rule_escalates_once_and_llm_continues():
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script), fx)
    await run_call(agent, ["1948", "yes"])
    await collect(agent.on_utterance("oh I'm fine, just a little short of breath"))
    await collect(agent.on_utterance("I'm a bit short of breath on the stairs"))
    urgent = [e for e in fx.escalations if e.tier == Tier.URGENT]
    assert len(urgent) == 1 and urgent[0].category == "breathlessness"
    assert not agent.ended


async def test_trend_weight_gain_escalates():
    fx = RecordingEffects()

    def script(messages):
        return ("Thanks. How are your ankles?",
                [("record_finding", {"topic": "weight", "summary": "Weight 174", "severity": "mild",
                                     "value": 174, "unit": "lb"})])

    agent = CheckInAgent(demo_context(), ScriptedLLM(script), fx)
    await run_call(agent, ["1948", "yes", "I weighed myself, one seventy four"])
    assert any(e.category == "weight_gain_trend" and e.tier == Tier.URGENT for e in fx.escalations)


async def test_llm_failure_retries_then_falls_back():
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script, fail_times=2), fx)
    events = await run_call(agent, ["1948", "yes"])
    spoken = " ".join(e.text for e in events if isinstance(e, Speak))
    assert "just a moment" in spoken
    assert "nurse" in spoken and agent.ended
    assert any(e.category == "system_error" for e in fx.escalations)


async def test_llm_failure_once_recovers():
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script, fail_times=1))
    events = await run_call(agent, ["1948", "yes"])
    assert not agent.ended
    assert agent.phase == Phase.SYMPTOMS
    assert "Thanks for telling me" in " ".join(e.text for e in events if isinstance(e, Speak))


async def test_llm_timeout_counts_as_failure():
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script, delay_s=0.3), llm_timeout_s=0.05)
    await run_call(agent, ["1948", "yes"])
    assert agent.llm_errors == 2 and agent.ended


async def test_silence_reprompts_then_ends():
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script))
    await run_call(agent, ["1948", "yes"])
    e1 = await collect(agent.on_silence())
    e2 = await collect(agent.on_silence())
    e3 = await collect(agent.on_silence())
    assert "still here" in e1[0].text
    assert "still there" in e2[0].text
    assert isinstance(e3[-1], EndCall) and agent.status == "interrupted"


async def test_repeat_request_repeats_without_llm():
    llm = ScriptedLLM(happy_script)
    agent = CheckInAgent(demo_context(), llm)
    await run_call(agent, ["1948"])
    n = llm.calls
    events = await collect(agent.on_utterance("what?"))
    assert events[0].text.startswith("Of course.") and "okay time" in events[0].text
    assert llm.calls == n


async def test_press_zero_requests_nurse():
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script), fx)
    await run_call(agent, ["1948", "yes"])
    await collect(agent.on_dtmf("0"))
    assert any(e.category == "patient_requested_nurse" for e in fx.escalations)


async def test_cancelled_turn_keeps_history_consistent():
    agent = CheckInAgent(demo_context(), ScriptedLLM(happy_script, chunk_delay_s=0.02))
    await run_call(agent, ["1948", "yes"])
    n = len(agent.messages)
    first_chunk = asyncio.Event()

    async def consume():
        async for _ in agent.on_utterance("my breathing is good today. And you know what else"):
            first_chunk.set()

    task = asyncio.create_task(consume())
    await first_chunk.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(agent.messages) == n + 2
    assert [m["role"] for m in agent.messages[-2:]] == ["user", "assistant"]
    assert agent.messages[-1]["content"][0]["text"].startswith("Glad your breathing")
