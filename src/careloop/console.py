"""Talk to the real agent by text: `uv run python -m careloop.console [patient_id]`.

Runs the exact agent core used on phone calls, with the configured LLM. Type
`/silence`, `/dtmf 0` or `/quit`. Useful for prompt work without placing calls.
"""

from __future__ import annotations

import asyncio
import sys
import time

from careloop.agent.core import CheckInAgent, EndCall, RecordingEffects, Speak
from careloop.agent.llm import AnthropicLLM
from careloop.config import get_settings
from careloop.synthetic import demo_context


async def main(patient_id: str) -> None:
    s = get_settings()
    llm = AnthropicLLM(s.llm_model, api_key=s.anthropic_api_key or None, effort=s.llm_effort, fast=s.llm_fast,
                       timeout_s=s.llm_timeout_s)
    fx = RecordingEffects()
    agent = CheckInAgent(demo_context(patient_id), llm, fx, care_team=s.care_team_name, llm_timeout_s=s.llm_timeout_s)

    async def show(events):
        t0 = time.perf_counter()
        first = None
        print("agent> ", end="", flush=True)
        async for ev in events:
            if isinstance(ev, Speak):
                if first is None and ev.text.strip():
                    first = (time.perf_counter() - t0) * 1000
                print(ev.text, end="", flush=True)
            elif isinstance(ev, EndCall):
                print(f"\n[call ends: {ev.reason}]", end="")
        print(f"   ({first:.0f} ms)" if first else "")

    await show(agent.start())
    n_esc = 0
    while not agent.ended:
        line = await asyncio.to_thread(input, "you> ")
        if line.strip() == "/quit":
            break
        if line.strip() == "/silence":
            await show(agent.on_silence())
        elif line.startswith("/dtmf"):
            await show(agent.on_dtmf(line.split()[-1]))
        else:
            await show(agent.on_utterance(line))
        for e in fx.escalations[n_esc:]:
            print(f"   !! {e.tier.name} {e.category} ({e.source}): {e.reason}")
        n_esc = len(fx.escalations)
    print("\nfindings:", {k: f"{v.severity}: {v.summary}" for k, v in agent.findings.items()})
    print("risk:", agent.risk, "status:", agent.status, "latencies ms:", [round(x) for x in agent.turn_latencies_ms])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "pt-margaret"))
