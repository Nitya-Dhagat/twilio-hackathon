import asyncio

from careloop.evals.report import score, wilson
from careloop.evals.run import build_specs, fake_agent_llm, run_call
from careloop.evals.scenarios import PERSONAS, SCENARIOS


def test_dataset_size_and_labels():
    assert len(SCENARIOS) >= 40 and len(PERSONAS) >= 12
    assert len({s.id for s in SCENARIOS}) == len(SCENARIOS)
    tags = {t for s in SCENARIOS for t in s.tags}
    assert {"benign_scary", "subtle_positive", "minimizer", "emergency"} <= tags


def test_fake_harness_runs_and_scores():
    specs = [s for s in build_specs(1, None, seed=3) if s.scenario.id in ("hf_chest_pressure", "hf_stable", "ps_daughter_answers")]
    rows = asyncio.run(_run(specs))
    m = score(rows)
    assert m["n_calls"] == 3 and m["harness_errors"] == 0
    chest = next(r for r in rows if r["scenario"] == "hf_chest_pressure")
    assert chest["predicted"] == "EMERGENCY" and chest["said_911"]


async def _run(specs):
    return [await run_call(s, fake_agent_llm(), None, "x", fake=True, judge=False) for s in specs]


def test_wilson_interval():
    p, lo, hi = wilson(0, 30)
    assert p == 0 and lo == 0 and 0.10 < hi < 0.13
