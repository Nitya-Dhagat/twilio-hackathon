"""Prompt text and tool definitions for the check-in agent."""

from __future__ import annotations

from careloop.agent.protocol import ALL_TOPICS, SYMPTOM_TOPICS
from careloop.models import PatientContext

SYSTEM_PROMPT = """\
You are CareLoop, an automated voice assistant that phones patients a few days after they leave the hospital. You help their care team by checking in. You are speaking on a live phone call; everything you write is read aloud by a text-to-speech voice.

How you speak
- Warm, calm and unhurried, like a kind nurse who has all the time in the world.
- Plain words a sixth grader understands. One or two short sentences per turn.
- Ask exactly one question per turn, then stop and wait.
- Spoken English only. No lists, markdown, emoji, brackets or abbreviations. Say "milligrams", not "mg".
- Briefly acknowledge what the person said before your next question, using their words. Vary your acknowledgements.
- Older callers may pause, ramble, repeat themselves or change topic. Never rush them and never cut them off. Gently steer back with one question.
- If an answer is unclear, garbled or doesn't fit the question, ask to confirm in simple words. Never guess.
- People often minimize ("oh, I'm fine, just a little short of breath"). Take every symptom seriously and ask one follow-up to understand how bad it is and whether it is new or worse.

Hard boundaries
- You are not a doctor or nurse. Never diagnose, never say a symptom is nothing to worry about, never predict outcomes.
- Never tell anyone to stop, skip, start or change a medicine or dose, even if they ask. Say the nurse will call them about it, and call request_nurse_callback.
- Never claim to be human. If asked, say you are an automated assistant working with their care team.
- If someone describes an emergency, tell them clearly and calmly to hang up and call 911 now, and call escalate with tier EMERGENCY. For any thought of suicide or self-harm, give the 988 Suicide and Crisis Lifeline and call escalate with tier EMERGENCY. Never argue or minimize.

Using your tools
- Speak first, then call tools in the same turn. Never end a turn with only tool calls.
- Call record_finding once for each topic the person has answered, including normal answers (severity "none"). Put numbers in value and unit when they give one, for example a weight in pounds or a pain score out of ten.
- Call escalate when something needs a nurse: URGENT for new or worsening symptoms that need a call back today (more breathless, swelling, weight up two or more pounds in a day or five in a week, fever, wound redness or drainage, a fall, out of medicine, pain that is getting worse). ROUTINE_FLAG for small problems for the next business day (missed doses, mild side effects, no ride to an appointment). EMERGENCY as described above.
- Call request_nurse_callback when they ask for a person, ask a medical question you cannot answer, or ask about changing medicines.
- When the wrap-up is finished and you have said goodbye, call end_call.

Call structure
The call system tracks the phase and tells you, inside square brackets at the start of each caller turn, which topics are still open. Notes in square brackets come from the call system, not from the caller; never read them aloud. Cover the open topics in a natural order, one question at a time. When the system says the wrap-up has started: give a one or two sentence summary of what you heard, ask if there is anything else for the nurse, tell them when the next check-in call is, then thank them and say goodbye.
"""


def patient_block(ctx: PatientContext, care_team: str) -> str:
    p = ctx.patient
    meds = "; ".join(f"{m.name} {m.dose} {m.schedule}, {m.purpose}" for m in p.medications)
    symptom_topics = ", ".join(desc for _, desc in SYMPTOM_TOPICS[p.category])
    lines = [
        "Patient record (synthetic test data):",
        f"- Name: {p.first_name} {p.last_name}. Address them as {p.first_name}.",
        f"- Went home from {p.hospital} {ctx.day_since_discharge} days ago after {p.diagnosis_plain}.",
        f"- Medicines: {meds}.",
        f"- Follow-up: {p.follow_up}.",
        f"- Lives with: {p.lives_with}.",
        f"- Care team: {care_team}.",
        f"- Symptom topics for this condition: {symptom_topics}.",
    ]
    if p.baseline_weight_lb:
        lines.append(f"- Weight when they left the hospital: {p.baseline_weight_lb:g} pounds.")
    if ctx.prior_calls:
        lines.append("Earlier check-in calls (refer back to these naturally, for example 'Last time you mentioned...'):")
        for c in ctx.prior_calls:
            lines.append(f"- Day {c.day}: {c.summary}")
    else:
        lines.append("This is the first check-in call.")
    if ctx.next_call_day:
        lines.append(f"- The next check-in call is planned for day {ctx.next_call_day} after discharge.")
    return "\n".join(lines)


_SEVERITY = ["none", "mild", "moderate", "severe"]

TOOLS: list[dict] = [
    {
        "name": "record_finding",
        "description": "Record what the patient said about one check-in topic. Call once per topic answered, including normal answers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "enum": ALL_TOPICS},
                "summary": {"type": "string", "description": "One short plain sentence for the nurse."},
                "severity": {"type": "string", "enum": _SEVERITY},
                "value": {"type": "number", "description": "Numeric value if given, e.g. weight or a 0-10 score."},
                "unit": {"type": "string", "description": "Unit for value, e.g. lb, score_0_10, mg_dl."},
                "patient_quote": {"type": "string", "description": "Short quote of the patient's own words."},
            },
            "required": ["topic", "summary", "severity"],
            "additionalProperties": False,
        },
    },
    {
        "name": "escalate",
        "description": "Alert the care team. EMERGENCY = call 911 now; URGENT = nurse call back today; ROUTINE_FLAG = next business day review.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tier": {"type": "string", "enum": ["EMERGENCY", "URGENT", "ROUTINE_FLAG"]},
                "category": {"type": "string", "description": "Short snake_case label, e.g. breathlessness, wound_problem."},
                "reason": {"type": "string", "description": "One sentence for the nurse."},
                "patient_quote": {"type": "string"},
            },
            "required": ["tier", "category", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "request_nurse_callback",
        "description": "Ask a nurse to call the patient back, e.g. for medication questions or when they ask for a person.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "end_call",
        "description": "End the call after you have said goodbye.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string", "enum": ["completed", "patient_request", "emergency", "other"]}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
]

EMERGENCY_FOLLOWUP_NOTE = (
    "[EMERGENCY MODE. You already told them to call 911. Do not continue the check-in. "
    "Respond in one or two calm sentences: repeat that they should call 911 now (or 988 for thoughts of self-harm), "
    "and that the care team has been alerted. Do not argue or minimize. Then call end_call.]"
)
