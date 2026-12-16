# CareLoop: build plan

CareLoop is a real-time voice agent that phones patients after a hospital discharge, runs a calm, structured check-in, escalates danger immediately, and gives nurses a risk-ranked queue. All data is synthetic.

This plan records the architecture, the exact Twilio formats we depend on (read from live docs on 2026-12-16), and the key decisions. One-line decision log: [DECISIONS.md](DECISIONS.md).

## 1. Platform choice: ConversationRelay, not Agent Connect

* **ConversationRelay** (`<Connect><ConversationRelay>`): Twilio runs STT, TTS, barge-in and turn detection; our server receives text over a WebSocket and streams text tokens back. GA, documented message schema.
* **Twilio Agent Connect (TAC)**: GA since 2026-05-06. It is a framework (Python/TypeScript) around an external agent: channels, Conversation Memory, Flex hand-off. For voice it runs **on top of ConversationRelay** (its "ConversationRelay-only mode" has no memory; the full mode needs Conversation Orchestrator + a memory store).

**Decision: raw ConversationRelay.** Our differentiators (deterministic safety backstop, phase control, interruption-aware history, cross-call trend memory, and an eval harness that drives the identical agent core) all need fine control of the turn loop. TAC would add a dependency layer and hosted memory we cannot run offline in CI or in the simulator, and the voice transport underneath is the same. We keep the door open: the agent core is transport-agnostic, so a TAC adapter is a thin wrapper.

## 2. Architecture

```
Phone ──PSTN──► Twilio Voice ──► POST /twilio/voice (inbound) or REST calls.create (outbound)
                    │                     │ returns TwiML <Connect><ConversationRelay url=wss://…/relay>
                    │ STT (Deepgram nova-3) / TTS (ElevenLabs) / barge-in
                    ▼
            WebSocket /relay  ──►  RelaySession (transport adapter)
                                        │ text in / events out
                                        ▼
                               CheckInAgent (transport-agnostic core)
                     ┌──────────────┬───────────────┬────────────────┐
                     │ Protocol FSM │ Red-flag rules│ LLM (streaming │
                     │ phases+budget│ (deterministic│  + tool use)   │
                     └──────────────┴───────────────┴────────────────┘
                                        │ effects: findings, escalations, transcript
                                        ▼
                     SQLite store ── SMS notifier (Twilio Messaging) ── live event bus (SSE)
                                        │
                                        ▼
                       Dashboard: risk-ranked queue, call detail, live call view

Eval harness: SimulatedPatient (LLM persona + hidden truth) ──text──► the same CheckInAgent
```

One deployable FastAPI service (Python 3.12), SQLite, server-rendered HTML + SSE for the live view.

### Agent core contract

`CheckInAgent` is created with a `PatientContext` (synthetic record + prior-call summary), an `LLM` and an `Effects` sink. It exposes async generators:

* `start()` → greeting events
* `on_utterance(text, confidence)` → `Speak(text, last)` chunks, `Finding`, `Escalation`, `PhaseChange`, `EndCall`
* `on_dtmf(digit)`, `on_silence()`, `on_interrupt(heard_text)` (truncates the assistant turn in history to what the caller actually heard)

The Twilio handler and the eval simulator both drive this exact object.

### Turn pipeline (per caller utterance)

1. **Deterministic red-flag scan** (keyword/phrase rules with negation and benign-idiom exceptions). An `EMERGENCY` hit bypasses the LLM: a scripted, calm 911 instruction is spoken (988 for suicidal statements), the nurse SMS is sent before the call ends, the escalation is logged. This path has no model dependency and no network latency.
2. **LLM turn** (streamed). The system prompt (persona, rules, protocol, patient record, previous-call summary) is stable for the call and cached. Each user turn carries a short state note: current phase, topics still uncovered, turn budget. Tools: `record_finding`, `escalate`, `request_nurse_callback`. The model speaks first, then calls tools; tool results ride along with the next user turn, so no extra round trip is needed.
3. **Speech post-processing**: the stream is cut into speakable chunks at sentence/clause boundaries, normalized for TTS (numbers, dates, mg doses, abbreviations), and stripped of markdown, emoji and parentheses.
4. **Phase controller** (code) advances symptoms → medications → appointments/home → wrap-up when topics are covered or the phase's turn budget runs out.
5. **Effects**: findings and escalations are persisted idempotently (`escalation key = call_id + tier + category`), published on the live bus, SMS sent for EMERGENCY/URGENT.

### Robustness

* Silence: our own timer after the agent finishes speaking (docs: `speechTimeout` only starts after the caller speaks). 1st gentle re-prompt, 2nd offer callback and end.
* Low STT confidence / very short garbled input: confirm instead of guessing.
* LLM error/timeout: in-voice filler, retry once, then scripted fallback promising a nurse callback; the call never goes silent.
* Socket drop: call marked `interrupted`, retry scheduled. `applicationReconnect` is not enabled in v1 (keeps state handling simple); revisit in Phase 3.
* "Press 0" or "talk to a person": nurse callback logged + SMS, call wraps up politely.

## 3. Exact Twilio formats used

### TwiML (inbound and outbound)

```xml
<Response>
  <Connect action="https://HOST/twilio/connect-action">
    <ConversationRelay url="wss://HOST/relay"
        welcomeGreeting="…" welcomeGreetingInterruptible="speech"
        language="en-US" ttsProvider="ElevenLabs" voice="VOICE_ID"
        transcriptionProvider="Deepgram" speechModel="nova-3-general"
        interruptible="any" interruptSensitivity="medium"
        dtmfDetection="true" hints="…medication names…"
        elevenlabsTextNormalization="off">
      <Parameter name="callId" value="…"/>
      <Parameter name="token" value="HMAC(callId)"/>
    </ConversationRelay>
  </Connect>
</Response>
```

Attribute facts from the docs: `ttsProvider` ∈ Google|Amazon|ElevenLabs (default ElevenLabs); ElevenLabs voice format `VOICEID-MODEL-SPEED_STABILITY_SIMILARITY`; `transcriptionProvider` ∈ Google|Deepgram (default Deepgram, `nova-3-general`); `interruptible` ∈ none|dtmf|speech|any; `interruptSensitivity` ∈ high|medium|low (default high; medium reduces false barge-ins from background noise); `speechTimeout` auto or 600–5000 ms; `dtmfDetection` default false; `reportInputDuringAgentSpeech` default none; `elevenlabsTextNormalization` off is lower latency, so we normalize text ourselves. `<Parameter name value>` pairs arrive in `setup.customParameters`.

`<Connect action>` callback params: `CallSid`, `CallStatus`, `SessionId`, `SessionStatus` (ended|failed|completed), `SessionDuration`, `HandoffData` (string we sent in `end`), `ErrorCode`/`ErrorMessage` when failed.

### WebSocket messages, Twilio → app

```json
{"type":"setup","sessionId":"VX…","accountSid":"AC…","callSid":"CA…","from":"+1…","to":"+1…","direction":"inbound","callStatus":"RINGING","customParameters":{"callId":"…","token":"…"}}
{"type":"prompt","voicePrompt":"I'm fine, just a bit short of breath","lang":"en-US","last":true}
{"type":"dtmf","digit":"0"}
{"type":"interrupt","utteranceUntilInterrupt":"Thanks for that. Now, are you","durationUntilInterruptMs":1200}
{"type":"error","description":"…"}
{"type":"info","name":"configUpdated","value":{…}}
```

No prompt is sent for silence, so silence detection is ours.

### WebSocket messages, app → Twilio

```json
{"type":"text","token":"How are you feeling today?","last":false,"interruptible":true}
{"type":"text","token":"","last":true}
{"type":"play","source":"https://…","loop":1}
{"type":"sendDigits","digits":"1"}
{"type":"language","ttsLanguage":"es-US","transcriptionLanguage":"es-US"}
{"type":"end","handoffData":"{\"reason\":\"completed\"}"}
```

Emergency instructions are sent with `"interruptible": false` so a caller talking over them still hears the 911 line. Error 64107 = malformed message (non-fatal); ten consecutive malformed messages close the socket.

### Outbound call (twilio-python)

```python
client.calls.create(to=to, from_=from_number, twiml=twiml_str,   # twiml ≤ 4000 chars
                    status_callback=f"{base}/twilio/call-status",
                    status_callback_event=["initiated","ringing","answered","completed"],
                    timeout=30, time_limit=900)
```

Status values: queued, ringing, in-progress, completed, busy, failed, no-answer, canceled. Default 1 CPS for `POST /Calls`. Call recording stays off (default `record=False`).

### SMS (Programmable Messaging)

```python
client.messages.create(body=body, from_=from_number, to=nurse_phone, status_callback=…)
# or messaging_service_sid=MG… instead of from_
```

US recipients need A2P 10DLC registration (10DLC numbers) or toll-free verification; trial accounts can only message verified numbers and restrict custom bodies. **Manual step for the owner**: upgrade the account and either register 10DLC, verify a toll-free number, or point the nurse SMS at a verified number. Every escalation is also shown in the dashboard, so the product still works while SMS is pending.

### Signature validation

* HTTP webhooks: `RequestValidator(auth_token).validate(url, params, request.headers["X-Twilio-Signature"])` with the exact public URL Twilio called (we rebuild it from `PUBLIC_BASE_URL`, not from the proxy-internal URL) and all form params.
* WebSocket handshake: Twilio sends `X-Twilio-Signature` on the upgrade. The docs do not pin down the exact signed URL form for ConversationRelay, so we try the configured `wss://` URL and its `https://` twin (with and without a trailing slash) with empty params. Defense in depth: the TwiML (served only to signature-validated requests) carries a per-call HMAC token as a `<Parameter>`, checked on `setup`. A socket failing both is closed.

## 4. LLM

Anthropic Python SDK behind a small `LLM` protocol (`AnthropicLLM`, `ScriptedLLM` for tests/CI). Model from `LLM_MODEL` (default `claude-opus-5-5`, `effort` from `LLM_EFFORT`, default `low` for voice latency; optional `LLM_FAST=1` → `speed="fast"`). Streaming with tool use, prompt caching on the stable system block. The simulated patients in the eval use a cheaper model (`SIM_MODEL`, default `claude-haiku-5-5`), the agent under test always uses the production config.

Latency target: median < 900 ms, p95 < 1800 ms from the caller's `prompt` arriving to our first `text` token sent. Measured per turn and stored.

## 5. Safety

* Two independent layers: deterministic rules (negation-aware, idiom exceptions like "my heart is full of joy") and LLM `escalate` tool calls. Either can escalate; the higher tier wins.
* Tiers: `EMERGENCY` (scripted 911 instruction, 988 for suicidal statements, SMS now), `URGENT` (nurse callback within `URGENT_CALLBACK_HOURS`), `ROUTINE_FLAG` (next business day).
* Trend escalation across calls: weight gain (HF: ≥ 2 lb/day or ≥ 5 lb/week), worsening breathlessness or pain scores vs the previous call.
* Boundaries enforced in prompt and checked in eval: no diagnosis, no medication changes, never claims to be human.
* Synthetic data only; recording off; no PHI in logs; signatures validated; every money-costing endpoint rate-limited.

## 6. Judge access

* Inbound demo line → short intro, press 1/2/3 for a scenario patient (doing fine / getting worse with prior-call history / free talk), then the real check-in.
* `/call-me` page: consent checkbox, E.164 validation, per-IP and per-number rate limits, global daily cap, honeypot field.
* `/dashboard` public read-only (synthetic data), `/live` live call view via SSE.

## 7. Phases

1. Working end to end: inbound + outbound call, full flow, streaming, interrupts, escalation SMS, records, dashboard, deployed (Fly.io or Render, Docker).
2. Eval harness: ≥ 12 personas, ≥ 40 labeled scenarios, ≥ 300 simulated calls, metrics with Wilson/bootstrap CIs → `docs/EVAL.md`.
3. Self-critique → `docs/CRITIQUE.md`, fix weakest areas.
4. Re-evaluate, record before/after.
5. Submission polish: README, architecture write-up, demo script, Devpost text.
