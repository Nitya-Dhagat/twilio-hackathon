# Decision log

One line per non-obvious decision, with the reason.

- **ConversationRelay over Twilio Agent Connect.** TAC (GA May 2026) runs voice on ConversationRelay anyway and adds hosted memory and channels we don't need; we need direct control of turns, barge-in and safety, and an offline-runnable core for the eval harness.
- **Code owns the call structure, the LLM owns the words.** Phases, turn budgets, identity check, consent and emergency scripts are deterministic; the model writes the conversational lines. This makes the call testable and keeps safety off the model's critical path.
- **Deterministic red-flag rules run before the LLM on every utterance.** An emergency gets a scripted 911/988 line with zero model latency and no dependency on model behavior; the LLM's own `escalate` tool is a second, independent layer.
- **Emergency speech is sent with `interruptible: false`.** A caller talking over the agent must still hear the 911 instruction.
- **Physical emergencies end the call after the 911 line; suicidal statements do not.** Hanging up frees the line to dial 911; for 988 cases the agent stays on for up to two supportive turns.
- **No auto-transfer to 988 or 911.** Judges will test crisis phrases; auto-dialing real crisis lines from a demo would misuse them.
- **Append-only message history.** Interruptions and scripted speech are added as bracketed system notes in the next user turn instead of editing earlier assistant messages, so prompt caching and preserved thinking blocks stay valid.
- **Speak first, tools after; tool results ride along with the next user turn.** Avoids a second model round trip per turn; a continuation call happens only if the model returned tools without words.
- **Default model `claude-opus-5-5` at effort `low`, configurable via `LLM_MODEL` / `LLM_EFFORT` / `LLM_FAST`.** Thinking cannot be disabled on Opus 5.5, so low effort is the latency lever; switching to a faster model is a one-variable change once latency is measured on real calls.
- **Strict tool schemas (`strict: true`), no eager input streaming.** Tool inputs are tiny, so validated, complete inputs are worth more than streaming them.
- **We normalize text for TTS ourselves and set `elevenlabsTextNormalization="off"`.** Twilio docs say off is lower latency; our normalizer handles numbers, dates, times, doses and 911/988.
- **`interruptSensitivity="medium"`.** Fewer false barge-ins from TV and background noise in elderly patients' homes.
- **Our own silence timer.** ConversationRelay sends no prompt on silence and `speechTimeout` only starts after speech; the timer starts after the estimated playback time of our last reply.
- **Per-call HMAC token in a TwiML `<Parameter>`, required on the relay socket; upgrade signature logged but not enforced by default.** The docs don't fix which URL form is signed for the WebSocket upgrade; a wrong guess would drop every judge call. The token is only ever delivered in signature-validated TwiML. Enforce with `STRICT_WS_SIGNATURE=true` once verified on live traffic.
- **Caller numbers are stored only as salted hashes.** Enough for rate limits and cross-call memory, useless if leaked.
- **Cross-call memory keyed on (demo patient, caller hash).** A judge who calls twice hears the agent remember their first call: the continuity feature, demonstrable with synthetic data.
- **Identity = birth year (+ name if offered), parsed deterministically.** Spoken years like "nineteen forty-eight" are parsed in code; two wrong years end the call with no health information disclosed.
- **SQLite with a single lock, one service.** Each query is sub-millisecond and a hackathon demo is one machine; no extra infra to fail.
- **Fly.io with `auto_stop_machines = off` and `min_machines_running = 1`.** A cold start during a judge's call would be fatal; a stable `wss://` URL is required.
- **SMS is fire-and-forget from the call's point of view, with status written back.** The caller never waits on the Messaging API; the dashboard shows whether the alert was sent.
