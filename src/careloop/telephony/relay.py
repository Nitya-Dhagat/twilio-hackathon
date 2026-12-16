"""ConversationRelay WebSocket session: adapts Twilio messages to the agent core."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from careloop.agent.core import CheckInAgent, EndCall, Event, Speak
from careloop.service import CallEffects, CareLoopService
from careloop.telephony.security import validate_ws, verify_call_token

log = logging.getLogger("careloop.relay")

DEMO_DIGITS = {"1": "pt-margaret", "2": "pt-robert", "3": "pt-dolores", "4": "pt-james"}


class RelaySession:
    """One phone call. Owns the socket, the agent and the timers."""

    def __init__(self, ws: WebSocket, svc: CareLoopService) -> None:
        self.ws = ws
        self.svc = svc
        self.settings = svc.settings
        self.call_id = ""
        self.call: dict[str, Any] = {}
        self.agent: CheckInAgent | None = None
        self.fx: CallEffects | None = None
        self.turn_task: asyncio.Task[None] | None = None
        self.silence_task: asyncio.Task[None] | None = None
        self.end_task: asyncio.Task[None] | None = None
        self.prompt_at: float | None = None
        self.closed = False
        self.lobby = False  # inbound demo: waiting for a scenario choice
        self._send_lock = asyncio.Lock()

    # ------------------------------------------------------------ socket I/O

    async def send(self, msg: dict[str, Any]) -> None:
        if self.closed:
            return
        async with self._send_lock:
            try:
                await self.ws.send_text(json.dumps(msg))
            except (RuntimeError, WebSocketDisconnect):
                self.closed = True

    async def run(self) -> None:
        try:
            while True:
                raw = await self.ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                await self.handle(msg)
                if self.closed:
                    break
        except WebSocketDisconnect:
            pass
        finally:
            await self.shutdown()

    async def handle(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "setup":
            await self.on_setup(msg)
        elif kind == "prompt":
            if msg.get("last", True):
                await self.on_prompt(str(msg.get("voicePrompt", "")))
        elif kind == "interrupt":
            await self.on_interrupt(str(msg.get("utteranceUntilInterrupt", "")))
        elif kind == "dtmf":
            await self.on_dtmf(str(msg.get("digit", "")))
        elif kind == "error":
            log.warning("relay error call=%s: %s", self.call_id, msg.get("description"))
        # "info" and unknown types are ignored

    # ------------------------------------------------------------ handlers

    async def on_setup(self, msg: dict[str, Any]) -> None:
        params = msg.get("customParameters") or {}
        call_id, token = params.get("callId", ""), params.get("token", "")
        if not verify_call_token(self.settings.app_secret, call_id, token):
            log.warning("relay setup rejected: bad token")
            await self.send({"type": "end", "handoffData": json.dumps({"reason": "unauthorized"})})
            self.closed = True
            return
        call = self.svc.store.get_call(call_id)
        if call is None:
            self.closed = True
            return
        self.call_id, self.call = call_id, call
        self.svc.store.update_call(call_id, call_sid=msg.get("callSid"), status="in_progress")
        meta = json.loads(call.get("meta") or "{}")
        if meta.get("lobby"):
            self.lobby = True
            self.svc.bus.publish("state", call_id, {"phase": "lobby", "status": "in_progress", "risk": 0})
            self.arm_silence(extra_s=4.0)
            return
        await self.begin(call["patient_id"], greeting_spoken=True)

    async def begin(self, patient_id: str, greeting_spoken: bool) -> None:
        caller_hash = self.call.get("caller_hash")
        ctx = self.svc.build_context(patient_id, caller_hash)
        p = ctx.patient
        self.svc.store.update_call(self.call_id, patient_id=p.id, patient_name=f"{p.first_name} {p.last_name}",
                                   category=p.category.value, day=ctx.day_since_discharge)
        self.svc.bus.publish("started", self.call_id, {"patient": f"{p.first_name} {p.last_name}",
                                                       "category": p.category.value, "day": ctx.day_since_discharge})
        self.agent, self.fx = self.svc.create_agent(self.call_id, ctx)
        self.lobby = False
        await self.start_turn(self.agent.start(greeting_already_spoken=greeting_spoken))

    async def on_prompt(self, text: str) -> None:
        self.cancel_silence()
        self.prompt_at = time.perf_counter()
        if self.lobby:
            await self.begin("pt-margaret", greeting_spoken=False)
            return
        if not self.agent:
            return
        if self.turn_task and not self.turn_task.done():
            # Caller spoke again before we answered: drop the stale reply, keep their words.
            self.agent.on_interrupt("")
            await self.cancel_turn()
        await self.start_turn(self.agent.on_utterance(text))

    async def on_interrupt(self, heard: str) -> None:
        self.cancel_silence()
        if self.agent and not self.agent.ended:
            self.agent.on_interrupt(heard)
            await self.cancel_turn()

    async def on_dtmf(self, digit: str) -> None:
        self.cancel_silence()
        if self.lobby:
            await self.begin(DEMO_DIGITS.get(digit, "pt-margaret"), greeting_spoken=False)
            return
        if self.agent:
            await self.start_turn(self.agent.on_dtmf(digit))

    # ------------------------------------------------------------ turns

    async def start_turn(self, events: AsyncIterator[Event]) -> None:
        await self.cancel_turn()
        self.turn_task = asyncio.create_task(self._pump(events))

    async def cancel_turn(self) -> None:
        task, self.turn_task = self.turn_task, None
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _pump(self, events: AsyncIterator[Event]) -> None:
        spoken_words = 0
        try:
            async for ev in events:
                if isinstance(ev, Speak):
                    if self.prompt_at is not None and ev.text.strip():
                        log.info("call=%s first_token_ms=%.0f", self.call_id, (time.perf_counter() - self.prompt_at) * 1000)
                        self.prompt_at = None
                    spoken_words += len(ev.text.split())
                    await self.send({"type": "text", "token": ev.text, "last": ev.last,
                                     "interruptible": ev.interruptible})
                elif isinstance(ev, EndCall):
                    self.schedule_end(ev)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("turn failed call=%s", self.call_id)
            await self.send({"type": "text", "token": "Sorry, something went wrong on my end. A nurse will call you.",
                             "last": True})
            self.schedule_end(EndCall("system_error", after_s=5))
            return
        if self.agent and not self.agent.ended:
            # Playback continues after we send text; start the silence clock after it should be done.
            self.arm_silence(extra_s=spoken_words / 2.6)

    def schedule_end(self, ev: EndCall) -> None:
        if self.end_task:
            return
        self.cancel_silence()

        async def _end() -> None:
            await asyncio.sleep(ev.after_s + 0.5)
            await self.send({"type": "end", "handoffData": json.dumps({"reason": ev.reason})})
            self.closed = True

        self.end_task = asyncio.create_task(_end())

    # ------------------------------------------------------------ silence

    def arm_silence(self, extra_s: float = 0.0) -> None:
        self.cancel_silence()

        async def _wait() -> None:
            await asyncio.sleep(self.settings.silence_reprompt_s + extra_s)
            if self.lobby:
                await self.begin("pt-margaret", greeting_spoken=False)
            elif self.agent and not self.agent.ended:
                await self.start_turn(self.agent.on_silence())

        self.silence_task = asyncio.create_task(_wait())

    def cancel_silence(self) -> None:
        if self.silence_task and not self.silence_task.done() and self.silence_task is not asyncio.current_task():
            self.silence_task.cancel()
        self.silence_task = None

    # ------------------------------------------------------------ teardown

    async def shutdown(self) -> None:
        self.closed = True
        self.cancel_silence()
        if self.end_task and not self.end_task.done():
            self.end_task.cancel()
        await self.cancel_turn()
        if self.agent:
            await self.agent.on_disconnect()
        if self.call_id:
            await self.svc.finalize(self.call_id, self.agent, self.fx)


async def relay_endpoint(ws: WebSocket, svc: CareLoopService) -> None:
    path = ws.url.path + (f"?{ws.url.query}" if ws.url.query else "")
    sig_ok = validate_ws(svc.settings, path, ws.headers.get("x-twilio-signature"))
    if not sig_ok and svc.settings.strict_ws_signature:
        await ws.close(code=1008)
        return
    await ws.accept()
    await RelaySession(ws, svc).run()
