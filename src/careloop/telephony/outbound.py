"""Outbound check-in calls via the Twilio REST API."""

from __future__ import annotations

import asyncio
import re

from careloop.agent.core import greeting_for
from careloop.config import Settings
from careloop.service import CareLoopService
from careloop.store import hash_value
from careloop.telephony.security import sign_call_token
from careloop.telephony.twiml import conversation_relay_twiml

E164 = re.compile(r"^\+[1-9]\d{7,14}$")


def normalize_phone(raw: str, default_cc: str = "+1") -> str | None:
    digits = re.sub(r"[^\d+]", "", raw or "")
    if not digits:
        return None
    if not digits.startswith("+"):
        digits = (default_cc + digits) if len(digits) == 10 else "+" + digits
    return digits if E164.match(digits) else None


def _client(settings: Settings):
    from twilio.rest import Client

    if settings.twilio_api_key and settings.twilio_api_secret:
        return Client(settings.twilio_api_key, settings.twilio_api_secret, settings.twilio_account_sid)
    return Client(settings.twilio_account_sid, settings.twilio_auth_token)


async def place_checkin_call(svc: CareLoopService, to: str, patient_id: str = "pt-margaret") -> str:
    """Create the call record, then dial. Returns our call id."""
    s = svc.settings
    caller_hash = hash_value(to, s.app_secret)
    ctx = svc.build_context(patient_id, caller_hash)
    p = ctx.patient
    call_id = svc.store.create_call(patient_id=p.id, patient_name=f"{p.first_name} {p.last_name}",
                                    category=p.category.value, day=ctx.day_since_discharge,
                                    direction="outbound", caller_hash=caller_hash)
    twiml = conversation_relay_twiml(s, call_id=call_id, token=sign_call_token(s.app_secret, call_id),
                                     welcome=greeting_for(ctx))

    def _dial() -> str:
        call = _client(s).calls.create(
            to=to,
            from_=s.twilio_phone_number,
            twiml=twiml,
            status_callback=f"{s.public_base_url}/twilio/call-status",
            status_callback_event=["initiated", "ringing", "answered", "completed"],
            timeout=30,
            time_limit=s.max_call_minutes * 60,
        )
        return call.sid

    sid = await asyncio.to_thread(_dial)
    svc.store.update_call(call_id, call_sid=sid, status="dialing")
    return call_id
