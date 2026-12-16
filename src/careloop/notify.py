"""Care-team alerting over SMS (Twilio Programmable Messaging)."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from careloop.config import Settings

log = logging.getLogger("careloop.notify")


class Notifier(Protocol):
    async def send(self, to: str, body: str) -> str: ...


class LogNotifier:
    """Used when Twilio or the nurse phone is not configured, and in tests."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    async def send(self, to: str, body: str) -> str:
        self.sent.append((to, body))
        log.info("ALERT (not sent by SMS) to=%s body=%s", to or "-", body)
        return "logged"


class TwilioSMSNotifier:
    def __init__(self, settings: Settings) -> None:
        from twilio.rest import Client

        s = settings
        if s.twilio_api_key and s.twilio_api_secret:
            self.client = Client(s.twilio_api_key, s.twilio_api_secret, s.twilio_account_sid)
        else:
            self.client = Client(s.twilio_account_sid, s.twilio_auth_token)
        self.from_number = s.twilio_phone_number
        self.messaging_service_sid = s.twilio_messaging_service_sid

    async def send(self, to: str, body: str) -> str:
        def _send() -> str:
            kwargs = {"to": to, "body": body}
            if self.messaging_service_sid:
                kwargs["messaging_service_sid"] = self.messaging_service_sid
            else:
                kwargs["from_"] = self.from_number
            msg = self.client.messages.create(**kwargs)
            return f"sent:{msg.sid}"

        try:
            return await asyncio.wait_for(asyncio.to_thread(_send), timeout=10)
        except Exception as exc:  # never let alerting failures break the call
            log.exception("SMS send failed")
            return f"failed:{type(exc).__name__}"
