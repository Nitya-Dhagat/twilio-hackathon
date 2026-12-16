"""Twilio request signature validation and per-call relay tokens."""

from __future__ import annotations

import hashlib
import hmac
import logging
from collections.abc import Mapping

from twilio.request_validator import RequestValidator

from careloop.config import Settings

log = logging.getLogger("careloop.security")


def validate_http(settings: Settings, path_and_query: str, params: Mapping[str, str], signature: str | None) -> bool:
    """Validate a Twilio webhook. The URL is rebuilt from PUBLIC_BASE_URL because we sit behind a proxy."""
    if not settings.validate_twilio_signatures:
        return True
    if not signature or not settings.twilio_auth_token:
        return False
    url = settings.public_base_url + path_and_query
    return RequestValidator(settings.twilio_auth_token).validate(url, dict(params), signature)


def validate_ws(settings: Settings, path_and_query: str, signature: str | None) -> bool:
    """Validate the X-Twilio-Signature on the WebSocket upgrade.

    The docs do not pin down which form of the URL is signed for ConversationRelay,
    so accept any of the equivalent forms (wss/https, with or without trailing slash).
    """
    if not settings.validate_twilio_signatures:
        return True
    if not signature or not settings.twilio_auth_token:
        return False
    v = RequestValidator(settings.twilio_auth_token)
    https = settings.public_base_url + path_and_query
    wss = https.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    for url in (wss, https, wss + "/", https + "/"):
        if v.validate(url, {}, signature):
            return True
    log.warning("websocket signature mismatch")
    return False


def sign_call_token(secret: str, call_id: str) -> str:
    return hmac.new(secret.encode(), f"relay:{call_id}".encode(), hashlib.sha256).hexdigest()[:32]


def verify_call_token(secret: str, call_id: str, token: str) -> bool:
    return hmac.compare_digest(sign_call_token(secret, call_id), token or "")
