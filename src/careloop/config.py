"""Runtime configuration, read from environment variables (see .env.example)."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Public URL of this service, e.g. https://careloop.fly.dev (no trailing slash)
    public_base_url: str = "http://localhost:8000"

    # Twilio
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_api_key: str = ""
    twilio_api_secret: str = ""
    twilio_phone_number: str = ""  # E.164 caller ID / SMS sender
    twilio_messaging_service_sid: str = ""
    validate_twilio_signatures: bool = True
    # The per-call HMAC token is always required on the relay socket. The upgrade
    # signature is checked and logged; enforce it only once verified against live traffic.
    strict_ws_signature: bool = False

    # Care-team alerting
    nurse_alert_phone: str = ""  # E.164; empty -> alerts only in dashboard + log
    care_team_name: str = "the Riverside care team"
    urgent_callback_hours: int = 4

    # LLM
    anthropic_api_key: str = ""
    llm_provider: str = "anthropic"  # anthropic | scripted
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "low"
    llm_fast: bool = False
    llm_timeout_s: float = 8.0
    sim_model: str = "claude-haiku-5-5"

    # Voice (ConversationRelay)
    tts_provider: str = "ElevenLabs"
    tts_voice: str = "UgBBYS2sOqTuMpoF3BR0"
    stt_provider: str = "Deepgram"
    stt_model: str = "nova-3-general"
    interrupt_sensitivity: str = "medium"

    # Behaviour
    silence_reprompt_s: float = 9.0
    max_call_minutes: int = 12

    # Storage
    database_path: str = "data/runtime/careloop.db"

    # Abuse protection for the public call-me page
    callme_daily_cap: int = 60
    callme_per_ip_per_hour: int = 3
    callme_per_number_per_day: int = 2
    callme_allowed_prefixes: str = "+1"  # comma-separated E.164 prefixes

    # Secret for signing per-call relay tokens. Required in production.
    app_secret: str = "dev-only-change-me"

    @property
    def relay_ws_url(self) -> str:
        base = self.public_base_url.replace("https://", "wss://").replace("http://", "ws://")
        return f"{base}/relay"

    @property
    def twilio_configured(self) -> bool:
        return bool(self.twilio_account_sid and (self.twilio_auth_token or self.twilio_api_key))


@lru_cache
def get_settings() -> Settings:
    return Settings()
