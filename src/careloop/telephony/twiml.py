"""TwiML documents for ConversationRelay calls."""

from __future__ import annotations

from xml.sax.saxutils import quoteattr

from careloop.config import Settings
from careloop.synthetic import DEMO_PATIENTS

DEMO_INTRO = (
    "Welcome to the CareLoop demo. You'll play a made-up patient getting a check-in call after a hospital stay. "
    "Press 1 to be Margaret, born in 1948, who has heart failure. "
    "Press 2 to be Robert, born in 1956, home after hip surgery. "
    "Or just say hello to start as Margaret."
)


def _hints() -> str:
    words: set[str] = {"furosemide", "metoprolol", "lisinopril", "apixaban", "oxycodone", "albuterol",
                       "tiotropium", "prednisone", "metformin", "insulin", "incision", "nitroglycerin",
                       "Margaret", "Robert", "Dolores", "James", "inhaler", "swelling", "pillows"}
    for p in DEMO_PATIENTS.values():
        words.update(m.name.split()[0] for m in p.medications)
    return ",".join(sorted(words))


def conversation_relay_twiml(settings: Settings, *, call_id: str, token: str, welcome: str,
                             dtmf: bool = True) -> str:
    attrs = {
        "url": settings.relay_ws_url,
        "welcomeGreeting": welcome,
        "welcomeGreetingInterruptible": "speech",
        "language": "en-US",
        "ttsProvider": settings.tts_provider,
        "voice": settings.tts_voice,
        "transcriptionProvider": settings.stt_provider,
        "speechModel": settings.stt_model,
        "interruptible": "any",
        "interruptSensitivity": settings.interrupt_sensitivity,
        "dtmfDetection": "true" if dtmf else "false",
        "hints": _hints(),
    }
    if settings.tts_provider.lower() == "elevenlabs":
        attrs["elevenlabsTextNormalization"] = "off"
    attr_xml = " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items() if v)
    action = quoteattr(f"{settings.public_base_url}/twilio/connect-action")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"<Response><Connect action={action}><ConversationRelay {attr_xml}>"
        f'<Parameter name="callId" value={quoteattr(call_id)}/>'
        f'<Parameter name="token" value={quoteattr(token)}/>'
        "</ConversationRelay></Connect></Response>"
    )


def say_and_hangup(text: str) -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?><Response><Say>{text}</Say><Hangup/></Response>'


EMPTY = '<?xml version="1.0" encoding="UTF-8"?><Response/>'
