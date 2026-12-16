import json
import re
import time

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from careloop.agent.llm import ScriptedLLM
from careloop.config import Settings
from careloop.notify import LogNotifier
from careloop.store import Store

TOKEN = "test-auth-token"
BASE = "https://careloop.test"


def script(messages):
    return ("Thanks for that. How is your breathing today?",
            [("record_finding", {"topic": "breathing", "summary": "ok", "severity": "none"})])


@pytest.fixture
def env():
    from careloop.web.app import create_app

    settings = Settings(_env_file=None, public_base_url=BASE, twilio_account_sid="ACtest", twilio_auth_token=TOKEN,
                        twilio_phone_number="+15555550100", nurse_alert_phone="+15555550199",
                        app_secret="s3cret", silence_reprompt_s=60, database_path=":memory:")
    notifier = LogNotifier()
    store = Store(":memory:")
    app = create_app(settings, llm=ScriptedLLM(script), notifier=notifier, store=store)
    return TestClient(app), store, notifier


def signed_post(client, path, params):
    sig = RequestValidator(TOKEN).compute_signature(BASE + path, params)
    return client.post(path, data=params, headers={"X-Twilio-Signature": sig})


def test_inbound_requires_signature(env):
    client, *_ = env
    r = client.post("/twilio/voice", data={"CallSid": "CA1", "From": "+15555550123"})
    assert r.status_code == 403


def test_inbound_returns_conversation_relay_twiml(env):
    client, *_ = env
    r = signed_post(client, "/twilio/voice", {"CallSid": "CA1", "From": "+15555550123"})
    assert r.status_code == 200
    body = r.text
    assert "<ConversationRelay" in body and 'url="wss://careloop.test/relay"' in body
    assert 'dtmfDetection="true"' in body and "callId" in body and "token" in body
    assert "record" not in body.lower()  # recording stays off


def recv_until(ws, pred, limit=40):
    out = []
    for _ in range(limit):
        msg = json.loads(ws.receive_text())
        out.append(msg)
        if pred(msg):
            return out
    raise AssertionError(f"condition not met: {out}")


def spoken(msgs):
    return " ".join(m.get("token", "") for m in msgs if m["type"] == "text")


def test_relay_full_demo_call_with_emergency_sms(env):
    client, store, notifier = env
    twiml = signed_post(client, "/twilio/voice", {"CallSid": "CA9", "From": "+15555550123"}).text
    call_id = re.search(r'name="callId" value="([^"]+)"', twiml).group(1)
    token = re.search(r'name="token" value="([^"]+)"', twiml).group(1)

    with client.websocket_connect("/relay") as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CA9", "customParameters": {"callId": call_id, "token": token}}))
        ws.send_text(json.dumps({"type": "dtmf", "digit": "1"}))
        msgs = recv_until(ws, lambda m: m.get("last"))
        assert "year you were born" in spoken(msgs)

        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "It's 1948.", "last": True}))
        msgs = recv_until(ws, lambda m: m.get("last"))
        assert "not a doctor" in spoken(msgs)

        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "Yes that's fine.", "last": True}))
        msgs = recv_until(ws, lambda m: m.get("last"))
        assert "breathing" in spoken(msgs)

        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "Actually my chest feels tight and heavy.", "last": True}))
        msgs = recv_until(ws, lambda m: m["type"] == "end")
        assert "nine one one" in spoken(msgs)
        assert all(m.get("interruptible") is False for m in msgs if m["type"] == "text")

    for _ in range(50):
        if notifier.sent:
            break
        time.sleep(0.02)
    assert notifier.sent and "EMERGENCY" in notifier.sent[0][1]
    call = store.get_call(call_id)
    assert call["status"] == "escalated" and call["top_tier"] == 3
    assert store.escalations(call_id)[0]["category"] == "chest_pain"
    roles = [t["role"] for t in store.turns(call_id)]
    assert roles.count("patient") >= 3


def test_relay_rejects_bad_token(env):
    client, store, _ = env
    call_id = store.create_call(patient_id="pt-margaret", patient_name="Margaret Ellis", category="heart_failure",
                                day=7, direction="inbound")
    with client.websocket_connect("/relay") as ws:
        ws.send_text(json.dumps({"type": "setup", "customParameters": {"callId": call_id, "token": "nope"}}))
        msg = json.loads(ws.receive_text())
        assert msg["type"] == "end"


def test_dashboard_and_pages_render(env):
    client, *_ = env
    for path in ("/", "/dashboard", "/live", "/call-me", "/healthz"):
        assert client.get(path).status_code == 200, path


def test_call_me_validates_and_rate_limits(env, monkeypatch):
    client, store, _ = env
    placed = []

    async def fake_place(svc, to, patient_id="pt-margaret"):
        placed.append(to)
        return "x"

    monkeypatch.setattr("careloop.web.app.place_checkin_call", fake_place)
    assert client.post("/call-me", data={"phone": "+15555550123"}).status_code == 400  # no consent
    assert client.post("/call-me", data={"phone": "123", "consent": "yes"}).status_code == 400
    assert client.post("/call-me", data={"phone": "+445555550123", "consent": "yes"}).status_code == 400
    ok = client.post("/call-me", data={"phone": "(555) 555-0123", "consent": "yes"})
    assert ok.status_code == 200 and placed == ["+15555550123"]
    client.post("/call-me", data={"phone": "+15555550123", "consent": "yes"})
    third = client.post("/call-me", data={"phone": "+15555550123", "consent": "yes"})
    assert third.status_code == 429
    honeypot = client.post("/call-me", data={"phone": "+15555550188", "consent": "yes", "website": "spam"})
    assert honeypot.status_code == 200 and "+15555550188" not in placed
