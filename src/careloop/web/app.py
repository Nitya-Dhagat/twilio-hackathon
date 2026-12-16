"""FastAPI application: Twilio webhooks, relay socket, call-me page and nurse dashboard."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from careloop.agent.llm import LLM
from careloop.bus import EventBus
from careloop.config import Settings, get_settings
from careloop.models import Tier
from careloop.notify import Notifier
from careloop.service import CareLoopService
from careloop.store import Store, hash_value
from careloop.synthetic import DEMO_PATIENTS
from careloop.telephony import twiml as tw
from careloop.telephony.outbound import normalize_phone, place_checkin_call
from careloop.telephony.relay import relay_endpoint
from careloop.telephony.security import sign_call_token, validate_http

log = logging.getLogger("careloop.web")
HERE = Path(__file__).parent
TIER_NAMES = {int(t): t.name.replace("_FLAG", "") for t in Tier}


def create_app(settings: Settings | None = None, *, llm: LLM | None = None,
               notifier: Notifier | None = None, store: Store | None = None) -> FastAPI:
    settings = settings or get_settings()
    store = store or Store(settings.database_path)
    store.seed_if_empty()
    svc = CareLoopService(settings, store, EventBus(), notifier=notifier, llm=llm)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        yield

    app = FastAPI(title="CareLoop", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.svc = svc
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals.update(tier_name=lambda t: TIER_NAMES.get(int(t or 0), "NONE"),
                                 fmt_ts=lambda ts: time.strftime("%b %d %H:%M", time.localtime(ts)) if ts else "",
                                 demo_number=settings.twilio_phone_number)

    async def twilio_form(request: Request) -> dict[str, str]:
        form = await request.form()
        params = {k: str(v) for k, v in form.items()}
        path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        if not validate_http(settings, path, params, request.headers.get("x-twilio-signature")):
            raise HTTPException(status_code=403, detail="invalid signature")
        return params

    def xml(body: str) -> Response:
        return Response(content=body, media_type="application/xml")

    # ------------------------------------------------------------ Twilio webhooks

    @app.post("/twilio/voice")
    async def inbound_voice(request: Request) -> Response:
        params = await twilio_form(request)
        active = len(store.active_calls())
        if active >= 20:
            return xml(tw.say_and_hangup("The CareLoop demo line is busy right now. Please try again in a few minutes."))
        caller = params.get("From", "")
        p = DEMO_PATIENTS["pt-margaret"]
        call_id = store.create_call(patient_id=p.id, patient_name=f"{p.first_name} {p.last_name}",
                                    category=p.category.value, day=7, direction="inbound",
                                    caller_hash=hash_value(caller, settings.app_secret) if caller else None,
                                    meta={"lobby": True})
        store.update_call(call_id, call_sid=params.get("CallSid"))
        return xml(tw.conversation_relay_twiml(settings, call_id=call_id,
                                               token=sign_call_token(settings.app_secret, call_id),
                                               welcome=tw.DEMO_INTRO))

    @app.post("/twilio/connect-action")
    async def connect_action(request: Request) -> Response:
        params = await twilio_form(request)
        if params.get("SessionStatus") == "failed":
            log.error("relay session failed: %s %s", params.get("ErrorCode"), params.get("ErrorMessage"))
            call = store.find_call_by_sid(params.get("CallSid", ""))
            if call and call["status"] in ("in_progress", "dialing", "pending"):
                store.update_call(call["id"], status="interrupted", retry_at=time.time() + 7200)
        return xml(tw.EMPTY)

    @app.post("/twilio/call-status")
    async def call_status(request: Request) -> Response:
        params = await twilio_form(request)
        call = store.find_call_by_sid(params.get("CallSid", ""))
        status = params.get("CallStatus", "")
        if call and status in ("busy", "failed", "no-answer", "canceled") and call["status"] in ("dialing", "pending"):
            store.update_call(call["id"], status=f"not_reached:{status}", retry_at=time.time() + 3 * 3600,
                              ended_at=time.time())
            svc.bus.publish("ended", call["id"], {"status": status})
        return xml(tw.EMPTY)

    @app.websocket("/relay")
    async def relay(ws: WebSocket) -> None:
        await relay_endpoint(ws, svc)

    # ------------------------------------------------------------ public pages

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "home.html", {"latency": store.latency_stats()})

    @app.get("/call-me", response_class=HTMLResponse)
    async def call_me_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "call_me.html", {"message": None, "ok": False})

    @app.post("/call-me", response_class=HTMLResponse)
    async def call_me(request: Request, phone: str = Form(""), consent: str = Form(""),
                      patient: str = Form("pt-margaret"), website: str = Form("")) -> HTMLResponse:
        def page(msg: str, ok: bool = False, code: int = 200) -> HTMLResponse:
            return templates.TemplateResponse(request, "call_me.html", {"message": msg, "ok": ok}, status_code=code)

        if website:  # honeypot field, invisible to humans
            return page("Thanks!", ok=True)
        if consent != "yes":
            return page("Please tick the consent box so we can call you.", code=400)
        to = normalize_phone(phone)
        prefixes = [p.strip() for p in settings.callme_allowed_prefixes.split(",") if p.strip()]
        if not to or (prefixes and not any(to.startswith(p) for p in prefixes)):
            return page("Please enter a valid phone number in a supported country (for example +1 415 555 0100).", code=400)
        if patient not in ("pt-margaret", "pt-robert"):
            patient = "pt-margaret"
        if not settings.twilio_configured or not settings.twilio_phone_number:
            return page("Outbound calling is not configured on this server yet.", code=503)
        ip = request.headers.get("fly-client-ip") or (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
                                                      or (request.client.host if request.client else "?"))
        nh, ih = hash_value(to, settings.app_secret), hash_value(ip, settings.app_secret)
        counts = store.callme_counts(nh, ih)
        if counts["day"] >= settings.callme_daily_cap:
            return page("The demo has reached today's call limit. Please call the demo number instead.", code=429)
        if counts["ip_hour"] >= settings.callme_per_ip_per_hour or counts["number_day"] >= settings.callme_per_number_per_day:
            return page("You've reached the call limit for now. Please try again later, or call the demo number.", code=429)
        store.record_callme(nh, ih)
        try:
            await place_checkin_call(svc, to, patient)
        except Exception:
            log.exception("outbound call failed")
            return page("Sorry, we couldn't place the call. Please try the demo number instead.", code=502)
        return page("Calling you now. Pick up and answer as the patient.", ok=True)

    # ------------------------------------------------------------ dashboard

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "dashboard.html", {
            "queue": store.queue(), "escalations": store.recent_escalations(12), "latency": store.latency_stats()})

    @app.get("/calls/{call_id}", response_class=HTMLResponse)
    async def call_detail(request: Request, call_id: str) -> HTMLResponse:
        call = store.get_call(call_id)
        if not call or call["direction"] == "sim":
            raise HTTPException(404)
        return templates.TemplateResponse(request, "call.html", {
            "call": call, "turns": store.turns(call_id), "findings": store.findings(call_id),
            "escalations": store.escalations(call_id)})

    @app.get("/live", response_class=HTMLResponse)
    async def live(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "live.html", {})

    @app.get("/api/calls/{call_id}")
    async def call_json(call_id: str) -> JSONResponse:
        call = store.get_call(call_id)
        if not call or call["direction"] == "sim":
            raise HTTPException(404)
        return JSONResponse({"call": call, "turns": store.turns(call_id), "findings": store.findings(call_id),
                             "escalations": store.escalations(call_id)})

    @app.get("/api/active")
    async def active() -> JSONResponse:
        return JSONResponse({"calls": store.active_calls()})

    @app.get("/events")
    async def events(request: Request) -> StreamingResponse:
        q = svc.bus.subscribe()

        async def stream():
            try:
                yield "retry: 2000\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        payload = await asyncio.wait_for(q.get(), timeout=15)
                        yield f"data: {payload}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                svc.bus.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "twilio": settings.twilio_configured, "llm_model": settings.llm_model,
                "sms": type(svc.notifier).__name__}

    @app.get("/robots.txt")
    async def robots() -> Response:
        return Response("User-agent: *\nDisallow: /\n", media_type="text/plain")

    return app
