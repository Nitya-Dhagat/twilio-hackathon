"""ASGI entry point: `uvicorn careloop.main:app`."""

from careloop.web.app import create_app

app = create_app()
