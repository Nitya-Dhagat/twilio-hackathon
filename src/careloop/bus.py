"""In-process pub/sub for the live dashboard (Server-Sent Events)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any


class EventBus:
    def __init__(self, max_queue: int = 500) -> None:
        self._subs: set[asyncio.Queue[str]] = set()
        self._max = max_queue

    def subscribe(self) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=self._max)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[str]) -> None:
        self._subs.discard(q)

    def publish(self, kind: str, call_id: str, data: dict[str, Any]) -> None:
        payload = json.dumps({"kind": kind, "call_id": call_id, "ts": time.time(), **data}, default=str)
        for q in list(self._subs):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:  # slow consumer: drop it rather than block a phone call
                self._subs.discard(q)
