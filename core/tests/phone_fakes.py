"""Fakes for hidagent's Phone and Screen, so tests need no board, no phone and no hidagent install."""

from __future__ import annotations

import asyncio
import itertools
import time

from embodied_ai_core.contracts import Command

SESSION = "s1"
_ids = itertools.count(1)


class FakeDevice:
    def __init__(self):
        self.connected, self.sent, self.fail = True, [], None

    async def send(self, line):
        if self.fail:
            raise self.fail
        self.sent.append(line)


class FakePhone:
    """Records gestures; hang=True makes the next gesture wait until cancelled (a stuck board)."""

    def __init__(self):
        self.device, self.done, self.hang, self.started = FakeDevice(), [], False, None

    async def _gesture(self, *call):
        if self.hang:
            self.started.set()
            try:
                await asyncio.sleep(3600)
            finally:
                self.done.append(("cut", *call))
        await self.device.send(call[0])
        self.done.append(call)

    async def tap(self, x, y, aim=False):
        await self._gesture("tap", x, y, aim)

    async def double_tap(self, x, y, aim=False):
        await self._gesture("double_tap", x, y, aim)

    async def swipe(self, x1, y1, x2, y2):
        await self._gesture("swipe", x1, y1, x2, y2)

    async def scroll(self, x, y, lines):
        await self._gesture("scroll", x, y, lines)


class FakeScreen:
    def __init__(self, frame=b"\xff\xd8jpeg", live=True, aspect=0.46):
        self.frame, self.live, self.aspect, self.updated = frame, live, aspect, time.time()


def command(kind="tap", session=SESSION, ttl_ms=2000, issued_ns=None, command_id=None, **params):
    params = params or {"x": 0.5, "y": 0.5}
    units = {k: "line" if k == "lines" else "norm" for k in params}
    return Command(command_id=command_id or f"c{next(_ids)}", task_id="IP-01", session_id=session, seq=0,
                   kind=kind, params=params, units=units, frame_id="screen", ttl_ms=ttl_ms,
                   issued_ns=time.monotonic_ns() if issued_ns is None else issued_ns)


