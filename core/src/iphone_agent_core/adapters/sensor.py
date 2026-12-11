"""Sensor adapter: the AirPlay mirror of the phone screen (hidagent's Screen) as a core Sensor.

Takes any object with Screen's fields: ``frame`` (latest JPEG or None), ``updated`` (time.time() of its
arrival on this Mac), ``live`` and ``aspect``. Screen fills them from its own reader thread, so reading
here needs no event loop.

Times: ``captured_ns`` is the frame's arrival on this Mac by the wall clock (clock_id "mac-wall"); the
phone's own capture time is not available over AirPlay. ``received_ns`` is this process's monotonic
clock. Do not subtract one from the other.

Validity: AirPlay sends no frames while the screen is still, so an old frame can still be the current
screen; ``live`` (receiver running, phone connected or a frame within 90 s) decides validity, and the
payload carries ``frame_age_s`` for callers that need a fresh picture after an action.
"""

from __future__ import annotations

import time
from typing import Any

from embodied_ai_core.contracts import Health, HealthStatus, Observation

POLL_S = 0.05


class ScreenSensor:
    source_id = "airplay-screen"
    clock_id = "mac-wall"

    def __init__(self, screen: Any, *, session_id: str) -> None:
        self.screen, self.session_id = screen, session_id
        self._seq, self._last_updated = 0, None

    def read(self, timeout_s: float) -> Observation:
        """The newest frame, waiting up to ``timeout_s`` for one if there is none yet."""
        if not timeout_s > 0:
            raise ValueError("timeout_s must be > 0")
        deadline = time.monotonic() + timeout_s
        while self.screen.frame is None and time.monotonic() < deadline:
            time.sleep(POLL_S)
        frame, updated, live = self.screen.frame, self.screen.updated, self.screen.live
        received = time.monotonic_ns()
        if frame is None or not live:
            return Observation(source_id=self.source_id, session_id=self.session_id, seq=self._seq,
                               captured_ns=0, received_ns=received, clock_id=self.clock_id, valid=False,
                               invalid_reason="no frame" if frame is None else "screen mirroring not live")
        if updated != self._last_updated:  # a new frame: seq moves, so a frozen stream shows as a still seq
            self._seq, self._last_updated = self._seq + 1, updated
        aspect = self.screen.aspect
        payload = {"jpeg": frame, "aspect": aspect, "orientation": "landscape" if aspect > 1 else "portrait",
                   "frame_age_s": round(max(time.time() - updated, 0.0), 3)}
        return Observation(source_id=self.source_id, session_id=self.session_id, seq=self._seq,
                           captured_ns=int(updated * 1e9), received_ns=received, clock_id=self.clock_id,
                           payload=payload)

    def health(self) -> Health:
        now = time.monotonic_ns()
        if self.screen.frame is None:
            return Health(status=HealthStatus.FAILED, checked_ns=now, detail="no frame yet")
        if not self.screen.live:
            return Health(status=HealthStatus.FAILED, checked_ns=now, detail="screen mirroring not live")
        if self.screen.aspect > 1:
            return Health(status=HealthStatus.DEGRADED, checked_ns=now,
                          detail="landscape frame: coordinates are for portrait")
        return Health(status=HealthStatus.OK, checked_ns=now)


Sensor = ScreenSensor  # the name the project template and contract tests use
