"""Actuator adapter: the ESP32-S3 HID board, driven through hidagent's Phone, as a core Actuator.

The adapter does not import hidagent: it takes any object with Phone's async methods (tap, double_tap,
swipe, scroll) and a ``device`` with ``connected`` and ``async send(line)``. hidagent runs on asyncio,
core's Protocol is synchronous, so every call is handed to an event loop: the server's own loop (pass
``loop``), or a private one on a daemon thread. Never call submit()/stop() from inside that loop's thread.

What a result means:
- Ack(accepted=True): passed the gate (whitelist, units, limits, TTL, session, not stopped, board linked).
- COMPLETED: the board answered "ok" to every step of the gesture. It is not proof the phone did what was
  meant (a tap can land on the wrong spot); that needs a new screen observation and a Verifier.
- UNKNOWN: the gesture was cut off (timeout, link lost, stop): some steps may have run. Never success,
  and never re-sent blindly.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from collections.abc import Callable, Coroutine
from typing import Any

from embodied_ai_core.contracts import (
    Ack,
    ActionStatus,
    Command,
    CommandSpec,
    ExecutionResult,
    check_command,
)

from ..config import SafetyConfig, load_safety_config

log = logging.getLogger(__name__)

# kind → {param: which limit in config/safety.toml bounds it}
KINDS: dict[str, dict[str, str]] = {
    "tap": {"x": "x", "y": "y"},
    "double_tap": {"x": "x", "y": "y"},
    "swipe": {"x1": "x", "y1": "y", "x2": "x", "y2": "y"},
    "scroll": {"x": "x", "y": "y", "lines": "lines"},
}
EXEC_TIMEOUT_S = 20.0  # a precise tap is 1-3 s, three aim rounds and a re-home well under 10 s
STOP_TIMEOUT_S = 3.0


def command_specs(cfg: SafetyConfig) -> dict[str, CommandSpec]:
    """The whitelist: every kind with its parameters bounded by the config limits."""
    return {kind: CommandSpec(kind=kind, params={p: cfg.limits[lim] for p, lim in params.items()},
                              max_ttl_ms=cfg.command_ttl_ms)
            for kind, params in KINDS.items()}


class PhoneActuator:
    def __init__(self, phone: Any, *, session_id: str, loop: asyncio.AbstractEventLoop | None = None,
                 config: SafetyConfig | None = None, clock: Callable[[], int] = time.monotonic_ns,
                 exec_timeout_s: float = EXEC_TIMEOUT_S) -> None:
        self.phone, self.session_id, self._clock, self.exec_timeout_s = phone, session_id, clock, exec_timeout_s
        self.specs = command_specs(config or load_safety_config())
        if loop is None:  # standalone: a private loop on a daemon thread
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="phone-actuator", daemon=True).start()
        self._loop = loop
        self._results: dict[str, ExecutionResult] = {}
        self._state = threading.Lock()  # results and flags; never held while the board works
        self._busy = threading.Lock()   # one gesture at a time
        self._running: concurrent.futures.Future | None = None
        self.stopped, self.stop_reason = False, None
        self.stop_confirmed: bool | None = None  # did the board answer the release; None = not stopped yet

    # ---- core Protocol ----------------------------------------------------------------------------

    def submit(self, cmd: Command) -> Ack:
        with self._state:
            prior = self._results.get(cmd.command_id)
            if prior is not None:  # duplicate command_id: never executed twice
                if prior.status is ActionStatus.REJECTED:
                    return Ack(command_id=cmd.command_id, accepted=False, reason=prior.reason or "rejected")
                return Ack(command_id=cmd.command_id, accepted=True, reason="duplicate; not re-executed")
            reason = self._precheck(cmd)
            if reason:
                self._results[cmd.command_id] = ExecutionResult(
                    command_id=cmd.command_id, status=ActionStatus.REJECTED, reason=reason)
                log.info("rejected %s %s: %s", cmd.kind, cmd.command_id, reason)
                return Ack(command_id=cmd.command_id, accepted=False, reason=reason)
            started = self._clock()
            self._results[cmd.command_id] = ExecutionResult(
                command_id=cmd.command_id, status=ActionStatus.RUNNING, started_ns=started)
        with self._busy:
            if self.stopped:  # stop() came while waiting for the previous gesture
                self._finish(cmd, started, ActionStatus.REJECTED, "stopped (latched)")
                return Ack(command_id=cmd.command_id, accepted=False, reason="stopped (latched)")
            status, reason = self._execute(cmd)
            self._finish(cmd, started, status, reason)
        return Ack(command_id=cmd.command_id, accepted=True)

    def status(self, command_id: str) -> ExecutionResult:
        with self._state:
            return self._results.get(command_id) or ExecutionResult(
                command_id=command_id, status=ActionStatus.UNKNOWN, reason="no record")

    def stop(self, reason: str) -> None:
        """Idempotent and latched: cut off the running gesture, let go of the button, reject everything
        after. Does not take _busy, so it is not stuck behind a gesture. Whether the board really let go
        is in stop_confirmed (the firmware also lets go on its own when the link drops)."""
        with self._state:
            if not self.stopped:
                self.stopped, self.stop_reason = True, reason
                log.warning("stop: %s", reason)
            running = self._running
        if running is not None:
            running.cancel()  # hidagent's drag releases the button in its finally
        try:
            self._call(self.phone.device.send("release"), STOP_TIMEOUT_S)
            self.stop_confirmed = True
        except Exception as e:  # noqa: BLE001 - stop must never raise
            self.stop_confirmed = False
            log.error("stop: the board did not confirm the release: %r", e)

    # ---- not in the Protocol ----------------------------------------------------------------------

    def reset(self, *, human_confirmed: bool) -> None:
        """Lift the stop latch. Only a person who checked the phone may do this."""
        if not human_confirmed:
            raise PermissionError("reset requires explicit human confirmation")
        with self._state:
            self.stopped, self.stop_reason, self.stop_confirmed = False, None, None

    # ---- internals --------------------------------------------------------------------------------

    def _precheck(self, cmd: Command) -> str | None:
        if self.stopped:
            return "stopped (latched)"
        if _in_loop_thread(self._loop):
            return "called from inside the actuator's event loop: it would deadlock"
        decision = check_command(cmd, self.specs, now_ns=self._clock(), session_id=self.session_id)
        if not decision.allowed:
            return decision.reason or "rejected by the gate"
        if cmd.kind == "scroll" and cmd.params["lines"] != int(cmd.params["lines"]):
            return "lines must be a whole number"
        device = getattr(self.phone, "device", None)
        if device is None or not device.connected:
            return "board not connected"
        return None

    def _gesture(self, cmd: Command) -> Coroutine[Any, Any, None]:
        p = cmd.params
        match cmd.kind:
            case "tap": return self.phone.tap(p["x"], p["y"], aim=True)
            case "double_tap": return self.phone.double_tap(p["x"], p["y"], aim=True)
            case "swipe": return self.phone.swipe(p["x1"], p["y1"], p["x2"], p["y2"])
            case "scroll": return self.phone.scroll(p["x"], p["y"], int(p["lines"]))
        raise ValueError(f"no gesture for {cmd.kind!r}")  # the whitelist keeps this unreachable

    def _execute(self, cmd: Command) -> tuple[ActionStatus, str | None]:
        try:
            self._call(self._gesture(cmd), self.exec_timeout_s, track=True)
        except concurrent.futures.CancelledError:
            return ActionStatus.UNKNOWN, "cut off by stop; part of the gesture may have run"
        except TimeoutError:
            return ActionStatus.UNKNOWN, f"no answer within {self.exec_timeout_s} s; part may have run"
        except Exception as e:  # noqa: BLE001 - link lost mid-gesture etc.: outcome unknown
            return ActionStatus.UNKNOWN, f"{type(e).__name__}: {e}"
        return ActionStatus.COMPLETED, None

    def _call(self, coro: Coroutine[Any, Any, Any], timeout_s: float, track: bool = False) -> Any:
        if _in_loop_thread(self._loop):
            coro.close()
            raise RuntimeError("PhoneActuator called from inside its event loop's thread: it would deadlock")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        if track:
            self._running = future
        try:
            return future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError from None
        finally:
            if track:
                self._running = None

    def _finish(self, cmd: Command, started: int, status: ActionStatus, reason: str | None) -> None:
        with self._state:
            self._results[cmd.command_id] = ExecutionResult(
                command_id=cmd.command_id, status=status, started_ns=started, ended_ns=self._clock(),
                reason=reason)


def _in_loop_thread(loop: asyncio.AbstractEventLoop) -> bool:
    try:
        return asyncio.get_running_loop() is loop
    except RuntimeError:
        return False


Actuator = PhoneActuator  # the name the project template and contract tests use
