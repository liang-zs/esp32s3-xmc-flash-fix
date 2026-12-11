"""Controller adapter: state + goal → bounded Command. Never touches hardware."""

from __future__ import annotations

from embodied_ai_core.contracts import Command, Goal, StateEstimate


class Controller:
    def compute(self, state: StateEstimate, goal: Goal, dt_s: float) -> Command:
        """Return one Command with a unique command_id, session_id, units (rad/m/s)
        and ttl_ms from config/safety.toml. Clamp to limits; the gate re-checks."""
        if dt_s <= 0:
            raise ValueError("dt_s must be > 0")
        raise NotImplementedError("Controller.compute")
