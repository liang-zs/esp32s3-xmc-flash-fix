"""Perception adapter: observation → state estimate."""

from __future__ import annotations

from embodied_ai_core.contracts import Observation, StateEstimate


class Perception:
    def infer(self, obs: Observation) -> StateEstimate:
        """Invalid observations must give ``confidence=0.0``; set ``valid_until_ns``
        (short TTL) so stale estimates are rejected by the safety gate."""
        raise NotImplementedError("Perception.infer")
