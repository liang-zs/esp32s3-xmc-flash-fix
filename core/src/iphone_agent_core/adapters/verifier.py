"""Verifier adapter: judge task success from a fresh observation only."""

from __future__ import annotations

from embodied_ai_core.contracts import Goal, Observation, Verification


class Verifier:
    def verify(self, goal: Goal, obs: Observation) -> Verification:
        """Never use Ack/ExecutionResult as evidence. Invalid observation → UNKNOWN.
        PASS must cite the observation id(s) in evidence_ids."""
        raise NotImplementedError("Verifier.verify")
