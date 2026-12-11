"""Project adapters implementing embodied_ai_core.interfaces.

Rules (AGENTS.md §3): controller never touches hardware; every I/O has a
timeout; ACK is not success; stop is idempotent and latched; device-side
firmware re-checks limits and TTL independently.
"""

from .actuator import Actuator
from .controller import Controller
from .perception import Perception
from .sensor import Sensor
from .verifier import Verifier

__all__ = ["Actuator", "Controller", "Perception", "Sensor", "Verifier"]
