"""Safety configuration loading and the real-hardware gate."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from embodied_ai_core.contracts import MAX_COMMAND_TTL_MS, ParamSpec

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAFETY_PATH = PROJECT_ROOT / "config" / "safety.toml"


class SafetyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reviewed: bool
    safe_state: str = Field(min_length=1)
    command_ttl_ms: int = Field(gt=0, le=MAX_COMMAND_TTL_MS)
    comm_timeout_ms: int = Field(gt=0)
    max_retries: int = Field(ge=0, le=10)
    limits: dict[str, ParamSpec] = Field(min_length=1)

    @property
    def has_placeholders(self) -> bool:
        return "TODO" in self.safe_state or any("TODO" in k for k in self.limits)


def load_safety_config(path: Path = DEFAULT_SAFETY_PATH) -> SafetyConfig:
    return SafetyConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


def require_reviewed(cfg: SafetyConfig) -> None:
    """Call before anything drives real hardware."""
    if not cfg.reviewed or cfg.has_placeholders:
        raise PermissionError(
            "real-hardware run refused: config/safety.toml is not reviewed or still has TODO placeholders"
        )
