"""V1.4 task definitions (benchmarks/tasks/*.toml) → core Goal / TestCase."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from embodied_ai_core.contracts import Goal, TestCase, TestLevel

from .config import PROJECT_ROOT

DEFAULT_TASKS_DIR = PROJECT_ROOT / "benchmarks" / "tasks"


class GoalDef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: str = Field(min_length=1)
    target: dict[str, float] = Field(default_factory=dict)
    tolerance: dict[str, float] = Field(default_factory=dict)


class TaskDef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[A-Z]{2,5}-\d{2,3}$")
    title: str = Field(min_length=1)
    level: TestLevel
    start_state: str = Field(min_length=1)
    time_limit_s: float = Field(gt=0)
    success_evidence: str = Field(min_length=1)
    failure_conditions: list[str] = Field(min_length=1)
    safe_state: str = Field(min_length=1)
    runs: int = Field(default=20, ge=1)
    min_success_rate: float = Field(ge=0, le=1)
    safety_critical: bool = False
    goal: GoalDef

    @property
    def has_placeholders(self) -> bool:
        return "TODO" in self.model_dump_json()

    def to_goal(self) -> Goal:
        return Goal(goal_id=self.id, kind=self.goal.kind, target=self.goal.target, tolerance=self.goal.tolerance)

    def to_test_case(self, seed: int = 0) -> TestCase:
        return TestCase(case_id=self.id, task_id=self.id, level=self.level, runs=self.runs,
                        seed=seed, safety_critical=self.safety_critical)


def load_tasks(directory: Path = DEFAULT_TASKS_DIR) -> list[TaskDef]:
    tasks = [TaskDef.model_validate(tomllib.loads(p.read_text(encoding="utf-8")))
             for p in sorted(directory.glob("*.toml"))]
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate task ids in {directory}: {ids}")
    return tasks
