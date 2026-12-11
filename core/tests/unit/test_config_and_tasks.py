import pytest

from iphone_agent_core.config import load_safety_config, require_reviewed
from iphone_agent_core.tasks import load_tasks


def test_safety_config_is_valid():
    cfg = load_safety_config()
    assert cfg.command_ttl_ms > 0 and cfg.limits


def test_tasks_are_valid_and_convert_to_core_types():
    tasks = load_tasks()
    assert tasks, "define at least one task in benchmarks/tasks/"
    for t in tasks:
        assert t.to_goal().goal_id == t.id
        assert t.to_test_case().runs == t.runs


def test_hardware_gate_blocks_unreviewed_config():
    cfg = load_safety_config()
    if cfg.reviewed and not cfg.has_placeholders:
        pytest.skip("config reviewed; gate open")
    with pytest.raises(PermissionError):
        require_reviewed(cfg)


def test_no_placeholders_left():
    """Skipped (visible in -ra output) until every TODO is filled."""
    pending = [t.id for t in load_tasks() if t.has_placeholders]
    if load_safety_config().has_placeholders:
        pending.append("config/safety.toml")
    if pending:
        pytest.skip(f"TODO placeholders remain in: {pending}")
