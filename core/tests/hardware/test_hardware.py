"""Real-hardware tests. Run only with a human supervisor: pytest -m hardware.
Never run in CI. Low speed, limited range first; verify the stop path before anything else."""

import pytest

from iphone_agent_core.config import load_safety_config, require_reviewed

pytestmark = pytest.mark.hardware


def test_hardware_gate():
    require_reviewed(load_safety_config())  # fails loudly if config is not reviewed


def test_safe_stop_on_device():
    require_reviewed(load_safety_config())
    pytest.skip("write the supervised safe-stop test first (FI-02 / FI-07 on device)")
