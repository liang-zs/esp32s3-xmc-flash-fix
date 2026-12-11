"""V1.4 fault injection, software side, on the Sensor and Actuator adapters.

Device-side scenarios (FI-02, FI-07) are covered by the hid_bridge firmware (release on link loss, 10 s
idle drop, watchdog, 3 min offline restart) and still need supervised on-device tests. Scenarios that
belong to modules not connected yet (Controller, task manager) stay skipped: release BLOCKED.
"""

import pytest
from phone_fakes import FakeScreen, command

from embodied_ai_core.contracts import ActionStatus

from iphone_agent_core.adapters import Sensor

pytestmark = pytest.mark.fault

NOT_YET = {
    "FI-02": "comm timeout → device local watchdog (firmware; needs a supervised on-device test)",
    "FI-04": "target lost → limited search or stop (task manager not connected)",
    "FI-06": "LLM/model timeout → low level not blocked (task manager not connected)",
    "FI-07": "host process exits → device protection still active (firmware; on-device test)",
    "FI-10": "retry budget exhausted → abort and save evidence (task manager not connected)",
}


@pytest.mark.parametrize("fi", sorted(NOT_YET))
def test_not_connected_yet(fi):
    pytest.skip(f"{fi} not implemented for this project: {NOT_YET[fi]}")


def test_fi01_screen_lost_gives_invalid_observations():
    screen = FakeScreen()
    sensor = Sensor(screen, session_id="s1")
    assert sensor.read(0.1).valid
    screen.live = False
    obs = sensor.read(0.1)
    assert not obs.valid and obs.invalid_reason


def test_fi03_frozen_stream_shows_as_a_still_seq(sensor):
    seqs = {sensor.read(0.1).seq for _ in range(5)}
    assert seqs == {1}


def test_fi05_out_of_limit_command_is_rejected_and_logged(actuator, phone, caplog):
    cmd = command(x=-0.1, y=0.5)
    with caplog.at_level("INFO"):
        assert not actuator.submit(cmd).accepted
    assert "outside" in caplog.text and phone.done == []
    assert actuator.status(cmd.command_id).status is ActionStatus.REJECTED


def test_fi08_duplicate_command_is_deduplicated(actuator, phone):
    cmd = command()
    for _ in range(3):
        actuator.submit(cmd)
    assert len(phone.done) == 1


def test_fi09_expired_command_is_rejected(actuator, phone):
    assert not actuator.submit(command(issued_ns=0)).accepted and phone.done == []
