"""Adapters must implement the core Protocols and pass core's contract checks.

A skipped test here means that adapter is not connected yet → release BLOCKED.
"""

import pytest

from embodied_ai_core import interfaces as core
from embodied_ai_core.contracts import Observation
from embodied_ai_core.testing import contract_checks as cc

from iphone_agent_core.adapters import Actuator, Controller, Perception, Sensor, Verifier
from iphone_agent_core.tasks import load_tasks

from phone_fakes import FakePhone, FakeScreen, command


def _run(fn):
    try:
        return fn()
    except NotImplementedError as e:
        pytest.skip(f"adapter not implemented yet: {e}")


def _invalid_obs():
    return Observation(source_id="contract", session_id="s1", seq=0, captured_ns=0, received_ns=0,
                       clock_id="contract", valid=False, invalid_reason="contract check")


@pytest.fixture
def goal():
    return load_tasks()[0].to_goal()


@pytest.mark.parametrize("obj, proto", [
    (Sensor(FakeScreen(), session_id="s1"), core.Sensor), (Perception(), core.Perception),
    (Controller(), core.Controller), (Actuator(FakePhone(), session_id="s1"), core.Actuator),
    (Verifier(), core.Verifier),
])
def test_implements_protocol(obj, proto):
    cc.assert_implements(obj, proto)


def test_sensor_contract(sensor):
    _run(lambda: cc.check_sensor(sensor))


def test_perception_contract(sensor):
    _run(lambda: cc.check_perception(Perception(), valid_obs=sensor.read(0.5), invalid_obs=_invalid_obs()))


def test_controller_contract(goal, sensor):
    state = _run(lambda: Perception().infer(sensor.read(0.5)))
    _run(lambda: cc.check_controller(Controller(), state=state, goal=goal))


def test_actuator_contract(actuator):
    """Commands are built by hand here: the Controller is not connected yet (its test is skipped)."""
    cc.check_actuator(actuator, make_valid=command, make_expired=lambda: command(issued_ns=0))


def test_verifier_contract(goal):
    _run(lambda: cc.check_verifier(Verifier(), goal=goal, invalid_obs=_invalid_obs()))
