"""Fixtures over the fakes in phone_fakes.py."""

import pytest
from phone_fakes import SESSION, FakePhone, FakeScreen

from iphone_agent_core.adapters import Actuator, Sensor


@pytest.fixture
def phone():
    return FakePhone()


@pytest.fixture
def actuator(phone):
    return Actuator(phone, session_id=SESSION)


@pytest.fixture
def screen():
    return FakeScreen()


@pytest.fixture
def sensor(screen):
    return Sensor(screen, session_id=SESSION)
