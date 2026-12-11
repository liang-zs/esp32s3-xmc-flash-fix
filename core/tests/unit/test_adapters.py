import asyncio
import threading
import time

import pytest
from phone_fakes import FakeScreen, command

from embodied_ai_core.contracts import ActionStatus, HealthStatus

from iphone_agent_core.adapters import Actuator, Sensor
from iphone_agent_core.adapters.actuator import command_specs
from iphone_agent_core.config import load_safety_config

# ---- actuator --------------------------------------------------------------------------------------


def test_whitelist_covers_every_kind_with_config_limits():
    specs = command_specs(load_safety_config())
    assert set(specs) == {"tap", "double_tap", "swipe", "scroll"}
    assert specs["swipe"].params["y2"].unit == "norm" and specs["scroll"].params["lines"].unit == "line"


def test_tap_is_aimed_and_completed_but_completed_is_only_the_board_answer(actuator, phone):
    cmd = command(x=0.25, y=0.75)
    assert actuator.submit(cmd).accepted
    result = actuator.status(cmd.command_id)
    assert result.status is ActionStatus.COMPLETED and result.ended_ns >= result.started_ns
    assert phone.done == [("tap", 0.25, 0.75, True)]
    assert result.evidence_ids == ()  # no screen evidence: success of the task is the Verifier's call


@pytest.mark.parametrize("cmd, why", [
    (lambda: command(x=1.2, y=0.5), "outside"),
    (lambda: command(kind="type", x=0.5, y=0.5), "not whitelisted"),
    (lambda: command(session="old"), "stale session"),
    (lambda: command(ttl_ms=5000), "ttl above"),
    (lambda: command(issued_ns=0), "expired"),
    (lambda: command(kind="scroll", x=0.5, y=0.5, lines=2.5), "whole number"),
])
def test_gate_rejects_and_records(actuator, phone, cmd, why):
    c = cmd()
    ack = actuator.submit(c)
    assert not ack.accepted and why in ack.reason
    assert actuator.status(c.command_id).status is ActionStatus.REJECTED
    assert phone.done == []


def test_no_board_no_gesture(actuator, phone):
    phone.device.connected = False
    ack = actuator.submit(command())
    assert not ack.accepted and ack.reason == "board not connected" and phone.done == []


def test_link_lost_mid_gesture_is_unknown_never_success(actuator, phone):
    phone.device.fail = RuntimeError("board link lost")
    cmd = command()
    assert actuator.submit(cmd).accepted
    result = actuator.status(cmd.command_id)
    assert result.status is ActionStatus.UNKNOWN and "link lost" in result.reason and not result.is_completed


def test_duplicate_is_not_re_executed(actuator, phone):
    cmd = command()
    actuator.submit(cmd)
    again = actuator.submit(cmd)
    assert again.accepted and "duplicate" in again.reason and len(phone.done) == 1


def test_stop_cuts_off_a_stuck_gesture_releases_and_latches(phone):
    act = Actuator(phone, session_id="s1")
    phone.hang = True
    phone.started = asyncio.Event()
    cmd = command(kind="swipe", x1=0.5, y1=0.8, x2=0.5, y2=0.2)
    worker = threading.Thread(target=act.submit, args=(cmd,))
    worker.start()
    asyncio.run_coroutine_threadsafe(phone.started.wait(), act._loop).result(2)
    act.stop("test")
    worker.join(2)
    assert not worker.is_alive()
    result = act.status(cmd.command_id)
    assert result.status is ActionStatus.UNKNOWN and "stop" in result.reason
    assert phone.device.sent[-1] == "release" and act.stop_confirmed
    phone.hang = False
    assert not act.submit(command()).accepted  # latched


def test_stop_never_raises_when_the_board_is_gone(actuator, phone):
    phone.device.fail = RuntimeError("board not connected")
    actuator.stop("test")
    actuator.stop("again")
    assert actuator.stopped and actuator.stop_confirmed is False


def test_reset_needs_a_person(actuator):
    actuator.stop("test")
    with pytest.raises(PermissionError):
        actuator.reset(human_confirmed=False)
    actuator.reset(human_confirmed=True)
    assert actuator.submit(command()).accepted


def test_calling_from_inside_its_own_loop_is_refused_not_deadlocked(phone):
    async def inside():
        return Actuator(phone, session_id="s1", loop=asyncio.get_running_loop()).submit(command())

    ack = asyncio.run(inside())
    assert not ack.accepted and "deadlock" in ack.reason and phone.done == []


# ---- sensor ----------------------------------------------------------------------------------------


def test_observation_carries_the_frame_and_moves_seq_only_on_a_new_frame(sensor, screen):
    a = sensor.read(0.5)
    b = sensor.read(0.5)
    assert a.valid and a.payload["jpeg"] == screen.frame and a.payload["orientation"] == "portrait"
    assert a.seq == b.seq == 1  # same frame: a frozen stream shows as a still seq
    screen.updated += 0.2
    assert sensor.read(0.5).seq == 2
    assert a.clock_id == "mac-wall" and a.received_ns <= time.monotonic_ns()


def test_no_frame_or_not_live_is_invalid():
    s = Sensor(FakeScreen(frame=None), session_id="s1")
    obs = s.read(0.1)
    assert not obs.valid and obs.invalid_reason == "no frame" and s.health().status is HealthStatus.FAILED
    s = Sensor(FakeScreen(live=False), session_id="s1")
    assert not s.read(0.1).valid and s.health().status is HealthStatus.FAILED


def test_landscape_is_degraded(screen, sensor):
    screen.aspect = 2.16
    assert sensor.health().status is HealthStatus.DEGRADED and sensor.read(0.5).payload["orientation"] == "landscape"


def test_read_waits_for_the_first_frame_up_to_the_timeout():
    screen = FakeScreen(frame=None)
    s = Sensor(screen, session_id="s1")
    threading.Timer(0.1, lambda: setattr(screen, "frame", b"jpeg")).start()
    assert s.read(1.0).valid
