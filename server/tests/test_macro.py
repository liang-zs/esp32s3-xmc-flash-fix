"""Macros: what is recorded, and that a replay only runs while the screen matches."""
import asyncio

from hidagent import macro, ocr
from hidagent.macro import Macros

HOME = [("Settings", 0.6, 0.65, 0.9), ("Notes", 0.38, 0.41, 0.9), ("Search", 0.5, 0.84, 0.9)]
SETTINGS = [("Settings", 0.2, 0.1, 0.9), ("General", 0.28, 0.6, 0.9), ("Wi-Fi", 0.3, 0.3, 0.9)]


def test_actions_keep_inputs_and_anchors_only():
    steps = [{"action": "plan", "plan": "1. ..."},
             {"action": "tapon", "what": "Settings app icon", "thought": "...", "taps": [(600, 600)], "act_s": 2.1,
              "anchor": ["Settings", "Notes"], "changed": True},
             {"action": "tap", "x": 10, "y": 10, "anchor": ["General", "Wi-Fi"], "changed": False},  # did nothing
             {"action": "tapon", "what": "General row", "changed": True},
             {"action": "hiccup", "reason": "x"}, {"action": "done", "answer": "ok"}]
    assert macro.actions_of(steps) == [
        {"action": "tapon", "what": "Settings app icon", "anchor": ["Settings", "Notes"]},
        {"action": "tapon", "what": "General row", "anchor": ["General", "Wi-Fi"]}]  # the skipped tap's check stays


def test_store_counts_repeat_successes(tmp_path):
    store = Macros(tmp_path / "m.json")
    steps = [{"action": "tapon", "what": "General row", "anchor": ["General"]}]
    store.save("打开设置，进入通用", steps)
    store.save("打开设置，进入通用 ", steps)  # same task, stray space
    assert store.get("打开设置，进入通用") == [{"action": "tapon", "what": "General row", "anchor": ["General"]}]
    assert store._load()["打开设置，进入通用"]["successes"] == 2


def _agent(tmp_path, monkeypatch, screens):
    from test_agent import _home_agent
    agent = _home_agent({"button": "500 500", "home": "none"})
    monkeypatch.setattr(ocr, "available", lambda: True)
    reads = iter(screens)
    monkeypatch.setattr(ocr, "read", lambda frame: next(reads))
    agent.screen.frame, agent.task = b"jpeg", "打开设置，进入通用"
    agent.macros = Macros(tmp_path / "m.json")
    agent.macros.save(agent.task, [
        {"action": "tap", "x": 600, "y": 600, "anchor": macro.anchor(HOME)},
        {"action": "tap", "x": 280, "y": 600, "anchor": macro.anchor(SETTINGS)}])
    return agent


def test_replay_runs_while_the_screen_matches(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, [HOME, SETTINGS])
    asyncio.run(agent._replay())
    assert agent.phone.did == [("tap", 600, 600), ("tap", 280, 600)]
    assert [s.get("macro") for s in agent.steps] == [True, True]
    assert agent.usage.get("calls", 0) == 0 and agent.usage["macro_actions"] == 2  # no model call


def test_replay_stops_at_the_first_screen_that_differs(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, [HOME, [("Calculator", 0.5, 0.2, 0.9)]])  # not Settings after the tap
    asyncio.run(agent._replay())
    assert agent.phone.did == [("tap", 600, 600)]
    assert agent.steps[-1]["action"] == "macro stop" and "round 2" in agent.steps[-1]["reason"]


def test_no_macros_without_ocr(tmp_path, monkeypatch):
    from hidagent.agent import Agent
    monkeypatch.setattr(ocr, "available", lambda: False)
    agent = Agent(None, None, None, None, None, macros=Macros(tmp_path / "m.json"))
    assert agent.macros is None  # no screen check, no replay
