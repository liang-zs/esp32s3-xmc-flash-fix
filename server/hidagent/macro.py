"""Macros: replay the actions of an earlier successful run of the same task, checking the screen before each round.

Recorded when a run ends `done` without asking for help (MACROS=1). Each round's first action carries an anchor:
the text this Mac's OCR read on the screen it was decided on. On replay a round runs only when at least
ANCHOR_SHARE of its anchor is on the screen now; the first mismatch ends the replay and the agent carries on as
usual from wherever the phone is. Success is never taken from the replay itself: the actor still judges the
finished screen, so a PASS always rests on a new look.
"""

import json
import logging
import time
from pathlib import Path

from .commands import ACTIONS

log = logging.getLogger(__name__)

ANCHOR_SHARE = 0.6  # of a round's anchor texts that must be on screen to replay it
ANCHOR_TEXTS = 12   # anchor texts kept per round (the most confident)
REPLAYABLE = set(ACTIONS) - {"done", "fail", "replan"}


def key(task: str) -> str:
    return " ".join(task.split())


def anchor(lines: list[tuple[str, float, float, float]]) -> list[str]:
    """The texts worth checking a screen by: confident, and not the clock (it changes every minute)."""
    texts = [t for t, _, y, c in sorted(lines, key=lambda line: -line[3]) if c >= 0.5 and y > 0.05 and len(t) > 1]
    return list(dict.fromkeys(texts))[:ANCHOR_TEXTS]


def matches(recorded: list[str], lines: list[tuple[str, float, float, float]]) -> float:
    """Share of the recorded anchor texts that show on the screen now (1.0 when nothing was recorded)."""
    if not recorded:
        return 1.0
    now = {t for t, *_ in lines}
    return sum(t in now for t in recorded) / len(recorded)


def actions_of(steps: list[dict]) -> list[dict]:
    """The replayable actions of a run, inputs only (no thoughts, timings or results), each with its anchor."""
    out, pending = [], None
    for s in steps:
        name = s.get("action")
        if name not in REPLAYABLE or s.get("changed") is False:  # a tap that did nothing is not worth repeating
            pending = s.get("anchor", pending)  # but its screen check still guards the actions after it
            continue
        a = {"action": name, **{k: s[k] for k in ACTIONS[name] if k in s}}
        if "anchor" in s or pending is not None:
            a["anchor"] = s.get("anchor", pending)
        pending = None
        out.append(a)
    return out


class Macros:
    def __init__(self, path: Path):
        self.path = path

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def get(self, task: str) -> list[dict] | None:
        entry = self._load().get(key(task))
        return entry["actions"] if entry else None

    def save(self, task: str, steps: list[dict]) -> None:
        actions = actions_of(steps)
        if not actions:
            return
        data = self._load()
        old = data.get(key(task), {})
        same = old.get("actions") == actions
        data[key(task)] = {"actions": actions, "recorded": old.get("recorded") if same else time.strftime("%F %T"),
                           "successes": old.get("successes", 0) + 1 if same else 1}
        try:
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        except OSError as e:
            log.warning("could not write %s: %s", self.path, e)
