import asyncio
import json

from hidagent.phone import AIM_ROUNDS, KEY_CHECK, KEY_CHECK_ROUNDS, Phone


class Device:
    links = 0

    def __init__(self):
        self.sent = []

    async def send(self, line):
        self.sent.append(line)


def phone(tmp_path, landings):
    (tmp_path / "c.json").write_text(json.dumps({"w": 427, "h": 939}))
    p = Phone(Device(), tmp_path / "c.json", screen=object())
    spots = iter(landings)

    async def spot(nudge, shift, near, wait=0.6):
        return next(spots)

    p._spot = spot
    return p


def corrections(p):
    return [s for s in p.device.sent if s.startswith("move") and s != "move 0 0"][1:]  # after the first approach


def test_aim_corrects_until_on_target(tmp_path):
    # iPhone 11, 2026-11-17: one correction move can itself land short, so check again before clicking
    p = phone(tmp_path, [(0.45, 0.58), (0.49, 0.597), (0.5, 0.6)])
    asyncio.run(p.tap(0.5, 0.6, aim=True))
    assert len(corrections(p)) == 2 and p.device.sent[-1] == "click"
    assert len(p._seen["y"]) == 1  # only the straight-from-the-corner landing is learned


def test_aim_stops_after_a_few_rounds(tmp_path):
    p = phone(tmp_path, [(0.45, 0.58)] * 10)
    asyncio.run(p.tap(0.5, 0.6, aim=True))
    assert len(corrections(p)) == AIM_ROUNDS and p.device.sent[-1] == "click"


def test_precise_tap_starts_from_the_corner(tmp_path):
    p = phone(tmp_path, [(0.2, 0.2), (0.5, 0.6)])
    asyncio.run(p.tap(0.2, 0.2, aim=True))
    asyncio.run(p.tap(0.5, 0.6, aim=True))
    assert p.device.sent.count("home") == 2



def test_key_check_fixes_a_key_a_row_off_without_rehoming_or_learning(tmp_path):
    # iPhone 11, 2026-12-10: span height 939 -> ~1188, so the relative move to the next calculator key landed a row
    # off (calculator 1/5). A checked tap looks once and fixes that, from where the pointer is.
    p = phone(tmp_path, [(0.5, 0.6), (0.5, 0.79), (0.5, 0.701)])
    asyncio.run(p.tap(0.5, 0.6, aim=True))
    sent = len(p.device.sent)
    asyncio.run(p.tap(0.5, 0.7, check=KEY_CHECK))
    later = p.device.sent[sent:]
    assert "home" not in later and later[-1] == "click"
    assert len([s for s in later if s.startswith("move")]) == 2  # the relative move and one fix
    assert len(p._seen["y"]) == 1  # only the aimed tap is learned


def test_key_check_leaves_a_close_enough_key_alone(tmp_path):
    p = phone(tmp_path, [(0.5, 0.6), (0.51, 0.715)])  # 0.015 off: inside a quarter key
    asyncio.run(p.tap(0.5, 0.6, aim=True))
    sent = len(p.device.sent)
    asyncio.run(p.tap(0.5, 0.7, check=KEY_CHECK))
    assert [s for s in p.device.sent[sent:] if s.startswith("move")] == ["move 0 94"] and p.device.sent[-1] == "click"


def test_key_check_gives_up_after_its_rounds(tmp_path):
    p = phone(tmp_path, [(0.5, 0.6)] + [(0.5, 0.79)] * 10)
    asyncio.run(p.tap(0.5, 0.6, aim=True))
    sent = len(p.device.sent)
    asyncio.run(p.tap(0.5, 0.7, check=KEY_CHECK))
    assert len([s for s in p.device.sent[sent:] if s.startswith("move")]) == 1 + KEY_CHECK_ROUNDS


def test_pinyin_switches_keyboard_and_back(tmp_path, monkeypatch):
    import hidagent.phone as phone_module
    monkeypatch.setattr(phone_module, "IME_SWITCH", 0)
    p = phone(tmp_path, [])
    asyncio.run(p.pinyin("changanguniang"))
    assert p.device.sent == ["key ctrl+space", "type changanguniang", "key space", "key ctrl+space"]


def test_type_refuses_non_ascii(tmp_path):
    import pytest
    p = phone(tmp_path, [])
    with pytest.raises(RuntimeError, match="ASCII"):
        asyncio.run(p.type("长安姑娘"))
    assert p.device.sent == []


def test_clear_field_selects_deletes_and_deletes_to_line_start(tmp_path):
    p = phone(tmp_path, [])
    asyncio.run(p.clear_field())
    assert p.device.sent == ["key cmd+a", "key backspace", "key cmd+backspace"]


def test_double_tap_clicks_twice_without_moving_in_between(tmp_path, monkeypatch):
    import hidagent.phone as phone_module
    monkeypatch.setattr(phone_module, "DOUBLE_GAP", 0)
    monkeypatch.setattr(phone_module, "TAP_GAP", 0)
    p = phone(tmp_path, [])
    asyncio.run(p.double_tap(0.5, 0.6))
    sent = p.device.sent
    assert sent[-2:] == ["click", "click"] and "click" not in sent[:-2]


def drifted(tmp_path, misses):
    """Each tap: a big first miss, then the correction lands on target (so the miss was real)."""
    landings = []
    for target, landed in misses:
        landings += [landed, target]
    return phone(tmp_path, landings)


def test_confirmed_misses_one_way_refit_the_span(tmp_path):
    # iPhone 11, 2026-12-10: the height span went 939 -> ~1188 units; moves landed at ~0.84x of the aim
    targets = [(0.3, 0.45), (0.3, 0.6), (0.3, 0.75)]
    p = drifted(tmp_path, [(t, (t[0], t[1] * 0.84)) for t in targets])
    for t in targets:
        asyncio.run(p.tap(*t, aim=True))
    assert 1080 < p.span["h"] < 1150 and p.span["w"] == 427
    assert json.loads((tmp_path / "c.json").read_text())["h"] == p.span["h"]
    assert list(tmp_path.glob("c.*.bak.json"))  # the calibration it replaced is kept


def test_misreadings_do_not_refit(tmp_path):
    # the correction round lands far off too: the first reading may have been something else on screen
    p = phone(tmp_path, [(0.3, 0.3), (0.3, 0.75), (0.3, 0.6)] * 3)
    for _ in range(3):
        asyncio.run(p.tap(0.3, 0.45, aim=True))
    assert p.span["h"] == 939


def test_misses_both_ways_do_not_refit(tmp_path):
    p = drifted(tmp_path, [((0.3, 0.45), (0.3, 0.37)), ((0.3, 0.6), (0.3, 0.68)), ((0.3, 0.75), (0.3, 0.67))])
    for t in [(0.3, 0.45), (0.3, 0.6), (0.3, 0.75)]:
        asyncio.run(p.tap(*t, aim=True))
    assert p.span["h"] == 939


def test_one_target_missed_again_fits_the_scale_alone(tmp_path):
    # the calculator's first key, missed three times the same way: no spread to fit a line through
    p = drifted(tmp_path, [((0.14, 0.77), (0.14, 0.65))] * 3)
    for _ in range(3):
        asyncio.run(p.tap(0.14, 0.77, aim=True))
    assert p.span["h"] == round(939 / (0.65 / 0.77))
