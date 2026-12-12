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


def gained(tmp_path, landings, gain):
    (tmp_path / "c.json").write_text(json.dumps({"w": 427, "h": 939}))
    p = Phone(Device(), tmp_path / "c.json", screen=object(), pure_gain=gain)
    spots = iter(landings)

    async def spot(nudge, shift, near, wait=0.6):
        return next(spots)

    p._spot = spot
    return p


def test_paced_stretches_only_the_straight_x_travel():
    # iPhone 11 iOS 26, 2026-12-12: x travel in straight 10-unit reports lands at 0.77x; diagonal travel is on span
    p = Phone(Device(), __import__("pathlib").Path("/nonexistent"), pure_gain=0.77)
    assert p._paced(203, 0) == round(203 / 0.77)        # Calculator 8 -> x: all straight
    assert p._paced(-100, 222) == -100                    # x -> 3: all diagonal
    assert p._paced(105, -17) == round(17 + 88 / 0.77)    # 1 -> 2: 17 diagonal, 88 straight
    assert p._paced(-301, 100) == -round(100 + 201 / 0.77)
    assert Phone(Device(), __import__("pathlib").Path("/nonexistent"))._paced(203, 0) == 203  # default: off


def test_pure_gain_out_of_range_is_refused():
    import pytest
    with pytest.raises(ValueError):
        Phone(Device(), __import__("pathlib").Path("/nonexistent"), pure_gain=0.2)


def test_relative_key_move_is_compensated_but_the_corner_move_is_not(tmp_path):
    p = gained(tmp_path, [(0.375, 0.575)], 0.77)
    asyncio.run(p.tap(0.375, 0.575, aim=True))          # from the corner: the learned line, no compensation
    assert p.device.sent[:2] == ["home", f"move {round(0.375 * 427)} {round(0.575 * 939)}"]
    sent = len(p.device.sent)
    asyncio.run(p.tap(0.85, 0.575))                       # open key move, straight right
    later = p.device.sent[sent:]
    dx = round(0.85 * 427) - round(0.375 * 427)
    assert later == [f"move {round(dx / 0.77)} 0", "click"]


def test_aim_correction_is_compensated(tmp_path):
    p = gained(tmp_path, [(0.4, 0.6), (0.5, 0.6)], 0.77)  # 0.1 short in x, then on target
    asyncio.run(p.tap(0.5, 0.6, aim=True))
    assert corrections(p) == [f"move {round(round(0.1 * 427) / 0.77)} 0"]


def test_line_moves_need_no_x_compensation(tmp_path):
    p = gained(tmp_path, [(0.375, 0.575)], 0.77)
    p.device.line_moves = True  # BOARD_PACE line 1 applied on this link
    asyncio.run(p.tap(0.375, 0.575, aim=True))
    sent = len(p.device.sent)
    asyncio.run(p.tap(0.85, 0.575))
    assert p.device.sent[sent:] == [f"move {round(0.85 * 427) - round(0.375 * 427)} 0", "click"]


def test_fast_aim_never_looks_and_restarts_from_the_corner(tmp_path):
    from hidagent.phone import FAST_MAX
    p = gained(tmp_path, [], 1.0)                 # no landings: any look would fail the test
    p.fast_aim = True
    assert p.can_fast()
    asyncio.run(p.tap(0.3, 0.3, aim=True, fast=True))   # pointer unknown: from the corner, no look
    assert p.device.sent[:2] == ["home", f"move {round(0.3 * 427)} {round(0.3 * 939)}"]
    for i in range(FAST_MAX - 1):                 # then relative from there
        sent = len(p.device.sent)
        asyncio.run(p.tap(0.5, 0.4 + i / 10, aim=True, fast=True))
        assert "home" not in p.device.sent[sent:]
    sent = len(p.device.sent)                     # FAST_MAX done: from the corner again
    asyncio.run(p.tap(0.5, 0.5, aim=True, fast=True))
    assert p.device.sent[sent] == "home"


def test_fast_aim_off_or_uncalibrated_means_aiming(tmp_path):
    p = gained(tmp_path, [(0.3, 0.3)] * 3, 1.0)
    assert not p.can_fast()                       # FAST_AIM off
    p.fast_aim = True
    assert p.can_fast()
    p.span = None                                 # not calibrated
    assert not p.can_fast()


def test_line_moves_go_x_then_y(tmp_path):
    p = gained(tmp_path, [(0.3, 0.3)], 1.0)
    p.device.line_moves = True
    asyncio.run(p.tap(0.3, 0.3, aim=True))
    assert p.device.sent[:3] == ["home", f"move {round(0.3 * 427)} 0", f"move 0 {round(0.3 * 939)}"]
    sent = len(p.device.sent)
    asyncio.run(p.tap(0.3, 0.5))                  # straight down: no empty x move
    assert p.device.sent[sent:] == [f"move 0 {round(0.5 * 939) - round(0.3 * 939)}", "click"]
