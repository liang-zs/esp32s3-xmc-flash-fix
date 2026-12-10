"""Local OCR: what it may answer on its own, and what it must leave to the model."""
from hidagent import ocr

# (text, x, y, confidence) as ocr.read returns them; Spotlight on iPhone 11, 2026-11-20 (Top Hit + suggestions)
SPOTLIGHT = [("Settings", 0.152, 0.221, 0.9), ("settings", 0.24, 0.37, 0.9), ("settings app", 0.29, 0.548, 0.9),
             ("Siri Suggestions", 0.16, 0.264, 0.9)]
# Calculator after "3" was entered: the display shows 3 and the key's label was not read
CALC = [("3", 0.862, 0.305, 0.95), ("C", 0.14, 0.43, 0.9), ("7", 0.14, 0.54, 0.9), ("8", 0.38, 0.54, 0.9),
        ("1", 0.14, 0.76, 0.9), ("2", 0.38, 0.76, 0.9), ("=", 0.85, 0.87, 0.9)]


def test_label_takes_the_name_out_of_a_description():
    assert ocr.label("General row") == "General"
    assert ocr.label("the 'Display & Brightness' row") == "Display & Brightness"
    assert ocr.label("メルカリ app icon") == "メルカリ"
    assert ocr.label("Wi-Fi") == "Wi-Fi"


def test_find_answers_only_one_exact_match():
    assert ocr.find(SPOTLIGHT, "Settings") == (152, 221)
    assert ocr.find(SPOTLIGHT, "Settings app") is None  # case matters: "settings app" is a web suggestion
    assert ocr.find(SPOTLIGHT + [("Settings", 0.5, 0.9, 0.9)], "Settings") is None  # twice: the model decides
    assert ocr.find([("Settings", 0.152, 0.221, 0.3)], "Settings") is None  # not sure enough


def test_keys_are_read_on_the_keypad_only():
    assert ocr.find(CALC, "3", key=True) is None  # the display's 3 is not the key
    assert ocr.find(CALC, "8", key=True) == (380, 540)


def test_target_leaves_placed_descriptions_to_the_model_and_aims_icons_above_their_name():
    assert ocr.target(SPOTLIGHT, "Settings app icon under Top Hit") is None
    assert ocr.target(SPOTLIGHT, "Settings app icon") == (152, 221 - ocr.ICON_LIFT)
    assert ocr.target([("General", 0.28, 0.2, 0.9)], "General row") == (280, 200)


def test_tapon_uses_ocr_first_and_the_model_only_when_it_cannot_tell(monkeypatch):
    import asyncio

    from test_agent import _home_agent
    agent = _home_agent({"button": "500 835", "home": "none"})
    agent.local_ocr, agent.screen.frame = True, b"jpeg"
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "read", lambda frame: [("General", 0.28, 0.2, 0.9)])
    asyncio.run(agent._do({"action": "tapon", "what": "General row"}))
    assert agent.phone.did == [("tap", 280, 200)] and agent.usage.get("calls", 0) == 0 and agent.usage["ocr_hits"] == 1
    asyncio.run(agent._do({"action": "tapon", "what": "Search pill above the Dock"}))  # a place: the model answers
    assert agent.phone.did[-1] == ("tap", 500, 835) and agent.usage["calls"] == 1


def test_press_reads_the_keys_it_can_and_asks_for_the_rest(monkeypatch):
    import asyncio

    from test_agent import _home_agent
    agent = _home_agent({"button": "600 750", "home": "none"})
    agent.local_ocr, agent.screen.frame = True, b"jpeg"
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "read", lambda frame: CALC)
    spots = asyncio.run(agent._locate_keys(["1", "2", "8", "3"]))
    assert spots == [(140, 760), (380, 760), (380, 540), (600, 750)]  # 3 from the model, not the display
    assert agent.usage["calls"] == 1 and agent.usage["ocr_hits"] == 3


def test_off_by_default():
    from test_agent import _home_agent
    agent = _home_agent({"button": "none", "home": "none"})
    assert agent.local_ocr is False and agent._ocr_target("General row") is None
