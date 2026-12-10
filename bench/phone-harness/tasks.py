# task: phone-harness vs iphone-agent-v2 benchmark
# step: run fixed scripts for the comparison tasks
import time, os, sys
exec(open("common.py").read())
OUT = "results.jsonl"
N = int(os.environ.get("N", "1")); ONLY = os.environ.get("ONLY", "")

def edge_back():
    tap_image_point(37, 101)  # the round "<" back button, top left (no text to OCR)
    time.sleep(0.8)

def settings_general():
    launch("Settings")
    for _ in range(3):  # Settings reopens on the last page: edge-swipe back to its first page
        if wait_for_text("Wi-Fi", timeout=1.5): break
        edge_back()
    else:
        raise Abort("Settings first page not reached")
    scroll_until(lambda bs: any(b["text"] == "General" for b in bs), max_scrolls=4, settle=1.0)
    t = time.time(); tap_text("General", exact=True)
    ok = wait_for_text("About", timeout=6) is not None
    dt = round(time.time() - t, 2)
    edge_back()  # leave Settings on its first page for the next run
    return ok, {"tap_to_change_s": dt, "actions": 3}

def calculator():
    launch("Calculator", expect="AC")
    keys = {b["text"]: (b["x"], b["y"]) for b in screen(min_confidence=0.1)}
    times_key = (keys["+"][0], keys["7"][1])  # x column of +, row of 7: the multiply key (no OCR label)
    t = time.time()
    tap_text("AC", exact=True)
    for k in "128": tap(*keys[k])
    tap(*times_key)
    for k in "37": tap(*keys[k])
    tap(*keys["="]); time.sleep(0.6)
    texts = [b["text"] for b in screen()]
    ok = any(x.replace(",", "").strip() == "4736" for x in texts)
    return ok, {"input_s": round(time.time() - t, 2), "actions": 9, "seen": [x for x in texts if "47" in x or "128" in x][:3]}

def mercari():
    launch("メルカリ")
    time.sleep(2)
    texts = [b["text"] for b in screen()]
    ok = not any("Search or Ask" in x for x in texts) and "Settings" not in texts
    return ok, {"actions": 1, "seen": texts[:8]}

TASKS = {"settings-general": settings_general, "calculator": calculator, "mercari-open": mercari}
for tid, fn in TASKS.items():
    if ONLY and tid not in ONLY.split(","): continue
    for i in range(N):
        t0 = time.time(); err = ""
        try: ok, extra = fn()
        except Exception as e: ok, extra, err = False, {}, f"{type(e).__name__}: {e}"
        sec = round(time.time() - t0, 1)
        record(OUT, time=time.strftime("%F %T"), id=tid, run=i + 1, ok=ok, seconds=sec, err=err, **extra)
        print(tid, i + 1, "PASS" if ok else "FAIL", sec, err, extra)
        home(); time.sleep(1)
