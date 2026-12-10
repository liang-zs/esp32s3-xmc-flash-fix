import time, json
class Abort(Exception): pass
def launch(name, expect=None, timeout=6):
    """Spotlight launch. Clears/types only after the Spotlight field is confirmed on screen."""
    home(); time.sleep(0.8)
    press("cmd+3")
    if not wait_for_text("Search or Ask", timeout=5):
        press("escape"); home()
        raise Abort("spotlight not open")
    press("cmd+a"); press("delete")
    type_text(name)
    if not wait_for_text("Open", timeout=timeout):
        press("escape"); home()
        raise Abort("no Open result for " + name)
    press("return")
    wait_stable(timeout=5)
    if expect and not wait_for_text(expect, timeout=5):
        raise Abort(f"{name} did not show {expect!r}")
def record(path, **kw):
    with open(path, "a") as f: f.write(json.dumps(kw, ensure_ascii=False) + "\n")
