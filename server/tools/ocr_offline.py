"""Offline: local OCR vs the model's answers on recorded locate questions (~/.hidagent/traces).

For each 'key labeled X' / 'center of the X' question: does OCR answer, and does it agree with the model?
Disagreements are printed for a look; the model is not ground truth.
"""
import json
import re
import sys
import time
from pathlib import Path

from hidagent import ocr

ROOT = Path.home() / ".hidagent" / "traces"
NEAR = 40  # 0-1000 units: same target
rows, cache = [], {}
for steps in sorted(ROOT.glob("*/steps.jsonl")):
    for line in steps.open():
        d = json.loads(line)
        if d.get("kind") != "locate" or not d.get("frame"):
            continue
        q = d["question"]
        m = (re.match(r"Where is the center of the key labeled '(.+)'\?", q)
             or re.match(r"Where is the center of the (.+)\?$", q))
        if not m or "AssistiveTouch" in q:
            continue
        what = m.group(1)
        text = what if "key labeled" in q else ocr.label(what)
        frame = steps.parent / d["frame"]
        if frame not in cache:
            t = time.time()
            cache[frame] = (ocr.read(frame.read_bytes()), time.time() - t)
        lines, secs = cache[frame]
        spot = ocr.find(lines, text, key=True) if "key labeled" in q else ocr.target(lines, what)
        rows.append({"kind": "key" if "key labeled" in q else "tapon", "what": what, "text": text, "ocr": spot,
                     "model": d.get("spot"), "trace": f"{steps.parent.name}/{d['frame']}", "secs": secs})

def agree(r):
    o, m = r["ocr"], r["model"]
    return o and m and abs(o[0] - m[0]) <= NEAR and abs(o[1] - m[1]) <= NEAR

for kind in ("key", "tapon"):
    rs = [r for r in rows if r["kind"] == kind]
    ans = [r for r in rs if r["ocr"]]
    print(f"{kind}: {len(rs)} questions, OCR answered {len(ans)} ({len(ans)*100//max(len(rs),1)}%), "
          f"agrees with model {sum(1 for r in ans if agree(r))}, "
          f"model said none {sum(1 for r in ans if not r['model'])}, "
          f"disagree {sum(1 for r in ans if r['model'] and not agree(r))}")
secs = [s for _, s in cache.values()]
print(f"OCR per frame: mean {sum(secs)/len(secs):.2f}s over {len(secs)} frames")
if "-v" in sys.argv:
    for r in rows:
        if r["ocr"] and not agree(r):
            print(json.dumps({k: r[k] for k in ("kind", "what", "text", "ocr", "model", "trace")}, ensure_ascii=False))
