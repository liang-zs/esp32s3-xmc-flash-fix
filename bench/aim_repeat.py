"""Repeatability: from the corner, move to the same target N times (no click) and see where the pointer lands."""
import json, statistics as st, sys, time, httpx
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
TARGETS = [(0.85, 0.80), (0.50, 0.50), (0.14, 0.77)]
out = []
with httpx.Client(base_url="http://localhost:8890", timeout=60) as c:
    for tx, ty in TARGETS:
        got = []
        for i in range(N):
            r = c.post("/api/debug/locate", json={"x": tx, "y": ty, "fix": False, "aim": False}).json()
            got.append(r.get("found")); time.sleep(0.3)
        ok = [g for g in got if g]
        xs, ys = [g[0] for g in ok], [g[1] for g in ok]
        row = {"target": [tx, ty], "found": f"{len(ok)}/{N}",
               "mean": [round(st.mean(xs), 3), round(st.mean(ys), 3)] if ok else None,
               "spread": [round(max(xs) - min(xs), 3), round(max(ys) - min(ys), 3)] if ok else None,
               "all": [[round(a, 3), round(b, 3)] for a, b in ok]}
        out.append(row); print(json.dumps(row))
