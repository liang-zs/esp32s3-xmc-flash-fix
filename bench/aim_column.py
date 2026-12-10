"""Raw vertical mapping on one column (x=0.3, away from the AssistiveTouch button): aimed y -> landed y."""
import json, statistics as st, time, httpx
with httpx.Client(base_url="http://localhost:8890", timeout=60) as c:
    for ty in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90):
        got = []
        for _ in range(3):
            r = c.post("/api/debug/locate", json={"x": 0.3, "y": ty, "fix": False}).json()
            if r.get("found"): got.append(r["found"])
            time.sleep(0.3)
        ys = [g[1] for g in got]; xs = [g[0] for g in got]
        print(json.dumps({"aim_y": ty, "n": len(got), "land_x": round(st.mean(xs), 3) if xs else None,
                          "land_y": round(st.mean(ys), 3) if ys else None,
                          "ratio": round(st.mean(ys) / ty, 3) if ys else None}))
