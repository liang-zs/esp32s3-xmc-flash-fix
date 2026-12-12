"""Calibrate the span for one BOARD_PACE from where the pointer really lands (no clicks).

    HIDAGENT_DEBUG=1 server running, a screen where the pointer shows (Calculator works well):
    uv run python tools/fit_span.py --pace "10 8 1" [--seed 538,1170] [-n 2]

Switches the server to that pace (/api/debug/pace), writes a seed span if the pace has no calibration yet, then
moves out of the corner (fix=False: raw span, no learned line) to a grid of targets, fits landed = a * aimed + b per
axis through the found landings, rescales the span by a, keeps the landings for the learned line
(phone._fix), and reloads it. Prints the residual |landed - target| with
the fitted span, per axis, so the calibration can be judged before use. The automatic two-stop calibration
(/api/calibrate/start) failed to find the pointer near the top-left corner on iOS 26 (2026-12-12, 3/3).
"""

import argparse
import json
import statistics
from pathlib import Path

import httpx

DATA = Path.home() / ".hidagent"
GRID = [(x, y) for y in (0.25, 0.45, 0.65, 0.85) for x in (0.15, 0.5, 0.85)]


def fit(pts: list[tuple[float, float]]) -> tuple[float, float]:
    n = len(pts)
    mc, mf = sum(c for c, _ in pts) / n, sum(f for _, f in pts) / n
    var = sum((c - mc) ** 2 for c, _ in pts)
    a = sum((c - mc) * (f - mf) for c, f in pts) / var
    return a, mf - a * mc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pace", required=True)
    ap.add_argument("--seed", help="w,h to start from when the pace has no calibration file yet")
    ap.add_argument("-n", type=int, default=1, help="passes over the grid")
    ap.add_argument("--url", default="http://localhost:8890")
    args = ap.parse_args()
    pace = " ".join(args.pace.split())
    f = DATA / f"calibration.pace-{pace.replace(' ', '-')}.json"
    with httpx.Client(base_url=args.url, timeout=60) as c:
        if not f.exists():
            if not args.seed:
                raise SystemExit(f"{f} missing: give --seed w,h")
            w, h = map(int, args.seed.split(","))
            f.write_text(json.dumps({"w": w, "h": h}))
        r = c.post("/api/debug/pace", json={"pace": pace}).json()
        span = r["span"]
        print("pace", pace, "start span", span)
        got = {"x": [], "y": []}
        for _ in range(args.n):
            for x, y in GRID:
                found = c.post("/api/debug/locate", json={"x": x, "y": y, "fix": False}).json().get("found")
                print(json.dumps({"target": [x, y], "found": found}), flush=True)
                if found:
                    got["x"].append((x, found[0]))
                    got["y"].append((y, found[1]))
        if len(got["x"]) < 6:
            raise SystemExit(f"only {len(got['x'])} landings found: not enough to fit")
        (ax, bx), (ay, by) = fit(got["x"]), fit(got["y"])
        new = {"w": round(span["w"] / ax), "h": round(span["h"] / ay)}
        # scatter around the fitted line: what is left once the span (a) and the learned offset (b) are applied
        res = {k: [abs(f - a * t - b) for t, f in got[k]] for k, a, b in (("x", ax, bx), ("y", ay, by))}
        print(f"fit x: landed = {ax:.3f} * aimed {bx:+.3f}; y: {ay:.3f} * aimed {by:+.3f}  (n={len(got['x'])})")
        print(f"span {span} -> {new}; offsets x {bx:+.3f} y {by:+.3f} (left to the learned line)")
        mx, my = statistics.median(res["x"]), statistics.median(res["y"])
        print(f"residual after the fit: |x| median {mx:.3f} max {max(res['x']):.3f}, "
              f"|y| median {my:.3f} max {max(res['y']):.3f}")
        # the landings, as the fractions the same mouse units are under the new span, seed the learned line
        # (phone._fix), so the offset b is corrected from the first tap
        seen = {k: [(t * span[s] / new[s], f) for t, f in got[k]][-12:] for k, s in (("x", "w"), ("y", "h"))}
        f.write_text(json.dumps({**new, "seen": seen}))
        r = c.post("/api/debug/pace", json={"pace": pace}).json()
        print("reloaded", r)


if __name__ == "__main__":
    main()
