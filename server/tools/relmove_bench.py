"""Measure where plain relative moves land (no clicks): the move a later keypad key gets after an aimed one.

    HIDAGENT_DEBUG=1 server running, Calculator (or any screen) open:
    uv run python tools/relmove_bench.py -n 3 > relmove.jsonl

Pairs are the key-to-key moves of 128 x 37 = on the iPhone 11 Calculator. Each pair is run with the move as
one paced diagonal (split=False, today's behaviour) and as x first then y (split=True); --paced runs the diagonal
move with the X_PURE_GAIN compensation instead. Prints one JSON line per
trial, then a summary: |error| median / max per axis and the move time, per mode.
"""

import argparse
import json
import statistics
import sys

import httpx

KEYS = {"1": (0.140, 0.790), "2": (0.385, 0.775), "8": (0.375, 0.575), "x": (0.850, 0.575),
        "3": (0.615, 0.775), "7": (0.145, 0.575), "=": (0.850, 0.875)}
SEQ = ["1", "2", "8", "x", "3", "7", "="]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=3, help="runs per pair and mode")
    ap.add_argument("--url", default="http://localhost:8890")
    ap.add_argument("--paced", action="store_true", help="send the compensated x units (X_PURE_GAIN), diagonal only")
    args = ap.parse_args()
    rows = []
    with httpx.Client(base_url=args.url, timeout=60) as c:
        for _ in range(args.n):
            for a, b in zip(SEQ, SEQ[1:], strict=False):
                for split in ((False,) if args.paced else (False, True)):
                    (x0, y0), (x1, y1) = KEYS[a], KEYS[b]
                    r = c.post("/api/debug/relmove", json={"x0": x0, "y0": y0, "x1": x1, "y1": y1, "split": split,
                                                             "paced": args.paced})
                    r.raise_for_status()
                    row = {"pair": f"{a}->{b}", **r.json()}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    for split in (False, True):
        got = [r for r in rows if r["split"] == split and r["error"]]
        lost = sum(1 for r in rows if r["split"] == split and not r["error"])
        if not got:
            continue
        ex = [abs(r["error"][0]) for r in got]
        ey = [abs(r["error"][1]) for r in got]
        ms = [r["move_s"] for r in got]
        print(f"split={split}: n={len(got)} (+{lost} not found)  |ex| median {statistics.median(ex):.3f} max "
              f"{max(ex):.3f}  |ey| median {statistics.median(ey):.3f} max {max(ey):.3f}  "
              f"move median {statistics.median(ms):.2f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
