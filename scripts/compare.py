"""Compare methods flown on the same launches: a table, and paired differences with bootstrap intervals.

    python scripts/compare.py --split valid --base mpc_s2

The bootstrap resamples weather windows, not single launches, because launches in one window share weather.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="valid")
ap.add_argument("--rules", default="2021")
ap.add_argument("--base", default=None, help="method every other one is compared with")
a = ap.parse_args()

runs = {}
for p in sorted(Path("runs/eval").glob(f"{a.split}_{a.rules}_*.json")):
    runs[p.stem[len(f"{a.split}_{a.rules}_"):]] = json.load(open(p))
names = list(runs)
print(f"{'method':<14}{'mean km':>9}{'median':>8}{'void':>7}{'sea':>6}{'closed':>8}{'hours':>7}{'n':>5}")
for k in names:
    r = runs[k]
    res = np.array([x["result"] for x in r])
    st = np.array([x["status"] for x in r])
    print(f"{k:<14}{res.mean():>9.0f}{np.median(res):>8.0f}{(res == 0).mean():>7.2f}{(st == 2).mean():>6.2f}"
          f"{(st == 3).mean():>8.2f}{np.mean([x['hours'] for x in r]):>7.0f}{len(r):>5}")

if a.base:
    rng = np.random.default_rng(0)
    base = runs[a.base]
    wins = np.array([x["window"] for x in base])
    uniq = np.unique(wins)
    b = np.array([x["result"] for x in base])
    print(f"\npaired difference in mean km against {a.base} (95% interval, windows resampled)")
    for k in names:
        if k == a.base or len(runs[k]) != len(base):
            continue
        d = np.array([x["result"] for x in runs[k]]) - b
        per = [d[wins == w] for w in uniq]
        boot = [np.concatenate([per[i] for i in rng.integers(0, len(uniq), len(uniq))]).mean()
                for _ in range(5000)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        print(f"{k:<14}{d.mean():>+8.0f}  [{lo:+.0f}, {hi:+.0f}]   wins {np.mean(d > 0):.2f} of launches")
