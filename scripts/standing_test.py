"""Does a pilot fly differently when it believes it is behind? Same races, rivals shown nearer or further.

    python scripts/standing_test.py --a runs/fr_see_win_s0/last.pt --b runs/f1_s0/best.pt runs/f1_s1/best.pt \
        --split valid --out runs/rivals/st_valid_see_win_s0.json

Pilot A flies one seat of eight. Every race is flown once per shift: A sees its rivals' distances moved by
that many kilometres (positive = rivals further than they are, so A believes it is behind). The weather, the
balloon, the rivals' own flights up to A's influence, and A's random draws are the same in every version.
"""
import argparse
import json

import numpy as np

from gbrace import data, env as E, geo, launches, rivals, sim

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True, nargs="+")
ap.add_argument("--shifts", type=float, nargs="+", default=[-600.0, -300.0, 0.0, 300.0, 600.0])
ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--split", default="valid")
ap.add_argument("--out", required=True)
a = ap.parse_args()

world = data.load_world(splits=(a.split,))
specs = launches.launch_set(world, a.split, 6, seed=123)
A, Bs = rivals.load_net(a.a), [rivals.load_net(p) for p in a.b]
G, N = len(specs), rivals.SIZE
out = dict(shifts=a.shifts, window=[s[0] for s in specs] * a.repeats, runs={})
for sh in a.shifts:
    rows = dict(result=[], void=[], hours=[], won=[], sand=[])
    for r in range(a.repeats):
        fns = [rivals.sampler(A, 100 + r)] + [rivals.sampler(Bs[i % len(Bs)], 200 + 10 * i + r) for i in range(N - 1)]
        mine = (np.arange(N)[None, :] + np.arange(G)[:, None]) % N == 0     # the seat pilot A gets in each race
        shift = np.where(mine, sh, 0.0)
        final, who = E.fly_groups(world, geo.RULES_2021, specs, fns, N, seed=r, shift=shift)
        st, dist = final[:, :, sim.S_STATUS], final[:, :, sim.S_DIST]
        res = np.where(st == sim.LANDED, dist, 0.0)
        g = np.arange(G)
        seat = mine.argmax(1)
        rows["result"] += res[g, seat].tolist()
        rows["void"] += (res[g, seat] == 0).astype(int).tolist()
        rows["hours"] += (final[g, seat, sim.S_T] - final[g, seat, sim.S_T0]).tolist()
        rows["sand"] += final[g, seat, sim.S_MB].tolist()
        rows["won"] += ((res.argmax(1) == seat) & (res.max(1) > 0)).astype(int).tolist()
    out["runs"][f"{sh:g}"] = rows
    print(f"shift {sh:+5.0f} km: {np.mean(rows['result']):6.0f} km  void {np.mean(rows['void']):.3f}  "
          f"hours {np.mean(rows['hours']):5.1f}  sand left {np.mean(rows['sand']):5.0f} kg  wins {np.mean(rows['won']):.3f}",
          flush=True)
json.dump(out, open(a.out, "w"))
