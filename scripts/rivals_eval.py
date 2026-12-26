"""Mixed races between two pilots on fixed launches: who wins, and how much risk each takes.

    python scripts/rivals_eval.py --a runs/rv_win/last.pt --b runs/rv_dist/last.pt --seats 4 --repeats 5

--seats is how many of the eight balloons pilot A flies. Pilots draw actions from their probabilities,
so each launch is flown --repeats times with different draws.
"""
import argparse
import json

import numpy as np

from gbrace import data, env as E, geo, launches, rivals, sim

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True, nargs="+", help="one or more pilots that share the other seats")
ap.add_argument("--seats", type=int, default=4)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--split", default="valid")
ap.add_argument("--out", default=None)
a = ap.parse_args()

world = data.load_world(splits=(a.split,))
specs = launches.launch_set(world, a.split, 6, seed=123)
A, Bs = rivals.load_net(a.a), [rivals.load_net(p) for p in a.b]
finals, whos = [], []
for r in range(a.repeats):
    fns = [rivals.sampler(A, 100 + r)] * a.seats + [rivals.sampler(Bs[i % len(Bs)], 200 + 10 * i + r)
                                                    for i in range(rivals.SIZE - a.seats)]
    final, who = E.fly_groups(world, geo.RULES_2021, specs, fns, rivals.SIZE, seed=r)
    finals.append(final)
    whos.append((who < a.seats).astype(int) ^ 1)        # 0 = pilot A, 1 = pilot B
final, who = np.concatenate(finals), np.concatenate(whos)
sa, sb = rivals.race_stats(final, who, 0), rivals.race_stats(final, who, 1)
# interval for A's win rate: resample weather windows
res = np.where(final[:, :, sim.S_STATUS] == sim.LANDED, final[:, :, sim.S_DIST], 0.0)
won = (who[np.arange(len(res)), res.argmax(1)] == 0) & (res.max(1) > 0)
win_of = np.array([s[0] for s in specs] * a.repeats)
uniq = np.unique(win_of)
rng = np.random.default_rng(0)
boot = [np.concatenate([won[win_of == uniq[i]] for i in rng.integers(0, len(uniq), len(uniq))]).mean()
        for _ in range(5000)]
lo, hi = np.quantile(boot, [0.025, 0.975])
print(f"races {len(res)}   A flies {a.seats} of {rivals.SIZE} seats, fair share of wins {a.seats / rivals.SIZE:.3f}")
print(f"A wins {won.mean():.3f}  [{lo:.3f}, {hi:.3f}]")
for name, s in (("A", sa), ("B", sb)):
    print(name, {k: round(v, 3) for k, v in s.items() if k not in ("win_rate", "fair_share")})
if a.out:
    json.dump(dict(a=sa, b=sb, a_wins=float(won.mean()), lo=float(lo), hi=float(hi), seats=a.seats,
                   won=won.astype(int).tolist(), window=win_of.tolist(),
                   a_result=res[who == 0].reshape(len(res), -1).mean(1).tolist()), open(a.out, "w"))
