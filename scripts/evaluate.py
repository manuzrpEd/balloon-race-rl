"""Fly a method on a fixed launch set and save one row per launch.

    python scripts/evaluate.py --split valid --method mpc --spread 2
    python scripts/evaluate.py --split valid --method ppo --model runs/run1/best.pt
    python scripts/evaluate.py --split valid --method hold --level 3
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from gbrace import data, env as E, geo, launches, planner, ppo, sim

RULES = {"2021": geo.RULES_2021, "open_east": geo.RULES_OPEN_EAST, "open": geo.RULES_ALL_OPEN}
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="valid")
ap.add_argument("--per-window", type=int, default=6)
ap.add_argument("--method", required=True, choices=("mpc", "hindsight", "ppo", "hold"))
ap.add_argument("--spread", type=float, default=0.0)
ap.add_argument("--pop", type=int, default=384)
ap.add_argument("--model", default=None)
ap.add_argument("--level", type=int, default=3)
ap.add_argument("--reserve", type=float, default=40.0)
ap.add_argument("--rules", default="2021")
ap.add_argument("--tag", default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--noise", type=float, default=0.0, help="1 = uncertain balloon and air")
ap.add_argument("--replan", type=int, default=1, help="blocks of 3 h flown between two re-plans of the optimiser")
a = ap.parse_args()

world = data.load_world(splits=(a.split,))
rules = RULES[a.rules]
specs = launches.launch_set(world, a.split, a.per_window, seed=123)
tag = a.tag or (f"{a.method}" + (f"_s{a.spread:g}" if a.method == "mpc" else "") +
                (f"_l{a.level}" if a.method == "hold" else ""))
out = Path("runs/eval") / f"{a.split}_{a.rules}{'n' if a.noise else ''}_{tag}.json"
out.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
if a.method == "ppo":
    net = ppo.load(a.model)
    final = E.fly_policy(world, rules, specs, ppo.greedy(net), a.noise)
elif a.method == "hold":
    def act(obs):
        ballast = obs[:, 1] * 600.0
        return np.where(ballast < a.reserve, sim.A_LAND, a.level)
    final = E.fly_policy(world, rules, specs, act, a.noise)
else:
    final = np.zeros((len(specs), sim.N_S))
    for i, spec in enumerate(specs):
        final[i] = planner.fly_mpc(world, rules, spec, spread=a.spread, hindsight=a.method == "hindsight",
                                   n_pop=a.pop, seed=a.seed + i, noise=a.noise, replan_blocks=a.replan)
        print(i, len(specs), int(final[i, sim.S_DIST]), int(final[i, sim.S_STATUS]), round(time.time() - t0), flush=True)
rows = [dict(window=world.names[s[0]], t0=s[1], lat=s[2], lon=s[3], km=float(f[sim.S_DIST]),
             status=int(f[sim.S_STATUS]), hours=float(f[sim.S_T] - f[sim.S_T0]),
             result=float(sim.result_km(f)), end_lat=float(f[sim.S_LAT]), end_lon=float(f[sim.S_LON]))
        for s, f in zip(specs, final)]
json.dump(rows, open(out, "w"))
s = ppo.summarise(final)
print(out, {k: round(v, 3) for k, v in s.items()}, "seconds", round(time.time() - t0))
