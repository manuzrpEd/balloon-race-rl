"""Replay flights and races and save their tracks for the viewer (docs/viewer/index.html).

    python scripts/export_viewer.py solo          # optimiser, pilots, hindsight, airspace rules
    python scripts/export_viewer.py race          # races of eight, rivals seen
    GBRACE_BLIND=1 python scripts/export_viewer.py race    # races of eight, rivals hidden

Needs GBRACE_VIEW=short, and GBRACE_NOISE=1 for the races, as in the final run. Each call writes one file in
runs/viewer/. Launches: the five race dates and the first launch of each 2026 window. Every flight uses the
same seeds as in the final run's scoring, so the solo flights are the scored flights.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from gbrace import data, env as E, geo, launches, planner, ppo, rivals, sim

MODE = sys.argv[1]
LIMIT = int(os.environ.get("VIEWER_LIMIT", "99"))
OUT = Path("runs/viewer")
OUT.mkdir(parents=True, exist_ok=True)
RULES = {"2021": geo.RULES_2021, "open_east": geo.RULES_OPEN_EAST, "open": geo.RULES_ALL_OPEN}
STATUS = ["flying", "landed", "sea", "closed airspace", "crash", "out of time"]


def pack(points, S):
    """points: (t, lat, lon, z, sand) per half hour. Kept hourly, plus the last point."""
    p = np.asarray(points, float)
    keep = sorted(set(range(0, len(p), 2)) | {len(p) - 1})
    p = p[keep]
    return dict(t=np.round(p[:, 0], 2).tolist(), lat=np.round(p[:, 1], 3).tolist(), lon=np.round(p[:, 2], 3).tolist(),
                z=np.round(p[:, 3], -1).astype(int).tolist(), sand=np.round(p[:, 4]).astype(int).tolist(),
                end=STATUS[int(S[sim.S_STATUS])], km=int(round(sim.result_km(S))), flown=int(round(S[sim.S_DIST])))


def row(S):
    return (S[sim.S_T], S[sim.S_LAT], S[sim.S_LON], S[sim.S_Z], S[sim.S_MB])


def fly_pilots(world, specs, net, noise):
    env = E.VecRace(world, "train", len(specs), geo.RULES_2021, noise=noise)
    obs = env.reset(specs)
    pts = [[row(env.S[i])] for i in range(len(specs))]
    final = [None] * len(specs)
    act = ppo.greedy(net)
    for _ in range(260):
        a = act(obs)
        a = np.where([f is None for f in final], a, sim.A_LAND)
        obs, _, _ = env.step(a, relaunch=False)
        for i in range(len(specs)):
            if final[i] is None:
                pts[i].append(row(env.S[i]))
                if env.S[i, sim.S_STATUS] != sim.FLYING:
                    final[i] = env.S[i].copy()
        if all(f is not None for f in final):
            break
    return [pack(pts[i], final[i] if final[i] is not None else env.S[i]) for i in range(len(specs))]


def chosen(world, split):
    """(index in the split's launch set, spec): every race date, or the first launch of each 2026 window."""
    specs = launches.launch_set(world, split, 6, seed=123)
    idx = range(len(specs)) if split == "race" else range(0, len(specs), 6)
    return [(i, specs[i]) for i in idx][:LIMIT]


res = {}
for split in ("race", "test"):
    world = data.load_world(splits=(split,))
    picks = chosen(world, split)
    specs = [s for _, s in picks]
    for i, s in picks:
        res[f"{split}{i}"] = dict(split=split, window=world.names[s[0]], t0=s[1], lat=round(s[2], 3), lon=round(s[3], 3), tracks={})
    keys = [f"{split}{i}" for i, _ in picks]
    if MODE == "solo":
        for n in range(5):
            for sd in range(3):
                for k, tr in zip(keys, fly_pilots(world, specs, ppo.load(f"runs/f{n}_s{sd}/best.pt"), float(n))):
                    res[k]["tracks"][f"pilot{sd}_x{n}"] = tr
            print(split, "pilots level", n, flush=True)
        jobs = [(f"opt_x{n}", "2021", n, False) for n in range(5)] + [("hind_x1", "2021", 1, True),
                                                                      ("opt_x1_open_east", "open_east", 1, False),
                                                                      ("opt_x1_open", "open", 1, False)]
        for name, rules, n, hind in jobs:
            for (i, s), k in zip(picks, keys):
                trace = []
                S = planner.fly_mpc(world, RULES[rules], s, spread=2.0, hindsight=hind, n_pop=384, seed=i,
                                    noise=float(n), replan_blocks=1, trace=trace)
                S0 = np.zeros(sim.N_S)
                sim.launch(S0, s[0], world.doy[s[0]], s[1], s[2], s[3], world.zone, world.terrain, float(n),
                           launches.spec_seed(s))
                res[k]["tracks"][name] = pack([row(S0)] + [p[:5] for p in trace], S)
            print(split, name, flush=True)
    else:
        blind = E.BLIND
        field = [rivals.load_net("runs/f1_s0/best.pt"), rivals.load_net("runs/f1_s1/best.pt")]
        tag = "blind" if blind else "see"
        learners = [(f"{tag}_win", f"runs/fr_{tag}_win_s0/last.pt", 0.0), (f"{tag}_dist", f"runs/fr_{tag}_dist_s0/last.pt", 0.0)]
        if not blind:
            learners += [("control", "runs/f1_s2/best.pt", 0.0), ("see_win_behind", "runs/fr_see_win_s0/last.pt", 300.0),
                         ("see_win_ahead", "runs/fr_see_win_s0/last.pt", -300.0)]
        G, N = len(specs), rivals.SIZE
        mine = (np.arange(N)[None, :] + np.arange(G)[:, None]) % N == 0
        for name, path, sh in learners:
            A = rivals.load_net(path)
            fns = [rivals.sampler(A, 100)] + [rivals.sampler(field[i % 2], 200 + 10 * i) for i in range(N - 1)]
            trace = []
            final, who = E.fly_groups(world, geo.RULES_2021, specs, fns, N, seed=0,
                                      shift=np.where(mine, sh, 0.0) if sh else None, trace=trace)
            T = np.stack(trace)                                   # (step, race, seat, state)
            for g, k in enumerate(keys):
                seats = []
                for j in range(N):
                    st = T[:, g, j, sim.S_STATUS]
                    last = int(np.argmax(st != sim.FLYING)) if (st != sim.FLYING).any() else len(st) - 1
                    tr = pack([row(T[q, g, j]) for q in range(last + 1)], final[g, j])
                    tr["learner"] = bool(mine[g, j])
                    seats.append(tr)
                res[k]["tracks"][name] = seats
            print(split, name, flush=True)
name = "solo" if MODE == "solo" else ("race_blind" if E.BLIND else "race_see")
json.dump(res, open(OUT / f"{name}.json", "w"), separators=(",", ":"))
print("saved", OUT / f"{name}.json")
