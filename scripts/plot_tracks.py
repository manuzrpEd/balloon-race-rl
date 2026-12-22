"""Draw flight tracks on a map of the region: open land, closed airspace and sea.

    python scripts/plot_tracks.py --split race --model runs/run1/best.pt --out runs/figs/race_tracks.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from gbrace import data, env as E, geo, launches, planner, ppo, sim

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="race")
ap.add_argument("--model", default=None)
ap.add_argument("--spread", type=float, default=2.0)
ap.add_argument("--per-window", type=int, default=1)
ap.add_argument("--out", default="runs/figs/tracks.png")
a = ap.parse_args()

world = data.load_world(splits=(a.split,))
rules = geo.RULES_2021
specs = launches.launch_set(world, a.split, a.per_window, seed=123)
closed = np.asarray(rules)
zone = world.zone
shade = np.where(zone == 0, 0, np.where(closed[zone], 2, 1))
lats, lons = geo.grid_axes()


def track_policy(spec, net):
    env = E.VecRace(world, a.split, 1, rules)
    obs = env.reset([spec])
    pts = [(env.S[0, sim.S_LON], env.S[0, sim.S_LAT])]
    act = ppo.greedy(net)
    for _ in range(260):
        obs, _, _ = env.step(act(obs), relaunch=False)
        pts.append((env.S[0, sim.S_LON], env.S[0, sim.S_LAT]))
        if env.S[0, sim.S_STATUS] != sim.FLYING:
            break
    return np.array(pts), env.S[0].copy()


def track_mpc(spec, **kw):
    trace = []
    S = planner.fly_mpc(world, rules, spec, trace=trace, **kw)
    return np.array([(spec[3], spec[2])] + [(p[2], p[1]) for p in trace]), S


n = len(specs)
cols = min(3, n)
rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.6 * rows), squeeze=False)
net = None
if a.model:
    net = ppo.Net()
    net.load_state_dict(torch.load(a.model))
STATUS = {0: "still flying", 1: "landed", 2: "sea", 3: "closed airspace", 4: "crash", 5: "out of time"}
for k, spec in enumerate(specs):
    ax = axes[k // cols][k % cols]
    ax.pcolormesh(lons, lats, shade, cmap=ListedColormap(["#cfe3f5", "#eeeeea", "#e3b6b0"]), shading="auto",
                  rasterized=True)
    runs = [("optimiser, forecast", "#2a78d6", dict(spread=0.0)),
            ("optimiser, hedged", "#1baa6c", dict(spread=a.spread)),
            ("hindsight", "#8a8a86", dict(hindsight=True))]
    for label, colour, kw in runs:
        pts, S = track_mpc(spec, **kw)
        ax.plot(pts[:, 0], pts[:, 1], color=colour, lw=1.8,
                label=f"{label}: {int(sim.result_km(S))} km ({STATUS[int(S[sim.S_STATUS])]})")
        ax.plot(pts[-1, 0], pts[-1, 1], "o", color=colour, ms=5)
    if net is not None:
        pts, S = track_policy(spec, net)
        ax.plot(pts[:, 0], pts[:, 1], color="#e0562c", lw=2.2,
                label=f"learned pilot: {int(sim.result_km(S))} km ({STATUS[int(S[sim.S_STATUS])]})")
        ax.plot(pts[-1, 0], pts[-1, 1], "o", color="#e0562c", ms=6)
    ax.plot(spec[3], spec[2], "k*", ms=11)
    ax.set_xlim(-20, 45)
    ax.set_ylim(34, 68)
    ax.set_title(f"Launch {world.names[spec[0]]}", fontsize=11, loc="left")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True)
    ax.set_xticks([])
    ax.set_yticks([])
for k in range(n, rows * cols):
    axes[k // cols][k % cols].axis("off")
fig.suptitle("Flight tracks. Grey: open land. Red: closed airspace. Blue: sea.", fontsize=12, x=0.01, ha="left")
fig.tight_layout()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=130)
print(a.out)
