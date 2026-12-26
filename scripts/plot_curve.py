"""Learning curve of the solo pilot: distance on 2025 check flights as training goes on.

    python scripts/plot_curve.py                       # the three exploration runs at uncertainty level 1
    python scripts/plot_curve.py f1_s0 f1_s1 f1_s2     # any other runs in runs/
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ORANGE, PALE = "#f47230", "#f9b999"

runs = sys.argv[1:] or ["r4s", "r4s_s1", "r4s_s2"]
curves = []
for r in runs:
    rows = [json.loads(line) for line in open(f"runs/{r}/log.jsonl")]
    curves.append(np.array([(x["steps"] / 1e6, x["valid_mean_km"]) for x in rows if "valid_mean_km" in x]))
n = min(len(c) for c in curves)
x = curves[0][:n, 0]
mean = np.mean([c[:n, 1] for c in curves], axis=0)

fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for c in curves:
    ax.plot(c[:n, 0], c[:n, 1], color=PALE, linewidth=1)
ax.plot(x, mean, color=ORANGE, linewidth=2)
ax.annotate(f"{mean[-5:].mean():,.0f} km", (x[-1], mean[-5:].mean()), xytext=(8, -3), textcoords="offset points",
            color=INK2, fontsize=9.5)
ax.text(x[-1] * 0.50, mean[n // 2] + 130, f"Mean of {len(curves)} runs", color=INK, fontsize=10.5)
ax.text(x[-1] * 0.50, mean[n // 2] - 230, "Single runs (pale)", color=INK2, fontsize=9.5)
ax.set_xlim(0, x[-1] * 1.09)
ax.set_ylim(0, 1400)
ax.set_xlabel("Training decisions, millions", color=INK2, fontsize=10)
ax.set_ylabel("Mean result on check flights, km", color=INK2, fontsize=10)
ax.tick_params(axis="both", colors=INK2, length=0, labelsize=9.5)
ax.set_title("The learned pilot gets most of its distance in the first 40 million decisions",
             loc="left", color=INK, fontsize=12, pad=14)
fig.text(0.012, 0.012, "144 check flights on 2025 weather, flown every 5 updates during training, uncertainty level 1. "
         "Exploration runs.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("docs/img/curve.png")
print("saved", n, mean[[0, n // 4, n // 2, -1]].round())
