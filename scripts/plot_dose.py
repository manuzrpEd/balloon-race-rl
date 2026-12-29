"""Distance of the optimiser and the learned pilot as the balloon and air get less predictable.

    python scripts/plot_dose.py                 # exploration runs on the 2025 launches -> docs/img/dose.png
    python scripts/plot_dose.py final test      # the final run on the 2026 launches   -> docs/img/dose_test.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def res(tag, rules="2021n"):
    return np.array([r["result"] for r in json.load(open(f"runs/eval/valid_{rules}_{tag}.json"))])


FINAL = len(sys.argv) > 2 and sys.argv[1] == "final"
if FINAL:
    SPLIT = sys.argv[2]

    def fin(n, tag):
        return np.array([r["result"] for r in json.load(open(f"runs/eval/{SPLIT}_2021{'n' if n else ''}_{tag}.json"))])
    OPT = [fin(n, f"f_mpc_x{n}") for n in range(5)]
    PIL = [[fin(n, f"f_ppo_x{n}_s{s}") for s in range(3)] for n in range(5)]
    OUT = f"docs/img/dose_{SPLIT}.png"
    NOTE = f"{len(OPT[0])} launches on {'2026' if SPLIT == 'test' else '2025'} weather, same launches for both. Final run, fixed budget."
else:
    OPT = [res("mpc_s2_check", "2021"), res("mpc_s2"), res("mpc_s2_x2"), res("mpc_s2_x3"), res("mpc_s2_x4")]
    PIL = [[res(f"ppo_x0_s{s}", "2021") for s in range(3)],
           [res("ppo_r4s"), res("ppo_r4s_s1"), res("ppo_r4s_s2")],
           [res("ppo_r5s_x2"), res("ppo_x2_s1"), res("ppo_x2_s2")],
           [res("ppo_x3"), res("ppo_x3_s1"), res("ppo_x3_s2")],
           [res("ppo_x4"), res("ppo_x4_s1"), res("ppo_x4_s2")]]
    OUT = "docs/img/dose.png"
    NOTE = "72 launches on 2025 weather, same launches for both. Exploration runs, not final results."
x = np.arange(5)
opt = np.array([o.mean() for o in OPT])
seeds = np.array([[p.mean() for p in ps] for ps in PIL])
pil = seeds.mean(1)

fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.plot(x, opt, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
ax.plot(x, pil, color=ORANGE, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
for i in range(5):
    ax.scatter([x[i]] * 3, seeds[i], s=16, color=ORANGE, alpha=0.45, linewidths=0, zorder=2)
ax.text(0.45, opt[0] - 36, "Route optimiser", color=INK, fontsize=10.5)
ax.text(0.12, pil[0] - (255 if FINAL else 165), "Learned pilot (mean of 3 runs;\nsmall dots are the runs)", color=INK, fontsize=10.5, va="top")
ax.annotate(f"{opt[0]:,.0f}", (0, opt[0]), xytext=(-9, -3), textcoords="offset points", ha="right", color=INK2, fontsize=9)
ax.annotate(f"{pil[0]:,.0f}", (0, pil[0]), xytext=(-9, -3), textcoords="offset points", ha="right", color=INK2, fontsize=9)
gap = 6 * np.sign(opt[4] - pil[4]) if abs(opt[4] - pil[4]) < 40 else 0  # keep the two end labels apart
ax.annotate(f"{opt[4]:,.0f}", (4, opt[4]), xytext=(9, -3 + gap), textcoords="offset points", ha="left", color=INK2, fontsize=9)
ax.annotate(f"{pil[4]:,.0f}", (4, pil[4]), xytext=(9, -3 - gap), textcoords="offset points", ha="left", color=INK2, fontsize=9)
ax.set_xlim(-0.35, 4.35)
ax.set_xticks(x)
ax.set_xticklabels(["0\nballoon known", "1\nassumed size", "2", "3", "4"], color=INK2, fontsize=9.5)
ax.set_xlabel("Uncertainty in the balloon and the air (multiple of the assumed size)", color=INK2, fontsize=10)
ax.set_ylabel("Mean result, km", color=INK2, fontsize=10)
ax.set_ylim(500, 1500)
ax.tick_params(axis="y", colors=INK2, length=0, labelsize=9.5)
ax.tick_params(axis="x", length=0)
ax.set_title("Optimiser and learned pilot as the balloon gets less predictable" if FINAL else
             "The optimiser loses more than the learned pilot as the balloon gets less predictable",
             loc="left", color=INK, fontsize=12, pad=14)
fig.text(0.012, 0.012, NOTE, color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT)
print("saved", opt.round(), pil.round())
