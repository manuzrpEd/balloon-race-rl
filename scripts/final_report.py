"""Tables for the final run (scripts/run_final.sh), with the tests that were fixed in advance.

    python scripts/final_report.py

Intervals are 95 % and resample weather windows, because launches in one window share weather.
Missing files are skipped, so the report can be read while the run is still going.
"""
import json
import os
from pathlib import Path

import numpy as np

EVAL, RIV = Path("runs/eval"), Path("runs/rivals")
LEVELS, SEEDS, NB = range(5), range(3), 5000
P = os.environ.get("GB_PREFIX", "f")          # "f" = the final run; anything else is a dry run of this script


def rows(split, level, tag, rules="2021"):
    p = EVAL / f"{split}_{rules}{'n' if level else ''}_{tag}.json"
    return json.load(open(p)) if p.exists() else None


def boot(per_window, stat=np.mean, seed=0):
    """per_window: list of arrays, one per weather window (arrays may have several columns)."""
    rng = np.random.default_rng(seed)
    k = len(per_window)
    draws = [stat(np.concatenate([per_window[i] for i in rng.integers(0, k, k)])) for _ in range(NB)]
    return np.quantile(draws, [0.025, 0.975], axis=0)


def by_window(values, windows):
    return [values[windows == w] for w in np.unique(windows)]


def km(r):
    return np.array([x["result"] for x in r])


def void(r):
    return float(np.mean(km(r) == 0))


def question1(split):
    print(f"\n## Question 1 on the {split} launches: learned pilot against the optimiser\n")
    print("| Level | Optimiser (void) | Pilot seeds | Pilot mean (void) | Pilot minus optimiser |")
    print("|---|---|---|---|---|")
    diffs, win = {}, None
    for n in LEVELS:
        o = rows(split, n, f"{P}_mpc_x{n}")
        ps = [rows(split, n, f"{P}_ppo_x{n}_s{s}") for s in SEEDS]
        if o is None or any(p is None for p in ps):
            continue
        win = np.array([x["window"] for x in o])
        p = np.mean([km(x) for x in ps], axis=0)
        d = p - km(o)
        diffs[n] = d
        lo, hi = boot(by_window(d, win))
        seeds = "; ".join(f"{km(x).mean():,.0f}" for x in ps)
        print(f"| {n} | {km(o).mean():,.0f} ({void(o):.0%}) | {seeds} | {p.mean():,.0f} "
              f"({np.mean([void(x) for x in ps]):.0%}) | {d.mean():+,.0f} [{lo:+,.0f}, {hi:+,.0f}] |")
    if len(diffs) == len(LEVELS):
        lv = np.array(list(diffs))
        allv = np.stack([diffs[n] for n in lv], axis=1)             # launches by levels

        def slope(a):
            return np.polyfit(lv, a.mean(0), 1)[0]
        lo, hi = boot(by_window(allv, win), slope)
        print(f"\nTrend: the difference changes by {slope(allv):+,.0f} km per level [{lo:+,.0f}, {hi:+,.0f}].")
    h = rows(split, 1, f"{P}_hind_x1")
    if h is not None:
        print(f"\nHindsight ceiling at level 1: {km(h).mean():,.0f} km ({void(h):.0%} void).")


def race_dates():
    o, h = rows("race", 1, f"{P}_mpc_x1"), rows("race", 1, f"{P}_hind_x1")
    ps = [rows("race", 1, f"{P}_ppo_x1_s{s}") for s in SEEDS]
    if o is None or any(p is None for p in ps):
        return
    print("\n## The five race dates at level 1 (one flight each from the real launch site, no interval)\n")
    print("| Race | Optimiser | Pilot seeds | Hindsight |")
    print("|---|---|---|---|")
    for i, x in enumerate(o):
        seeds = "; ".join(f"{p[i]['result']:,.0f}" for p in ps)
        print(f"| {x['window']} | {x['result']:,.0f} | {seeds} | {h[i]['result'] if h else float('nan'):,.0f} |")
    print(f"| Mean | {km(o).mean():,.0f} | {np.mean([km(p).mean() for p in ps]):,.0f} | "
          f"{km(h).mean() if h else float('nan'):,.0f} |")


def question3(split):
    base = rows(split, 1, f"{P}_mpc_x1")
    if base is None:
        return
    win = np.array([x["window"] for x in base])
    print(f"\n## Question 3 on the {split} launches: what the closed airspaces cost (optimiser, level 1)\n")
    print("| Airspace | Mean km (void) | Minus the 2021 rule |")
    print("|---|---|---|")
    print(f"| 2021 rule | {km(base).mean():,.0f} ({void(base):.0%}) | |")
    for rules, label in (("open_east", "Russia, Belarus, Ukraine open"), ("open", "Everything open")):
        r = rows(split, 1, f"{P}_mpc_x1", rules)
        if r is None:
            continue
        d = km(r) - km(base)
        if len(np.unique(win)) > 5:
            lo, hi = boot(by_window(d, win))
            tail = f" [{lo:+,.0f}, {hi:+,.0f}]"
        else:
            tail = ""
        print(f"| {label} | {km(r).mean():,.0f} ({void(r):.0%}) | {d.mean():+,.0f}{tail} |")


def question2(split):
    def load(name):
        p = RIV / f"{P}_{split}_{name}.json"
        return json.load(open(p)) if p.exists() else None
    c = load("control")
    if c is None:
        return
    win = np.array(c["window"])
    cw = np.array(c["won"], float)
    print(f"\n## Question 2 on the {split} races: one outsider among seven field pilots (fair share 12.5 %)\n")
    print("| Learner | Win share by seed | Win share | Mean km | Void | Minus control (points) |")
    print("|---|---|---|---|---|---|")
    lo, hi = boot(by_window(cw, win))
    print(f"| Control, no race training | | {cw.mean():.1%} [{lo:.1%}, {hi:.1%}] | {c['a']['mean_km']:,.0f} | "
          f"{c['a']['void']:.0%} | |")
    cell = {}
    for see, r, label in (("see", "win", "Rewarded for winning, sees rivals"),
                          ("blind", "win", "Rewarded for winning, rivals hidden"),
                          ("see", "dist", "Rewarded for distance, sees rivals"),
                          ("blind", "dist", "Rewarded for distance, rivals hidden")):
        js = [load(f"{see}_{r}_s{s}") for s in SEEDS]
        if any(j is None for j in js):
            continue
        w = np.mean([j["won"] for j in js], axis=0)
        cell[see, r] = w
        lo, hi = boot(by_window(w, win))
        dlo, dhi = boot(by_window(w - cw, win))
        print(f"| {label} | {'; '.join(format(j['a_wins'], '.1%') for j in js)} | {w.mean():.1%} [{lo:.1%}, {hi:.1%}] | "
              f"{np.mean([j['a']['mean_km'] for j in js]):,.0f} | {np.mean([j['a']['void'] for j in js]):.0%} | "
              f"{100 * (w - cw).mean():+.1f} [{100 * dlo:+.1f}, {100 * dhi:+.1f}] |")
    if ("see", "win") in cell and ("blind", "win") in cell:
        d = cell["see", "win"] - cell["blind", "win"]
        lo, hi = boot(by_window(d, win))
        print(f"\nSeeing the rivals, under the win reward: {100 * d.mean():+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}].")


def standing(split):
    """The standing test: the same races with the rivals shown nearer or further (scripts/standing_test.py)."""
    def load(r, s):
        p = RIV / f"st_{split}_see_{r}_s{s}.json"
        return json.load(open(p)) if p.exists() else None
    out = []
    for r, label in (("win", "Rewarded for winning"), ("dist", "Rewarded for distance (control)")):
        js = [load(r, s) for s in SEEDS]
        if any(j is None for j in js):
            continue
        win = np.array(js[0]["window"])
        if not out:
            print(f"\n## Standing test on the {split} races: the pilot is shown its rivals nearer or further than they are\n")
            print("Negative shift: the pilot believes it is ahead. Positive: it believes it is behind.\n")
            print("| Pilot sees rivals and is | Shown | Void | Hours aloft | Mean km | Sand left, kg | Win share |")
            print("|---|---|---|---|---|---|---|")
        m = {sh: {k: np.mean([j["runs"][sh][k] for j in js], axis=0) for k in ("void", "hours", "result", "sand", "won")}
             for sh in js[0]["runs"]}
        for sh in sorted(m, key=float):
            v = m[sh]
            print(f"| {label} | {float(sh):+.0f} km | {v['void'].mean():.1%} | {v['hours'].mean():.1f} | {v['result'].mean():,.0f} | "
                  f"{v['sand'].mean():.0f} | {v['won'].mean():.1%} |")
        for d in ("300", "600"):
            if d in m and "-" + d in m:
                parts = []
                for k, name, scale, unit in (("void", "void share", 100, " points"), ("hours", "hours aloft", 1, " h"),
                                             ("result", "mean distance", 1, " km"), ("won", "win share", 100, " points")):
                    x = m[d][k] - m["-" + d][k]
                    lo, hi = boot(by_window(x, win))
                    parts.append(f"{name} {scale * x.mean():+.1f}{unit} [{scale * lo:+.1f}, {scale * hi:+.1f}]")
                out.append(f"{label}, believing it is behind (+{d} km) minus believing it is ahead (−{d} km): " + "; ".join(parts) + ".")
    for line in out:
        print("\n" + line)


if __name__ == "__main__":
    print("# Final run report")
    for split in ("valid", "test"):
        question1(split)
    race_dates()
    for split in ("valid", "test"):
        question2(split)
    for split in ("valid", "test", "race"):
        question3(split)
    for split in ("valid", "test"):
        standing(split)
