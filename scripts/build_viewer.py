"""Build the standalone viewer page from the replayed tracks: docs/viewer/index.html.

    python scripts/build_viewer.py

Reads runs/viewer/solo.json, race_see.json and race_blind.json (scripts/export_viewer.py) and the land grid.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from gbrace import geo
from gbrace import windows as W

SRC = Path("runs/viewer")


def slim(tr):
    out = dict(t0=tr["t"][0], te=tr["t"][-1], la=[round(v, 2) for v in tr["lat"]], lo=[round(v, 2) for v in tr["lon"]],
               z=[int(v // 10) for v in tr["z"]], s=tr["sand"], end=tr["end"], km=tr["km"])
    if tr.get("learner"):
        out["learner"] = True
    return out


def label(v):
    d = datetime.strptime(v["window"], "%Y%m%d")
    if v["split"] == "race":
        site = W.RACES[d.strftime("%Y-%m-%d")][0]
        return f"Race date {d.year}, from {site}"
    ns = "N" if v["lat"] >= 0 else "S"
    ew = "E" if v["lon"] >= 0 else "W"
    return f"2026 weather, {d.day} {d.strftime('%b')}, from {abs(v['lat']):.1f}°{ns} {abs(v['lon']):.1f}°{ew}"


parts = {n: json.load(open(SRC / f"{n}.json")) for n in ("solo", "race_see", "race_blind") if (SRC / f"{n}.json").exists()}
first = next(iter(parts.values()))
launches = []
for key, v in first.items():
    L = dict(id=key, label=label(v), split=v["split"], lat=v["lat"], lon=v["lon"], solo={}, race={})
    if v["split"] == "race":                        # the official page of that edition (the first race was in 1906)
        n = {2021: 64, 2022: 65, 2024: 67, 2025: 68, 2026: 69}[int(v["window"][:4])]
        L.update(edition=f"{n}th", official=f"https://legends.gordonbennett.aero/{n}th-coupe-aeronautique-gordon-bennett/")
    if "solo" in parts:
        L["solo"] = {n: slim(t) for n, t in parts["solo"][key]["tracks"].items() if not n.startswith("hind")}
    for p in ("race_see", "race_blind"):
        if p in parts:
            L["race"].update({n: [slim(t) for t in seats] for n, seats in parts[p][key]["tracks"].items()})
    launches.append(L)

zone, _ = geo.load()
lats, lons = geo.grid_axes()
z = np.asarray(zone)
if lats[0] < lats[-1]:
    z = z[::-1]                                     # north first
flat = z.ravel().astype(int)
cut = np.flatnonzero(np.diff(flat)) + 1
starts = np.concatenate([[0], cut])
runs = np.diff(np.concatenate([starts, [flat.size]]))
rle = np.stack([runs, flat[starts]], 1).ravel().tolist()
data = dict(launches=launches, map=dict(w=int(z.shape[1]), h=int(z.shape[0]), lat0=float(max(lats)), lon0=float(min(lons)),
                                        step=float(geo.STEP), rle=rle))
html = open("scripts/viewer_template.html", encoding="utf-8").read().replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
out = Path("docs/viewer/index.html")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html, encoding="utf-8")
print(out, f"{out.stat().st_size / 1e6:.1f} MB", len(launches), "launches", "parts:", list(parts))
