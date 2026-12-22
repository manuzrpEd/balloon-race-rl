"""The map for the README: flying area, closed airspace, launch box and the race launch sites."""
import io
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import shapefile
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

from gbrace import geo, launches
from gbrace import windows as W

INK, INK2 = "#191919", "#666666"
SEA, LAND, CLOSED = "#dcebfb", "#f4f3ef", "#f3d9d6"
BLUE, ORANGE = "#257de0", "#f47230"

zone, _ = geo.load()
lats, lons = geo.grid_axes()
closed = np.asarray(geo.RULES_2021)
cls = np.where(zone == 0, 0, np.where(closed[zone], 2, 1))

plt.rcParams["hatch.linewidth"] = 0.45
plt.rcParams["hatch.color"] = "#dba9a3"
fig, ax = plt.subplots(figsize=(11.5, 7.6), dpi=140)
ax.pcolormesh(lons, lats, cls, cmap=ListedColormap([SEA, LAND, CLOSED]), shading="auto", rasterized=True)
# hatch the closed airspace so it does not rely on colour alone
ax.contourf(lons, lats, (cls == 2).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])

raw = requests.get(geo.NE_URL, timeout=120).content
zf = zipfile.ZipFile(io.BytesIO(raw))
stem = "ne_50m_admin_0_countries"
reader = shapefile.Reader(shp=io.BytesIO(zf.read(stem + ".shp")), dbf=io.BytesIO(zf.read(stem + ".dbf")),
                          shx=io.BytesIO(zf.read(stem + ".shx")))
for shp in reader.iterShapes():
    x0, y0, x1, y1 = shp.bbox
    if x1 < W.LON_MIN or x0 > W.LON_MAX or y1 < W.LAT_MIN or y0 > W.LAT_MAX:
        continue
    pts = np.array(shp.points)
    parts = list(shp.parts) + [len(pts)]
    for a, b in zip(parts[:-1], parts[1:]):
        ax.plot(pts[a:b, 0], pts[a:b, 1], color="#b9b6ad", lw=0.45, zorder=2)

b = launches.BOX
ax.add_patch(Rectangle((b[2], b[0]), b[3] - b[2], b[1] - b[0], fill=False, ec=ORANGE, lw=2.0, zorder=4))

offsets = {"Torun": (-0.9, -1.5), "St. Gallen": (0.9, -1.3), "Munster": (-0.9, 0.9), "Metz": (-0.9, -1.4),
           "Gladbeck": (-0.9, -0.6)}
for date, (name, lat, lon, _) in W.RACES.items():
    ax.plot(lon, lat, "o", ms=8, color=BLUE, mec="white", mew=1.6, zorder=6)
    dx, dy = offsets[name]
    ax.text(lon + dx, lat + dy, f"{name} {date[:4]}", color=INK, fontsize=9, zorder=7,
            ha="left" if dx > 0 else "right",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))

ax.set_xlim(W.LON_MIN, W.LON_MAX)
ax.set_ylim(W.LAT_MIN, W.LAT_MAX)
ax.set_aspect(1.0 / np.cos(np.radians(52.0)))
ax.set_xticks(range(-30, 61, 15))
ax.set_yticks(range(30, 73, 10))
ax.set_xticklabels([f"{abs(v)}°{'W' if v < 0 else 'E' if v > 0 else ''}" for v in range(-30, 61, 15)])
ax.set_yticklabels([f"{v}°N" for v in range(30, 73, 10)])
ax.tick_params(colors=INK2, labelsize=8.5, length=0)
for s in ax.spines.values():
    s.set_color("#c2c2c2")
handles = [Patch(fc=LAND, ec="#b9b6ad", label="Open land: landing counts"),
           Patch(fc=CLOSED, ec="#dba9a3", hatch="////", label="Closed airspace: entering voids the flight"),
           Patch(fc=SEA, ec="#b9b6ad", label="Sea: may be crossed, landing does not count"),
           Line2D([], [], marker="o", ls="", ms=8, color=BLUE, mec="white", mew=1.6, label="Race launch sites, 2021 to 2026"),
           Patch(fc="none", ec=ORANGE, lw=2, label="Launch box used in training")]
leg = ax.legend(handles=handles, loc="lower left", fontsize=8.8, frameon=True, framealpha=0.95, edgecolor="#e7e7e7")
for t in leg.get_texts():
    t.set_color(INK)
fig.text(0.012, 0.965, "The flying area", fontsize=15, color=INK, weight="bold", ha="left")
fig.text(0.012, 0.93, "Winds and forecasts cover 30 to 72°N, 30°W to 60°E. Closed airspace follows the rule reported for the 2021 race.",
         fontsize=9.5, color=INK2, ha="left")
fig.subplots_adjust(left=0.045, right=0.99, bottom=0.05, top=0.9)
fig.savefig("docs/img/region.png", facecolor="white")
print("saved docs/img/region.png")
