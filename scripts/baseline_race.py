"""Optimiser on the forecast and with hindsight, on the race windows. A first look, not a scored result."""
import time
import numpy as np
from gbrace import sim, geo, data, planner, launches

world = data.load_world(splits=("race",))
STATUS = {0: "flying", 1: "landed", 2: "sea", 3: "closed", 4: "crash", 5: "out"}
real = {"20210821": 1560, "20220902": 1572, "20240914": 2111, "20250905": 1359, "20260828": 1555}
for spec in launches.launch_set(world, "race", 1):
    name = world.names[spec[0]]
    row = [name, f"real winner {real[name]} km |"]
    for label, kw in (("forecast", dict()), ("hedged", dict(spread=2.0)), ("hindsight", dict(hindsight=True))):
        t0 = time.time()
        S = planner.fly_mpc(world, geo.RULES_2021, spec, **kw)
        row.append(f"{label}: {int(S[sim.S_DIST])} km {S[sim.S_T]-spec[1]:.0f} h {STATUS[int(S[sim.S_STATUS])]} ({time.time()-t0:.0f}s) |")
    print(" ".join(row), flush=True)
