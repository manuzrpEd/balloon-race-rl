"""Kill test K1: does the simulator give plausible flights? Fly simple strategies on the race windows."""
import sys
import numpy as np
from gbrace import sim, geo, data
from gbrace import windows as W

world = data.load_world(splits=("race",))
rules = geo.RULES_ALL_OPEN if "open" in sys.argv else geo.RULES_2021
args = world.args(rules)
sites = {d.replace("-", ""): v for d, v in W.RACES.items()}
STATUS = {0: "flying", 1: "landed", 2: "sea", 3: "closed", 4: "crash", 5: "out"}

def fly(wi, action, land_ballast=40.0, verbose=False):
    name, lat, lon, _ = sites[world.names[wi]]
    S = np.zeros(sim.N_S)
    sim.launch(S, wi, world.doy[wi], 20.0, lat, lon, world.zone, world.terrain)
    log = []
    for k in range(230):
        a = sim.A_LAND if S[sim.S_MB] < land_ballast else action
        sim.advance(S, a, *args, -1, 0.0, 0.0)
        if verbose and k % 8 == 0:
            log.append((round(float(S[sim.S_T]) - 20, 1), int(S[sim.S_Z]), int(S[sim.S_MB]), round(float(S[sim.S_MG]), 1), round(float(S[sim.S_DT]), 1), int(S[sim.S_DIST])))
        if S[sim.S_STATUS] != sim.FLYING:
            break
    return S, log

S, log = fly(2, 3, verbose=True)
print("trace (h, z, ballast, gas, dT, km) hold 1500 m, 2024:", STATUS[int(S[sim.S_STATUS])], round(float(S[sim.S_W]), 2))
for row in log: print("  ", row)
for wi in range(len(world.names)):
    row = []
    for a in list(range(sim.N_ALT)) + [sim.A_FREE]:
        S, _ = fly(wi, a)
        row.append(f"{int(S[sim.S_DIST])}km/{S[sim.S_T]-20:.0f}h/{STATUS[int(S[sim.S_STATUS])][:3]}")
    print(world.names[wi], sites[world.names[wi]][0]); print("   ", "  ".join(row))
