"""Balloon physics and the race, compiled with Numba.

One balloon is a row of numbers (see the S_* indices). Everything here is plain arrays so that
thousands of balloons can be stepped in parallel loops.

Vertical model (first principles; see docs/DECISIONS.md for the assumptions):
  - Standard atmosphere. Hydrogen at ambient pressure, at ambient temperature plus a superheat dT.
  - Net lift = gas mass * (ratio * Tgas / Tair - 1) - (fixed mass + ballast).
  - The envelope holds at most V_MAX; gas beyond that is vented at once (the balloon's ceiling).
  - Vertical speed is the speed at which drag balances net lift.
  - dT relaxes to a day or night value, and changes adiabatically when the balloon climbs or sinks.
The pilot's hand skills are a fixed rule: given a target height it drops sand or valves gas only
when the balloon is not already heading there.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import windows as W

# ---------------------------------------------------------------- constants
G = 9.80665
R_AIR = 287.05
RATIO = 14.37              # molar mass of air over hydrogen
V_MAX = 1000.0             # m3
M_FIX = 520.0              # kg: envelope, net, basket, crew, equipment
AREA = 121.0               # m2, cross-section of the full envelope
CD = 0.45
TAU = 1200.0               # s, gas temperature relaxation time
DT_DAY = 16.0              # K, superheat in full sun
DT_NIGHT = -4.0            # K, at night
LEAK = 0.005               # share of the gas lost per hour (diffusion, small valve losses, rough air)
LAPSE_GAP = 0.00326        # K per m: dry adiabat minus the standard lapse rate
DT = 30.0                  # s, physics step
N_SUB = 60                 # physics steps per decision (30 minutes)
STEP_H = DT * N_SUB / 3600.0
CLEAR = 200.0              # m, height kept above terrain
W_CRASH = 3.0              # m/s, touching down faster than this is a crash
BALLAST_MAX = 600.0        # kg, cap on ballast at launch
DB_MAX = 25.0              # kg of sand per physics step
DV_MAX = 40.0              # kg of lift valved per physics step
R_EARTH = 6371.0           # km
# What a crew cannot calculate in advance (only active when a flight is launched with noise > 0).
# All sizes are assumptions, fixed before any comparison was run. See docs/DECISIONS.md.
LEAK_SD = 0.5              # spread of the log of the per-flight leak rate (about 0.3 to 0.8 % per hour)
SUN_SD = 0.275             # spread of the solar heating factor around 1 (cloud cover)
SUN_MIN, SUN_MAX = 0.55, 1.375   # overcast and clear sky, as factors on the nominal 16 K
SUN_TAU = 6.0 * 3600.0     # s, how long cloud conditions persist
WAIR_TAU = 300.0           # s, how long a patch of rising or sinking air persists
WAIR_CALM = 0.10           # m/s, typical vertical air speed at night, over sea, or high up
WAIR_DAY = 0.3             # m/s, by day over land below 2,000 m above ground (thermals)

ALT = np.array([300.0, 600.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4200.0, 5000.0])
N_ALT = ALT.size
A_FREE = N_ALT             # let the balloon float, no sand or gas spent
A_LAND = N_ALT + 1
N_ACT = N_ALT + 2

# state indices
S_LAT, S_LON, S_Z, S_MG, S_MB, S_DT, S_T, S_LAT0, S_LON0, S_STATUS, S_W, S_WIN, S_DOY, S_DIST, S_MG0, \
    S_T0, S_MB0, S_NOISE, S_LEAKF, S_SUN, S_WLAT, S_WAIR, S_RNG = range(23)
N_S = 23
FLYING, LANDED, SEA_END, CLOSED_END, CRASH_END, OUT_END = 0.0, 1.0, 2.0, 3.0, 4.0, 5.0

GEO_STEP = 0.1
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = float(W.LAT_MIN), float(W.LAT_MAX), float(W.LON_MIN), float(W.LON_MAX)
T_END = float(W.WINDOW_H) - 0.5
WIND_SCALE = 0.01


@njit(cache=True)
def temp(z):
    return 288.15 - 0.0065 * z


@njit(cache=True)
def rho(z):
    return 101325.0 * (1.0 - 2.25577e-5 * z) ** 5.25588 / (R_AIR * temp(z))


def _level_heights():
    p = np.array(W.LEVELS_HPA, dtype=np.float64) * 100.0
    return (1.0 - (p / 101325.0) ** (1.0 / 5.25588)) / 2.25577e-5


LEVEL_Z = _level_heights()          # ascending, 111 m to 5574 m
N_LEV = LEVEL_Z.size


@njit(cache=True)
def sin_sun(lat, lon, doy, hour_utc):
    """Sine of the sun's elevation."""
    decl = -0.40910 * math.cos(2.0 * math.pi * (doy + 10.0) / 365.0)
    ha = (hour_utc + lon / 15.0 - 12.0) * math.pi / 12.0
    la = lat * math.pi / 180.0
    return math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)


@njit(cache=True)
def dist_km(lat1, lon1, lat2, lon2):
    p1, p2 = lat1 * math.pi / 180.0, lat2 * math.pi / 180.0
    dl = (lon2 - lon1) * math.pi / 180.0
    a = math.sin((p2 - p1) / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * R_EARTH * math.asin(min(1.0, math.sqrt(a)))


@njit(cache=True)
def geo_at(zone, terrain, lat, lon):
    i = int((lat - LAT_MIN) / GEO_STEP + 0.5)
    j = int((lon - LON_MIN) / GEO_STEP + 0.5)
    if i < 0 or j < 0 or i >= zone.shape[0] or j >= zone.shape[1]:
        return -1, 0.0
    return zone[i, j], terrain[i, j]


@njit(cache=True)
def _field(arr, z, lat, lon):
    """Trilinear wind from one (level, lat, lon, 2) field. Rows run north to south."""
    k = 0
    while k < N_LEV - 2 and z > LEVEL_Z[k + 1]:
        k += 1
    fz = (z - LEVEL_Z[k]) / (LEVEL_Z[k + 1] - LEVEL_Z[k])
    fz = min(1.0, max(0.0, fz))
    y = min(max(LAT_MAX - lat, 0.0), arr.shape[1] - 1.001)
    x = min(max(lon - LON_MIN, 0.0), arr.shape[2] - 1.001)
    i, j = int(y), int(x)
    fy, fx = y - i, x - j
    u = 0.0
    v = 0.0
    for dk in range(2):
        wk = fz if dk == 1 else 1.0 - fz
        for di in range(2):
            wi = fy if di == 1 else 1.0 - fy
            for dj in range(2):
                wj = fx if dj == 1 else 1.0 - fx
                wgt = wk * wi * wj
                u += wgt * arr[k + dk, i + di, j + dj, 0]
                v += wgt * arr[k + dk, i + di, j + dj, 1]
    return u * WIND_SCALE, v * WIND_SCALE


@njit(cache=True)
def wind(truth, fc, n_lead, win, cyc, t, z, lat, lon):
    """Wind in m/s. cyc < 0: the true wind. cyc >= 0: forecast run number cyc of the window."""
    if cyc < 0:
        x = min(max(t / 3.0, 0.0), truth.shape[1] - 1.001)
        a = int(x)
        f = x - a
        u0, v0 = _field(truth[win, a], z, lat, lon)
        u1, v1 = _field(truth[win, a + 1], z, lat, lon)
    else:
        nl = n_lead[win, cyc]
        x = min(max((t - 12.0 * (cyc + 1)) / 6.0, 0.0), nl - 1.001)
        a = int(x)
        f = x - a
        u0, v0 = _field(fc[win, cyc, a], z, lat, lon)
        u1, v1 = _field(fc[win, cyc, a + 1], z, lat, lon)
    return u0 + f * (u1 - u0), v0 + f * (v1 - v0)


@njit(cache=True)
def latest_cycle(t):
    """Newest forecast run a pilot can have at hour t of the window (runs at 12, 24, ...; 5 h delay)."""
    c = int((t - 5.0) / 12.0) - 1
    return min(max(c, 0), 8)


@njit(cache=True)
def _gauss(S):
    """A standard normal draw from the balloon's own random stream (so every method meets the same air)."""
    si = np.int64(S[S_RNG])
    si = (si * 1103515245 + 12345) & 0x7FFFFFFF
    u1 = (si + 1.0) / 2147483649.0
    si = (si * 1103515245 + 12345) & 0x7FFFFFFF
    u2 = (si + 1.0) / 2147483649.0
    S[S_RNG] = si
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@njit(cache=True)
def net_lift(z, mg, mb, dT):
    ta = temp(z)
    return mg * (RATIO * (ta + dT) / ta - 1.0) - (M_FIX + mb)


@njit(cache=True)
def full_gas(z, dT):
    """Gas mass that exactly fills the envelope at height z."""
    ta = temp(z)
    return V_MAX * rho(z) * ta / (RATIO * (ta + dT))


@njit(cache=True)
def speed_for(n, z):
    s = math.sqrt(2.0 * G * abs(n) / (rho(z) * CD * AREA))
    return s if n >= 0.0 else -s


@njit(cache=True)
def lift_for(w, z):
    n = rho(z) * CD * AREA * w * w / (2.0 * G)
    return n if w >= 0.0 else -n


@njit(cache=True)
def advance(S, action, truth, fc, n_lead, zone, terrain, closed, cyc, bu, bv):
    """Fly one balloon for one decision interval. cyc < 0 flies the true wind, else forecast run cyc.
    bu, bv: a constant wind offset in m/s (used by the planner to hedge). Updates S in place."""
    if S[S_STATUS] != FLYING:
        return
    lat, lon, z, mg, mb, dT, t = S[S_LAT], S[S_LON], S[S_Z], S[S_MG], S[S_MB], S[S_DT], S[S_T]
    win = int(S[S_WIN])
    doy = S[S_DOY]
    w = S[S_W]
    status = FLYING
    # The uncertain balloon and air. A planner that imagines a flight calls this on a copy whose random
    # stream it has replaced, so it meets the same kind of air but not the air that will really come.
    noise = S[S_NOISE]
    real = noise > 0.0
    leak = LEAK * S[S_LEAKF]
    sun_x, w_x, w_air, sun_f = S[S_SUN], S[S_WLAT], S[S_WAIR], 1.0
    a_sun = math.exp(-DT / SUN_TAU)
    a_w = math.exp(-DT / WAIR_TAU)
    for _ in range(N_SUB):
        zn, ter = geo_at(zone, terrain, lat, lon)
        if zn < 0 or t >= T_END:
            status = OUT_END
            break
        if zn > 0 and closed[zn]:
            status = CLOSED_END
            break
        ta = temp(z)
        mg *= 1.0 - leak * DT / 3600.0
        # vent whatever does not fit
        mfull = full_gas(z, dT)
        if mg > mfull:
            mg = mfull
        n = net_lift(z, mg, mb, dT)
        w_now = speed_for(n, z) + w_air           # what the variometer shows, air motion included
        # ---- the pilot rule
        want = False
        n_star = 0.0
        if action == A_LAND:
            w_des = -2.5 if z - ter > 150.0 else -1.2
            if w_now > 0.7 * w_des or w_now < 1.3 * w_des:
                want = True
                n_star = lift_for(w_des - w_air, z)
        else:
            if action == A_FREE:
                floor = ter + CLEAR
                active = z < floor                      # only act to stay off the ground
                zt = floor + 100.0
            else:
                zt = max(ALT[action], ter + CLEAR)
                active = True
            if active:
                err = zt - z
                # Near the target the crew rides through rising and sinking air and only trims its own
                # lift. Far from the target (more than 300 m), or close to the ground, it also works
                # against the air motion.
                far = abs(err) > 300.0 or z - ter < 150.0
                w_ref = w_now if far else w_now - w_air
                if abs(err) <= 100.0:
                    if abs(w_ref) > 0.4:
                        want = True
                        n_star = 0.0
                else:
                    w_des = min(2.5, max(-2.5, err / 300.0))
                    same = w_ref * w_des > 0.0
                    if (not same) or abs(w_ref) < 0.6 * abs(w_des) or abs(w_ref) > 1.5 * abs(w_des):
                        want = True
                        n_star = lift_for(w_des - w_air, z) if far else lift_for(w_des, z)
        if want:
            if n_star > n:
                db = min(n_star - n, mb, DB_MAX)
                mb -= db
            elif n_star < n:
                dl = min(n - n_star, DV_MAX)
                mg -= dl / (RATIO * (ta + dT) / ta - 1.0)
            n = net_lift(z, mg, mb, dT)
        w = speed_for(n, z)
        dz = w * DT
        # at the ceiling the balloon stops where venting leaves it neutral
        if n > 0.0 and mg >= mfull * 0.9999:
            load = M_FIX + mb
            rho_eq = load / (V_MAX * (1.0 - ta / (RATIO * (ta + dT))))
            # invert the standard-atmosphere density for the neutral height
            z_eq = z
            r_here = rho(z)
            if rho_eq < r_here:
                z_eq = z + (r_here - rho_eq) / (r_here * 1.0e-4)      # density falls about 1e-4 per m
            if z + dz > z_eq:
                dz = max(0.0, z_eq - z)
        s_el = sin_sun(lat, lon, doy + t / 24.0, t % 24.0)
        if real:
            sun_x = a_sun * sun_x + math.sqrt(1.0 - a_sun * a_sun) * _gauss(S)
            w_x = a_w * w_x + math.sqrt(1.0 - a_w * a_w) * _gauss(S)
            thermal = s_el > 0.1 and zn > 0 and z - ter < 2000.0
            w_air = noise * (WAIR_DAY if thermal else WAIR_CALM) * w_x
            sun_f = min(SUN_MAX, max(SUN_MIN, 1.0 + noise * SUN_SD * sun_x))
            dz += w_air * DT
        z_new = z + dz
        u, v = wind(truth, fc, n_lead, win, cyc, t, z, lat, lon)
        u += bu
        v += bv
        lat += v * DT / (R_EARTH * 1000.0) * 180.0 / math.pi
        lon += u * DT / (R_EARTH * 1000.0 * math.cos(lat * math.pi / 180.0)) * 180.0 / math.pi
        # gas temperature: relax to the day or night value, plus adiabatic change with height
        dT_eq = DT_NIGHT + (DT_DAY * sun_f - DT_NIGHT) * min(1.0, max(0.0, s_el / 0.35))
        dT += (dT_eq - dT) * DT / TAU - LAPSE_GAP * dz
        z = z_new
        t += DT / 3600.0
        zn, ter = geo_at(zone, terrain, lat, lon)
        if zn >= 0 and z <= ter:
            z = ter
            if zn == 0:
                status = SEA_END
            elif closed[zn]:
                status = CLOSED_END
            elif w < -W_CRASH:
                status = CRASH_END
            else:
                status = LANDED
            break
    S[S_LAT], S[S_LON], S[S_Z], S[S_MG], S[S_MB], S[S_DT], S[S_T] = lat, lon, z, mg, mb, dT, t
    S[S_W] = w
    if real:
        S[S_SUN], S[S_WLAT], S[S_WAIR] = sun_x, w_x, w_air
    S[S_STATUS] = status
    S[S_DIST] = dist_km(S[S_LAT0], S[S_LON0], lat, lon)


@njit(cache=True)
def launch(S, win, doy, t0, lat, lon, zone, terrain, noise=0.0, seed=0):
    """Put a full balloon on the ground at the launch site, light enough to climb gently."""
    zn, ter = geo_at(zone, terrain, lat, lon)
    s_el = sin_sun(lat, lon, doy + t0 / 24.0, t0 % 24.0)
    dT = DT_NIGHT + (DT_DAY - DT_NIGHT) * min(1.0, max(0.0, s_el / 0.35))
    z = ter + 1.0
    mg = full_gas(z, dT)
    lift = mg * (RATIO * (temp(z) + dT) / temp(z) - 1.0)
    mb = min(BALLAST_MAX, lift - M_FIX - 3.0)
    if lift - M_FIX - mb > 3.0:                 # ballast capped: launch with less gas, still light by 3 kg
        mg = (M_FIX + mb + 3.0) / (RATIO * (temp(z) + dT) / temp(z) - 1.0)
    S[:] = 0.0
    S[S_LAT], S[S_LON], S[S_Z], S[S_MG], S[S_MB], S[S_DT], S[S_T] = lat, lon, z, mg, mb, dT, t0
    S[S_LAT0], S[S_LON0], S[S_WIN], S[S_DOY], S[S_MG0], S[S_T0], S[S_MB0] = lat, lon, win, doy, mg, t0, mb
    S[S_STATUS] = FLYING
    S[S_LEAKF] = 1.0
    if noise > 0.0:
        S[S_NOISE] = noise
        S[S_RNG] = float((seed * 2654435761 + 12345) % 2147483647)
        S[S_LEAKF] = math.exp(noise * LEAK_SD * _gauss(S))
        S[S_SUN] = _gauss(S)
        S[S_WLAT] = _gauss(S)


@njit(cache=True)
def result_km(S):
    """The race result of a finished balloon: its distance if it landed validly, else 0."""
    return S[S_DIST] if S[S_STATUS] == LANDED else 0.0


# ---------------------------------------------------------------- observations
N_RAY = 8
RAY_STEP = 25.0
RAY_N = 32
OBS_OWN = 17
OBS_DIM = OBS_OWN + 1 + 3 * N_RAY + 16 * N_ALT + 8 + 4
PROJ_STEP_H = 1.0


@njit(cache=True)
def _move(lat, lon, u, v, hours):
    lat2 = lat + v * hours * 3.6 / R_EARTH * 180.0 / math.pi
    lon2 = lon + u * hours * 3.6 / (R_EARTH * math.cos(lat * math.pi / 180.0)) * 180.0 / math.pi
    return lat2, lon2


@njit(cache=True)
def observe(S, out, truth, fc, n_lead, zone, terrain, closed, model_cyc=-1, bu=0.0, bv=0.0):
    """What the pilot knows: own state, geography around, and the latest forecast at each height."""
    lat, lon, z, t = S[S_LAT], S[S_LON], S[S_Z], S[S_T]
    win = int(S[S_WIN])
    # model_cyc >= 0: the balloon is being imagined inside forecast run model_cyc (plus a wind offset),
    # so that run is both the forecast it sees and the wind it feels.
    cyc = latest_cycle(t) if model_cyc < 0 else model_cyc
    zn, ter = geo_at(zone, terrain, lat, lon)
    ta = temp(z)
    vol = S[S_MG] * RATIO * (ta + S[S_DT]) / ta / rho(z)
    lst = (t % 24.0 + lon / 15.0) * math.pi / 12.0
    d0 = S[S_DIST]
    east = (lon - S[S_LON0]) * math.cos(lat * math.pi / 180.0) * 111.2
    north = (lat - S[S_LAT0]) * 111.2
    k = 0
    out[k] = z / 5000.0; k += 1
    out[k] = S[S_MB] / 600.0; k += 1
    out[k] = S[S_MG] / S[S_MG0]; k += 1
    out[k] = S[S_DT] / 15.0; k += 1
    out[k] = vol / V_MAX; k += 1
    out[k] = (S[S_W] + S[S_WAIR]) / 3.0; k += 1                       # what the variometer shows
    out[k] = sin_sun(lat, lon, S[S_DOY] + t / 24.0, t % 24.0); k += 1
    out[k] = math.sin(lst); k += 1
    out[k] = math.cos(lst); k += 1
    out[k] = (t - S[S_T0]) / 96.0; k += 1
    out[k] = (T_END - t) / 96.0; k += 1
    out[k] = d0 / 2000.0; k += 1
    out[k] = east / 1500.0; k += 1
    out[k] = north / 1500.0; k += 1
    out[k] = ter / 3000.0; k += 1
    out[k] = (lat - 50.0) / 20.0; k += 1
    out[k] = (lon - 10.0) / 40.0; k += 1
    out[k] = 1.0 if (zn > 0 and not closed[zn]) else 0.0; k += 1      # over land where a landing counts
    # rays: distance to the first sea cell, closed cell and open-land cell, in eight directions
    for r in range(N_RAY):
        ang = r * math.pi / 4.0
        du, dv = math.sin(ang), math.cos(ang)
        sea_d = 1.0
        closed_d = 1.0
        land_d = 1.0
        for s in range(1, RAY_N + 1):
            la, lo = _move(lat, lon, du * RAY_STEP / 3.6, dv * RAY_STEP / 3.6, float(s))
            zz, _ = geo_at(zone, terrain, la, lo)
            if zz < 0:
                break
            if zz == 0 and sea_d == 1.0:
                sea_d = (s - 1) / RAY_N
            if zz > 0 and closed[zz] and closed_d == 1.0:
                closed_d = (s - 1) / RAY_N
            if zz > 0 and not closed[zz] and land_d == 1.0:
                land_d = (s - 1) / RAY_N
            if sea_d < 1.0 and closed_d < 1.0 and land_d < 1.0:
                break
        out[k] = sea_d; k += 1
        out[k] = closed_d; k += 1
        out[k] = land_d; k += 1
    # the forecast at each target height: wind now, and where 6 h and 24 h at that height would lead
    for a in range(N_ALT):
        za = max(ALT[a], ter + CLEAR)
        u, v = wind(truth, fc, n_lead, win, cyc, t, za, lat, lon)
        out[k] = u / 20.0; k += 1
        out[k] = v / 20.0; k += 1
        la, lo, tt = lat, lon, t
        trouble = 1.0
        land_in = 1.0
        e6 = 0.0
        n6 = 0.0
        for h in range(24):
            uu, vv = wind(truth, fc, n_lead, win, cyc, tt, za, la, lo)
            la, lo = _move(la, lo, uu, vv, PROJ_STEP_H)
            tt += PROJ_STEP_H
            zz, _ = geo_at(zone, terrain, la, lo)
            if trouble == 1.0 and (zz < 0 or (zz > 0 and closed[zz])):
                trouble = h / 24.0
            if land_in == 1.0 and zz > 0 and not closed[zz]:
                land_in = h / 24.0
            if h == 5:
                e6 = (lo - lon) * math.cos(lat * math.pi / 180.0) * 111.2
                n6 = (la - lat) * 111.2
        zz, _ = geo_at(zone, terrain, la, lo)
        la24, lo24, zz24 = la, lo, zz
        # the same track carried on to 48 h and 72 h, in two-hour steps
        trouble72 = trouble * 24.0 / 72.0 if trouble < 1.0 else 1.0
        gain48 = 0.0
        land48 = 0.0
        for h in range(24):
            uu, vv = wind(truth, fc, n_lead, win, cyc, tt, za, la, lo)
            la, lo = _move(la, lo, uu, vv, 2.0)
            tt += 2.0
            zf, _ = geo_at(zone, terrain, la, lo)
            if trouble72 == 1.0 and (zf < 0 or (zf > 0 and closed[zf])):
                trouble72 = (24.0 + 2.0 * h) / 72.0
            if h == 11:
                gain48 = dist_km(S[S_LAT0], S[S_LON0], la, lo) - d0
                land48 = 1.0 if (zf > 0 and not closed[zf]) else 0.0
        zf, _ = geo_at(zone, terrain, la, lo)
        out[k] = gain48 / 1500.0; k += 1
        out[k] = land48; k += 1
        out[k] = (dist_km(S[S_LAT0], S[S_LON0], la, lo) - d0) / 2000.0; k += 1
        out[k] = 1.0 if (zf > 0 and not closed[zf]) else 0.0; k += 1
        out[k] = (lo - lon) * math.cos(lat * math.pi / 180.0) * 111.2 / 3000.0; k += 1
        out[k] = (la - lat) * 111.2 / 3000.0; k += 1
        out[k] = trouble72; k += 1
        la, lo, zz = la24, lo24, zz24
        out[k] = e6 / 500.0; k += 1
        out[k] = n6 / 500.0; k += 1
        out[k] = (lo - lon) * math.cos(lat * math.pi / 180.0) * 111.2 / 1500.0; k += 1
        out[k] = (la - lat) * 111.2 / 1500.0; k += 1
        out[k] = (dist_km(S[S_LAT0], S[S_LON0], la, lo) - d0) / 1000.0; k += 1
        out[k] = trouble if zz != 0 else min(trouble, 0.99); k += 1
        out[k] = land_in; k += 1                                      # hours until this height is over open land
    # one track that changes height: every 6 h it moves to the height whose wind carries it away fastest
    la, lo, tt = lat, lon, t
    za = z
    g24 = 0.0
    g48 = 0.0
    l24 = 0.0
    l48 = 0.0
    first = 0.0
    trb = 1.0
    for h in range(36):
        if h % 3 == 0:
            ex = (lo - S[S_LON0]) * math.cos(la * math.pi / 180.0)
            ey = la - S[S_LAT0]
            nn = math.sqrt(ex * ex + ey * ey)
            best = -1.0e9
            for a in range(N_ALT):
                zc = max(ALT[a], ter + CLEAR)
                uu, vv = wind(truth, fc, n_lead, win, cyc, tt, zc, la, lo)
                sc = (uu * ex + vv * ey) / nn if nn > 0.2 else math.sqrt(uu * uu + vv * vv)
                if sc > best:
                    best = sc
                    za = zc
                    if h == 0:
                        first = a / N_ALT
        uu, vv = wind(truth, fc, n_lead, win, cyc, tt, za, la, lo)
        la, lo = _move(la, lo, uu, vv, 2.0)
        tt += 2.0
        zf, _ = geo_at(zone, terrain, la, lo)
        if trb == 1.0 and (zf < 0 or (zf > 0 and closed[zf])):
            trb = h / 36.0
        if h == 11:
            g24 = dist_km(S[S_LAT0], S[S_LON0], la, lo) - d0
            l24 = 1.0 if (zf > 0 and not closed[zf]) else 0.0
        if h == 23:
            g48 = dist_km(S[S_LAT0], S[S_LON0], la, lo) - d0
            l48 = 1.0 if (zf > 0 and not closed[zf]) else 0.0
    zf, _ = geo_at(zone, terrain, la, lo)
    out[k] = g24 / 1000.0; k += 1
    out[k] = g48 / 1500.0; k += 1
    out[k] = (dist_km(S[S_LAT0], S[S_LON0], la, lo) - d0) / 2000.0; k += 1
    out[k] = l24; k += 1
    out[k] = l48; k += 1
    out[k] = 1.0 if (zf > 0 and not closed[zf]) else 0.0; k += 1
    out[k] = trb; k += 1
    out[k] = first; k += 1
    # the wind the balloon feels now, and how wrong the forecast is here
    ut, vt = wind(truth, fc, n_lead, win, model_cyc, t, z, lat, lon)
    ut += bu
    vt += bv
    uf, vf = wind(truth, fc, n_lead, win, cyc, t, z, lat, lon)
    out[k] = ut / 20.0; k += 1
    out[k] = vt / 20.0; k += 1
    out[k] = (ut - uf) / 5.0; k += 1
    out[k] = (vt - vf) / 5.0; k += 1


# ---------------------------------------------------------------- batches
@njit(parallel=True, cache=True)
def step_batch(S, actions, truth, fc, n_lead, zone, terrain, closed, obs, reward, done):
    """Step every balloon one decision on the true wind. Reward is the change in the race result."""
    n = S.shape[0]
    for i in prange(n):
        before = S[i, S_DIST]
        advance(S[i], actions[i], truth, fc, n_lead, zone, terrain, closed, -1, 0.0, 0.0)
        st = S[i, S_STATUS]
        if st == FLYING:
            reward[i] = (S[i, S_DIST] - before) / 1000.0
            done[i] = False
        elif st == LANDED:
            reward[i] = (S[i, S_DIST] - before) / 1000.0
            done[i] = True
        else:
            reward[i] = -before / 1000.0
            done[i] = True
        observe(S[i], obs[i], truth, fc, n_lead, zone, terrain, closed)


@njit(parallel=True, cache=True)
def observe_batch(S, truth, fc, n_lead, zone, terrain, closed, obs):
    for i in prange(S.shape[0]):
        observe(S[i], obs[i], truth, fc, n_lead, zone, terrain, closed)


@njit(parallel=True, cache=True)
def imagine_batch(S, actions, truth, fc, n_lead, zone, terrain, closed, cyc, bu, bv, obs):
    """Step imagined balloons one decision inside forecast run cyc[i] with wind offset (bu[i], bv[i])."""
    for i in prange(S.shape[0]):
        if S[i, S_STATUS] != FLYING:
            continue
        advance(S[i], actions[i], truth, fc, n_lead, zone, terrain, closed, cyc[i], bu[i], bv[i])
        observe(S[i], obs[i], truth, fc, n_lead, zone, terrain, closed, cyc[i], bu[i], bv[i])


@njit(cache=True)
def fly_plan(S0, plan, block, truth, fc, n_lead, zone, terrain, closed, cyc, bu, bv):
    """Fly a copy of S0 through a plan (one action per block of decisions); land when the plan ends."""
    S = S0.copy()
    for b in range(plan.size):
        a = plan[b]
        for _ in range(block):
            advance(S, a, truth, fc, n_lead, zone, terrain, closed, cyc, bu, bv)
            if S[S_STATUS] != FLYING:
                return S
        if a == A_LAND:
            break
    for _ in range(40):
        advance(S, A_LAND, truth, fc, n_lead, zone, terrain, closed, cyc, bu, bv)
        if S[S_STATUS] != FLYING:
            break
    return S


@njit(cache=True)
def best_landing_block(S0, plan, block, truth, fc, n_lead, zone, terrain, closed, cyc, bu, bv):
    """Fly the plan without landing and return the block at whose start the balloon was furthest from
    launch while over open land with sand left. -1 if there was none."""
    S = S0.copy()
    best = -1
    best_d = -1.0
    a = 0
    for b in range(plan.size):
        zn, ter = geo_at(zone, terrain, S[S_LAT], S[S_LON])
        if b > 0 and zn > 0 and not closed[zn] and S[S_MB] > 25.0 and S[S_DIST] > best_d:
            best_d = S[S_DIST]
            best = b
        if plan[b] != A_LAND:
            a = plan[b]
        for _ in range(block):
            advance(S, a, truth, fc, n_lead, zone, terrain, closed, cyc, bu, bv)
            if S[S_STATUS] != FLYING:
                return best
    return best
