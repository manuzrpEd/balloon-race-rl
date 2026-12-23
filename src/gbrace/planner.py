"""The route optimiser: search over altitude plans, flown through the full physics on a forecast.

A plan is one action per three-hour block; the block holding A_LAND is where the balloon comes down.
The search is random plans plus the previous plan, then rounds of mutation of the best ones.
Run on the latest forecast it is the re-planning optimiser (the baseline RL must beat).
Run on the true wind it is the hindsight bound (what a pilot with a perfect forecast could do).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from . import sim

BLOCK = 6                      # decisions per plan block (3 hours)
N_BLOCK = 33                   # blocks in a plan (99 hours)


@njit(cache=True)
def _random_plan(plan):
    n = plan.size
    a = np.random.randint(0, sim.N_ALT + 1)
    for b in range(n):
        if np.random.random() < 0.3:
            a = np.random.randint(0, sim.N_ALT + 1)
        plan[b] = a
    plan[np.random.randint(1, n)] = sim.A_LAND


@njit(cache=True)
def _mutate(plan):
    n = plan.size
    land = n - 1
    for b in range(n):
        if plan[b] == sim.A_LAND:
            land = b
            break
    r = np.random.random()
    if r < 0.45:                                    # change a run of blocks
        i = np.random.randint(0, max(1, land))
        j = min(land, i + np.random.randint(1, 6))
        a = np.random.randint(0, sim.N_ALT + 1)
        for b in range(i, j):
            plan[b] = a
    elif r < 0.9:                                   # move the landing
        new = min(n - 1, max(1, land + np.random.randint(-3, 4)))
        fill = plan[max(0, land - 1)]
        for b in range(land, new):
            plan[b] = fill
        plan[new] = sim.A_LAND
    else:                                           # one block
        plan[np.random.randint(0, max(1, land))] = np.random.randint(0, sim.N_ALT + 1)


@njit(cache=True)
def _repair(S0, plan, truth, fc, n_lead, zone, terrain, closed, cyc):
    """Move the landing to the best open-land point along the plan's own track."""
    n = plan.size
    b = sim.best_landing_block(S0, plan, BLOCK, truth, fc, n_lead, zone, terrain, closed, cyc, 0.0, 0.0)
    if b < 1:
        return
    fill = 0
    for i in range(n):
        if plan[i] != sim.A_LAND:
            fill = plan[i]
        else:
            plan[i] = fill
    plan[b] = sim.A_LAND


@njit(cache=True)
def _score(S0, plan, truth, fc, n_lead, zone, terrain, closed, cyc, biases):
    tot = 0.0
    for k in range(biases.shape[0]):
        S = sim.fly_plan(S0, plan, BLOCK, truth, fc, n_lead, zone, terrain, closed, cyc,
                         biases[k, 0], biases[k, 1])
        tot += sim.result_km(S)
    return tot / biases.shape[0]


@njit(parallel=True, cache=True)
def search(S0, warm, n_pop, n_gen, n_elite, truth, fc, n_lead, zone, terrain, closed, cyc, biases, seed):
    """Best plan found from state S0. warm: a plan to include (or empty)."""
    plans = np.zeros((n_pop, N_BLOCK), np.int64)
    scores = np.zeros(n_pop)
    for i in prange(n_pop):
        np.random.seed(seed * 7919 + i)
        if i == 0 and warm.size == N_BLOCK:
            plans[i] = warm
        else:
            _random_plan(plans[i])
            _repair(S0, plans[i], truth, fc, n_lead, zone, terrain, closed, cyc)
        scores[i] = _score(S0, plans[i], truth, fc, n_lead, zone, terrain, closed, cyc, biases)
    for g in range(n_gen):
        order = np.argsort(-scores)
        elite = plans[order[:n_elite]].copy()
        escore = scores[order[:n_elite]].copy()
        for i in prange(n_pop):
            np.random.seed(seed * 7919 + (g + 1) * 100003 + i)
            if i < n_elite:
                plans[i] = elite[i]
                scores[i] = escore[i]
            else:
                plans[i] = elite[np.random.randint(0, n_elite)]
                _mutate(plans[i])
                if np.random.random() < 0.3:
                    _mutate(plans[i])
                if np.random.random() < 0.5:
                    _repair(S0, plans[i], truth, fc, n_lead, zone, terrain, closed, cyc)
                scores[i] = _score(S0, plans[i], truth, fc, n_lead, zone, terrain, closed, cyc, biases)
    best = np.argmax(scores)
    return plans[best].copy(), scores[best]


def bias_set(spread: float) -> np.ndarray:
    """Wind offsets the optimiser averages over. spread 0: trust the forecast as it is."""
    if spread <= 0.0:
        return np.zeros((1, 2))
    s = spread
    return np.array([[0.0, 0.0], [s, 0.0], [-s, 0.0], [0.0, s], [0.0, -s]])


def fly_mpc(world, closed, launch_spec, spread=0.0, hindsight=False, n_pop=384, n_gen=3, replan_blocks=1,
            seed=0, trace=None, noise=0.0):
    """Fly one launch with the re-planning optimiser. Returns the final state."""
    args = world.args(closed)
    win, t0, lat, lon = launch_spec
    S = np.zeros(sim.N_S)
    from .launches import spec_seed
    sim.launch(S, win, world.doy[win], t0, lat, lon, world.zone, world.terrain, noise, spec_seed(launch_spec))
    biases = bias_set(0.0 if hindsight else spread)
    plan = np.zeros(0, np.int64)
    k = 0
    while S[sim.S_STATUS] == sim.FLYING and k < 60:
        cyc = -1 if hindsight else sim.latest_cycle(S[sim.S_T])
        Sp = S
        if noise > 0.0 and not hindsight:
            # the planner knows what kind of air and balloon to expect, not the ones this flight will get
            Sp = S.copy()
            Sp[sim.S_RNG] = float((seed * 7919 + k * 104729 + 13) % 2147483647)
            Sp[sim.S_LEAKF] = 1.0
        plan, _ = search(Sp, plan, n_pop, n_gen, 24, *args, cyc, biases, seed * 1000 + k)
        for b in range(replan_blocks):
            a = plan[b]
            for _ in range(BLOCK):
                sim.advance(S, a, *args, -1, 0.0, 0.0)
                if trace is not None:
                    trace.append((S[sim.S_T], S[sim.S_LAT], S[sim.S_LON], S[sim.S_Z], S[sim.S_MB], a))
                if S[sim.S_STATUS] != sim.FLYING:
                    return S
        # drop the blocks flown; keep landing where it was
        plan = np.concatenate([plan[replan_blocks:], np.full(replan_blocks, sim.A_LAND, np.int64)])
        k += 1
    return S
