"""A batch of balloons for learning: launches, stepping on the true wind, automatic relaunch."""
from __future__ import annotations

import numpy as np

from . import launches, sim

OBS_DIM = sim.OBS_DIM + sim.N_ACT          # the simulator's observation plus the previous action


class VecRace:
    def __init__(self, world, split, n, closed, seed=0):
        self.world = world
        self.wins = world.index(split)
        self.n = n
        self.args = world.args(closed)
        self.rng = np.random.default_rng(seed)
        self.S = np.zeros((n, sim.N_S))
        self.obs = np.zeros((n, OBS_DIM), np.float32)
        self._core = np.zeros((n, sim.OBS_DIM), np.float64)
        self.reward = np.zeros(n)
        self.done = np.zeros(n, np.bool_)
        self.finished = []                  # (result km, status, hours) of episodes that ended

    def _launch(self, i, spec=None):
        if spec is None:
            wi = int(self.rng.choice(self.wins))
            lat, lon = launches.random_site(self.world, self.rng)
            spec = (wi, float(self.rng.uniform(*launches.T0_RANGE)), lat, lon)
        wi, t0, lat, lon = spec
        sim.launch(self.S[i], wi, self.world.doy[wi], t0, lat, lon, self.world.zone, self.world.terrain)

    def reset(self, specs=None):
        for i in range(self.n):
            self._launch(i, None if specs is None else specs[i])
        sim.observe_batch(self.S, *self.args, self._core)
        self.obs[:] = 0.0
        self.obs[:, :sim.OBS_DIM] = self._core
        return self.obs

    def step(self, actions, relaunch=True):
        actions = np.ascontiguousarray(actions, dtype=np.int64)
        sim.step_batch(self.S, actions, *self.args, self._core, self.reward, self.done)
        self.obs[:, :sim.OBS_DIM] = self._core
        self.obs[:, sim.OBS_DIM:] = 0.0
        self.obs[np.arange(self.n), sim.OBS_DIM + actions] = 1.0
        idx = np.nonzero(self.done)[0]
        for i in idx:
            S = self.S[i]
            self.finished.append((sim.result_km(S), S[sim.S_STATUS], S[sim.S_T] - S[sim.S_T0]))
            if relaunch:
                self._launch(i)
        if relaunch and idx.size:
            tmp = np.zeros((idx.size, sim.OBS_DIM))
            Ssub = np.ascontiguousarray(self.S[idx])
            sim.observe_batch(Ssub, *self.args, tmp)
            self.obs[idx] = 0.0
            self.obs[idx, :sim.OBS_DIM] = tmp
        return self.obs, self.reward, self.done


def fly_policy(world, closed, specs, act_fn):
    """Fly fixed launches with a policy (obs batch -> actions). Returns final states, one row per launch."""
    env = VecRace(world, "train", len(specs), closed)
    obs = env.reset(specs)
    final = np.zeros((len(specs), sim.N_S))
    alive = np.ones(len(specs), np.bool_)
    for _ in range(260):
        a = act_fn(obs)
        a = np.where(alive, a, sim.A_LAND)
        S_before = env.S.copy()
        obs, _, done = env.step(a, relaunch=False)
        newly = alive & (env.S[:, sim.S_STATUS] != sim.FLYING)
        final[newly] = env.S[newly]
        alive &= ~newly
        if not alive.any():
            break
    final[alive] = env.S[alive]
    return final
