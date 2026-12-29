"""A batch of balloons for learning: launches, stepping on the true wind, automatic relaunch."""
from __future__ import annotations

import os

import numpy as np

from . import launches, sim

# GBRACE_VIEW=short hides the longer forecast view from the solo pilot (the 48 h and 72 h tracks at each
# height and the height-changing track), leaving the inputs of the earlier 148-input pilots. Exploration
# switch: it lets us measure what the longer view is worth without changing the network size.
_B = sim.OBS_OWN + 1 + 3 * sim.N_RAY
_DROP = np.array([_B + 16 * a + j for a in range(sim.N_ALT) for j in range(2, 9)]
                 + list(range(_B + 16 * sim.N_ALT, _B + 16 * sim.N_ALT + 8)), np.int64)
SHORT_VIEW = os.environ.get("GBRACE_VIEW", "") == "short"
# GBRACE_NOISE sets the uncertain balloon and air in races with rivals (0 = balloon known exactly).
GROUP_NOISE = float(os.environ.get("GBRACE_NOISE", "0"))

OBS_DIM = sim.OBS_DIM + sim.N_ACT          # the simulator's observation plus the previous action


class VecRace:
    def __init__(self, world, split, n, closed, seed=0, noise=0.0):
        self.world = world
        self.noise = noise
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
            seed = int(self.rng.integers(1, 2 ** 30))
        else:
            seed = launches.spec_seed(spec)
        wi, t0, lat, lon = spec
        sim.launch(self.S[i], wi, self.world.doy[wi], t0, lat, lon, self.world.zone, self.world.terrain,
                   self.noise, seed)

    def reset(self, specs=None):
        for i in range(self.n):
            self._launch(i, None if specs is None else specs[i])
        sim.observe_batch(self.S, *self.args, self._core)
        self.obs[:] = 0.0
        self.obs[:, :sim.OBS_DIM] = self._core
        if SHORT_VIEW:
            self.obs[:, _DROP] = 0.0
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
        if SHORT_VIEW:
            self.obs[:, _DROP] = 0.0
        return self.obs, self.reward, self.done


def fly_policy(world, closed, specs, act_fn, noise=0.0):
    """Fly fixed launches with a policy (obs batch -> actions). Returns final states, one row per launch."""
    env = VecRace(world, "train", len(specs), closed, noise=noise)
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


# ---------------------------------------------------------------- races with rivals
N_RIVAL = 10                               # extra inputs that describe the other balloons in the race
GROUP_OBS_DIM = OBS_DIM + N_RIVAL
# GBRACE_BLIND=1 hides the rivals from every pilot in the race (the rival inputs stay zero).
BLIND = os.environ.get("GBRACE_BLIND", "") == "1"
STAGGER_H = 5.0 / 60.0                     # balloons leave the field one after another, this far apart


def _best_other(x):
    """For each balloon, the largest value among the others in its group, and whose it is. x is (G, N)."""
    order = np.argsort(-x, axis=1, kind="stable")
    first, second = order[:, :1], order[:, 1:2]
    me = np.arange(x.shape[1])[None, :]
    who = np.where(me == first, second, first)
    return np.take_along_axis(x, who, axis=1), who


class VecGroups:
    """Races of `size` balloons from one field in one weather window, flown side by side.

    A balloon that has finished waits until its whole race is over; then every seat is relaunched.
    reward: "dist" pays each balloon its own race result, as in the solo environment;
            "win" pays 1 to the single best valid landing of the race and 0 to everyone else;
            "rank" pays the share of rivals beaten.
    """

    def __init__(self, world, split, n_group, size, closed, reward="dist", seed=0):
        self.world, self.size, self.n_group, self.mode = world, size, n_group, reward
        self.n = n_group * size
        self.wins = world.index(split)
        self.args = world.args(closed)
        self.rng = np.random.default_rng(seed)
        self.S = np.zeros((self.n, sim.N_S))
        self.obs = np.zeros((self.n, GROUP_OBS_DIM), np.float32)
        self._core = np.zeros((self.n, sim.OBS_DIM), np.float64)
        self._r = np.zeros(self.n)
        self._d = np.zeros(self.n, np.bool_)
        self.reward = np.zeros(self.n, np.float32)
        self.done = np.zeros(self.n, np.bool_)
        self.active = np.ones(self.n, np.bool_)     # flying at the start of the last step
        self.finished = []                          # per ended race: (results, statuses, hours), each (size,)
        self.shift = None                           # (n,) km added to the rivals' distances as each balloon sees them

    def _launch(self, g, spec=None):
        if spec is None:
            wi = int(self.rng.choice(self.wins))
            lat, lon = launches.random_site(self.world, self.rng)
            spec = (wi, float(self.rng.uniform(*launches.T0_RANGE)), lat, lon)
            seed0 = int(self.rng.integers(1 << 30))
        else:
            seed0 = launches.spec_seed(spec)         # every balloon of a fixed race meets fixed draws
        wi, t0, lat, lon = spec
        for j in range(self.size):
            sim.launch(self.S[g * self.size + j], wi, self.world.doy[wi], t0 + j * STAGGER_H, lat, lon,
                       self.world.zone, self.world.terrain, GROUP_NOISE, seed0 + 7919 * (j + 1))

    def _rivals(self, rows=None):
        """Fill the rival inputs for every balloon (or for the given groups)."""
        N = self.size
        S = self.S.reshape(self.n_group, N, sim.N_S)
        gi = np.arange(self.n_group) if rows is None else rows
        S = S[gi]
        st, dist = S[:, :, sim.S_STATUS], S[:, :, sim.S_DIST]
        lat, lon = S[:, :, sim.S_LAT], S[:, :, sim.S_LON]
        flying, landed = st == sim.FLYING, st == sim.LANDED
        void = ~flying & ~landed
        banked = np.where(landed, dist, 0.0)
        aloft = np.where(flying, dist, 0.0)
        standing = banked + aloft
        best, who = _best_other(standing)
        f = np.zeros((len(gi), N, N_RIVAL), np.float32)
        f[:, :, 0] = ~flying
        f[:, :, 1] = banked / 2000.0
        f[:, :, 2] = _best_other(banked)[0] / 2000.0
        f[:, :, 3] = _best_other(aloft)[0] / 2000.0
        f[:, :, 4] = (standing - best) / 1000.0
        f[:, :, 5] = (flying.sum(1, keepdims=True) - flying) / (N - 1)
        f[:, :, 6] = (void.sum(1, keepdims=True) - void) / (N - 1)
        f[:, :, 7] = ((standing[:, None, :] > standing[:, :, None]).sum(2)) / (N - 1)
        if self.shift is not None:
            # A test input: each balloon sees its rivals' distances moved by its own shift (km). Rivals that
            # ended void stay at zero. Only the inputs that describe the rivals' distances change.
            sh = self.shift.reshape(self.n_group, N)[gi][:, :, None]
            other = ~np.eye(N, dtype=np.bool_)[None, :, :]
            b_o = np.where(landed[:, None, :] & other, np.maximum(banked[:, None, :] + sh, 0.0), 0.0)
            a_o = np.where(flying[:, None, :] & other, np.maximum(aloft[:, None, :] + sh, 0.0), 0.0)
            s_o = b_o + a_o
            best, who = s_o.max(2), s_o.argmax(2)
            f[:, :, 2] = b_o.max(2) / 2000.0
            f[:, :, 3] = a_o.max(2) / 2000.0
            f[:, :, 4] = (standing - best) / 1000.0
            f[:, :, 7] = (s_o > standing[:, :, None]).sum(2) / (N - 1)
        lead_lat = np.take_along_axis(lat, who, axis=1)
        lead_lon = np.take_along_axis(lon, who, axis=1)
        f[:, :, 8] = (lead_lon - lon) * np.cos(np.radians(lat)) * 111.2 / 1500.0
        f[:, :, 9] = (lead_lat - lat) * 111.2 / 1500.0
        view = self.obs.reshape(self.n_group, N, GROUP_OBS_DIM)
        view[gi, :, OBS_DIM:] = f

    def reset(self, specs=None):
        for g in range(self.n_group):
            self._launch(g, None if specs is None else specs[g])
        sim.observe_batch(self.S, *self.args, self._core)
        self.obs[:] = 0.0
        self.obs[:, :sim.OBS_DIM] = self._core
        self._rivals()
        if SHORT_VIEW:
            self.obs[:, _DROP] = 0.0
        if BLIND:
            self.obs[:, OBS_DIM:] = 0.0
        return self.obs

    def step(self, actions, relaunch=True):
        N = self.size
        actions = np.ascontiguousarray(actions, dtype=np.int64)
        self.active[:] = self.S[:, sim.S_STATUS] == sim.FLYING
        sim.step_batch(self.S, actions, *self.args, self._core, self._r, self._d)
        self.obs[:, :sim.OBS_DIM] = self._core
        self.obs[:, sim.OBS_DIM:OBS_DIM] = 0.0
        self.obs[np.arange(self.n), sim.OBS_DIM + actions] = 1.0
        self.reward[:] = np.where(self.active, self._r, 0.0) if self.mode == "dist" else 0.0
        st = self.S[:, sim.S_STATUS].reshape(self.n_group, N)
        over = np.nonzero(~(st == sim.FLYING).any(1))[0]
        self.done[:] = False
        for g in over:
            sl = slice(g * N, (g + 1) * N)
            S = self.S[sl]
            res = np.where(S[:, sim.S_STATUS] == sim.LANDED, S[:, sim.S_DIST], 0.0)
            self.finished.append((res.copy(), S[:, sim.S_STATUS].copy(), S[:, sim.S_T] - S[:, sim.S_T0]))
            if self.mode == "win" and res.max() > 0.0:
                self.reward[g * N + int(res.argmax())] = 1.0
            elif self.mode == "rank":
                self.reward[sl] = (res[:, None] > res[None, :]).sum(1) / (N - 1)
            self.done[sl] = True
            if relaunch:
                self._launch(g)
        self._rivals()
        if relaunch and over.size:
            idx = (over[:, None] * N + np.arange(N)[None, :]).ravel()
            tmp = np.zeros((idx.size, sim.OBS_DIM))
            sim.observe_batch(np.ascontiguousarray(self.S[idx]), *self.args, tmp)
            self.obs[idx, :OBS_DIM] = 0.0
            self.obs[idx, :sim.OBS_DIM] = tmp
            self._rivals(over)
        if SHORT_VIEW:
            self.obs[:, _DROP] = 0.0
        if BLIND:
            self.obs[:, OBS_DIM:] = 0.0
        return self.obs, self.reward, self.done


def fly_groups(world, closed, specs, act_fns, size, seed=0, shift=None, trace=None):
    """Fly one race of `size` balloons per launch. act_fns: one policy per seat type; seat j of race g is
    flown by policy (j + g) % len(act_fns), so every policy sits in every launch slot equally often.
    Returns final states (races, size, N_S) and the policy number of each seat (races, size).
    shift: (races, size) km added to the rivals' distances as each balloon sees them (a test input).
    trace: a list that receives a copy of every balloon's state after each decision."""
    G = len(specs)
    env = VecGroups(world, "train", G, size, closed, "dist", seed)
    if shift is not None:
        env.shift = np.ascontiguousarray(shift, dtype=np.float64).ravel()
    obs = env.reset(specs)
    if trace is not None:
        trace.append(env.S.reshape(G, size, sim.N_S).copy())
    who = (np.arange(size)[None, :] + np.arange(G)[:, None]) % len(act_fns)
    flat = who.ravel()
    for _ in range(270):
        a = np.full(env.n, sim.A_LAND, np.int64)
        for k, fn in enumerate(act_fns):
            m = flat == k
            a[m] = fn(obs[m])
        obs, _, _ = env.step(a, relaunch=False)
        if trace is not None:
            trace.append(env.S.reshape(G, size, sim.N_S).copy())
        if not (env.S[:, sim.S_STATUS] == sim.FLYING).any():
            break
    return env.S.reshape(G, size, sim.N_S).copy(), who


# ---------------------------------------------------------------- a learned pilot that looks ahead
def fly_lookahead(world, closed, specs, net, spread=2.0, max_steps=200, progress=None, noise=0.0):
    """Fly fixed launches with a learned pilot that tries every action in imagination before choosing.

    At each decision, for every action and every wind offset, an imagined copy of the balloon takes that
    action and then follows the learned pilot to the end of the flight inside the latest forecast.
    The action with the best average imagined result is flown for real. spread: wind offsets in m/s.
    """
    import torch
    from . import planner
    n, A = len(specs), sim.N_ACT
    bias = planner.bias_set(spread)
    B = len(bias)
    args = world.args(closed)
    real = VecRace(world, "train", n, closed, noise=noise)
    real.reset(specs)
    final = np.zeros((n, sim.N_S))
    alive = np.ones(n, np.bool_)

    def greedy(o):
        with torch.no_grad():
            return net(torch.from_numpy(o))[0].argmax(-1).numpy()

    for step in range(270):
        idx = np.nonzero(alive)[0]
        if idx.size == 0:
            break
        m = idx.size * A * B
        S = np.repeat(real.S[idx], A * B, axis=0)
        if real.noise > 0.0:                      # imagined flights meet different air than the real one
            S[:, sim.S_RNG] = (np.arange(m) * 7919 + step * 104729 + 13) % 2147483647
            S[:, sim.S_LEAKF] = 1.0
        first = np.tile(np.repeat(np.arange(A), B), idx.size).astype(np.int64)
        bu = np.tile(bias[:, 0], idx.size * A)
        bv = np.tile(bias[:, 1], idx.size * A)
        cyc = np.repeat(np.array([sim.latest_cycle(t) for t in real.S[idx, sim.S_T]], np.int64), A * B)
        core = np.zeros((m, sim.OBS_DIM))
        obs = np.zeros((m, OBS_DIM), np.float32)
        act = first.copy()
        for _ in range(max_steps):
            fly = S[:, sim.S_STATUS] == sim.FLYING
            if not fly.any():
                break
            sim.imagine_batch(S, act, *args, cyc, bu, bv, core)
            obs[:, :sim.OBS_DIM] = core
            obs[:, sim.OBS_DIM:] = 0.0
            obs[np.arange(m), sim.OBS_DIM + act] = 1.0
            act = greedy(obs).astype(np.int64)
        res = np.where(S[:, sim.S_STATUS] == sim.LANDED, S[:, sim.S_DIST], 0.0)
        score = res.reshape(idx.size, A, B).mean(2)
        choice = np.full(n, sim.A_LAND, np.int64)
        choice[idx] = score.argmax(1)
        real.step(choice, relaunch=False)
        newly = alive & (real.S[:, sim.S_STATUS] != sim.FLYING)
        final[newly] = real.S[newly]
        alive &= ~newly
        if progress:
            progress(step, int(alive.sum()))
    final[alive] = real.S[alive]
    return final
