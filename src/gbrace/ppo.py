"""PPO for the balloon race (CPU). One shared network with a policy head and a value head.

    python -m gbrace.ppo --name run1 --steps 30e6
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import data, env as E, geo, launches, sim

RUNS = Path(__file__).resolve().parents[2] / "runs"


class Net(nn.Module):
    def __init__(self, obs_dim=E.OBS_DIM, n_act=sim.N_ACT, hidden=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_act)
        self.v = nn.Linear(hidden, 1)
        for m in self.body:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.orthogonal_(self.v.weight, 1.0)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def load(path):
    """Load a solo pilot; the network width is read from the file."""
    sd = torch.load(path)
    net = Net(obs_dim=sd["body.0.weight"].shape[1], hidden=sd["body.0.weight"].shape[0])
    net.load_state_dict(sd)
    return net


def greedy(net):
    def act(obs):
        with torch.no_grad():
            logits, _ = net(torch.from_numpy(obs))
        return logits.argmax(-1).numpy()
    return act


def summarise(final):
    res = np.where(final[:, sim.S_STATUS] == sim.LANDED, final[:, sim.S_DIST], 0.0)
    st = final[:, sim.S_STATUS]
    return dict(mean_km=float(res.mean()), landed=float((st == sim.LANDED).mean()), sea=float((st == sim.SEA_END).mean()),
                closed=float((st == sim.CLOSED_END).mean()), crash=float((st == sim.CRASH_END).mean()),
                out=float((st == sim.OUT_END).mean()), hours=float((final[:, sim.S_T] - final[:, sim.S_T0]).mean()))


def train(name, steps, n_env=1024, horizon=128, lr=3e-4, gamma=0.999, lam=0.95, clip=0.2, epochs=4,
          batch=8192, ent0=0.01, ent1=0.002, seed=0, rules=geo.RULES_2021, init=None, hidden=256, noise=0.0):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    world = data.load_world(splits=("train", "valid"))
    envs = E.VecRace(world, "train", n_env, rules, seed, noise)
    valid = launches.launch_set(world, "valid", 12, seed=123)
    net = Net(hidden=hidden)
    if init:
        net.load_state_dict(torch.load(init))
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    obs = envs.reset().copy()
    n_upd = int(steps // (n_env * horizon))
    B_obs = np.zeros((horizon, n_env, E.OBS_DIM), np.float32)
    B_act = np.zeros((horizon, n_env), np.int64)
    B_logp = np.zeros((horizon, n_env), np.float32)
    B_val = np.zeros((horizon + 1, n_env), np.float32)
    B_rew = np.zeros((horizon, n_env), np.float32)
    B_done = np.zeros((horizon, n_env), np.float32)
    best = -1.0
    t_start = time.time()
    log = open(out / "log.jsonl", "a")
    for u in range(n_upd):
        frac = u / max(1, n_upd - 1)
        for g in opt.param_groups:
            g["lr"] = lr * (1.0 - 0.9 * frac)
        ent = ent0 + (ent1 - ent0) * frac
        envs.finished.clear()
        for t in range(horizon):
            with torch.no_grad():
                logits, v = net(torch.from_numpy(obs))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                B_logp[t] = dist.log_prob(a).numpy()
            B_obs[t] = obs
            B_act[t] = a.numpy()
            B_val[t] = v.numpy()
            o, r, d = envs.step(B_act[t])
            obs = o.copy()
            B_rew[t] = r
            B_done[t] = d
        with torch.no_grad():
            B_val[horizon] = net(torch.from_numpy(obs))[1].numpy()
        adv = np.zeros((horizon, n_env), np.float32)
        last = np.zeros(n_env, np.float32)
        for t in range(horizon - 1, -1, -1):
            nd = 1.0 - B_done[t]
            delta = B_rew[t] + gamma * B_val[t + 1] * nd - B_val[t]
            last = delta + gamma * lam * nd * last
            adv[t] = last
        ret = adv + B_val[:horizon]
        f_obs = torch.from_numpy(B_obs.reshape(-1, E.OBS_DIM))
        f_act = torch.from_numpy(B_act.reshape(-1))
        f_logp = torch.from_numpy(B_logp.reshape(-1))
        f_adv = torch.from_numpy(adv.reshape(-1))
        f_ret = torch.from_numpy(ret.reshape(-1))
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        n = f_obs.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                logits, v = net(f_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(f_act[idx]) - f_logp[idx])
                pg = -torch.min(ratio * f_adv[idx], torch.clamp(ratio, 1 - clip, 1 + clip) * f_adv[idx]).mean()
                vl = 0.5 * (v - f_ret[idx]).pow(2).mean()
                loss = pg + 0.5 * vl - ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        fin = np.array(envs.finished) if envs.finished else np.zeros((1, 3))
        row = dict(update=u, steps=(u + 1) * n_env * horizon, minutes=round((time.time() - t_start) / 60, 1),
                   train_km=float(fin[:, 0].mean()), train_landed=float((fin[:, 1] == sim.LANDED).mean()),
                   train_hours=float(fin[:, 2].mean()), episodes=int(len(fin)))
        if u % 5 == 4 or u == n_upd - 1:
            s = summarise(E.fly_policy(world, rules, valid, greedy(net), noise))
            row.update({"valid_" + k: v for k, v in s.items()})
            torch.save(net.state_dict(), out / "last.pt")
            if s["mean_km"] > best:
                best = s["mean_km"]
                torch.save(net.state_dict(), out / "best.pt")
        log.write(json.dumps(row) + "\n")
        log.flush()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.0, help="1 = uncertain balloon and air")
    args = ap.parse_args()
    train(args.name, args.steps, seed=args.seed, init=args.init, hidden=args.hidden, noise=args.noise)
