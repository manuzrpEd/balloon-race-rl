"""Learning with rivals: races of several balloons, paid by distance, by winning, or by rank.

    python -m gbrace.rivals --name win1 --reward win --init runs/run1/best.pt --steps 30e6

The network starts from a solo pilot (its extra rival inputs start at zero weight), so the three reward
schemes are compared from the same starting point and with the same amount of training.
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
from .ppo import Net, RUNS

SIZE = 8


def load_net(path):
    """Load a pilot. A solo pilot is widened with zero weights on the rival inputs."""
    sd = torch.load(path)
    net = Net(obs_dim=E.GROUP_OBS_DIM, hidden=sd["body.0.weight"].shape[0])
    w = sd["body.0.weight"]
    if w.shape[1] == E.OBS_DIM:
        wide = torch.zeros(w.shape[0], E.GROUP_OBS_DIM)
        wide[:, :E.OBS_DIM] = w
        sd = dict(sd)
        sd["body.0.weight"] = wide
    net.load_state_dict(sd)
    return net


def sampler(net, seed=0):
    """A policy that draws its action from the network's probabilities (a race is a game, so pilots mix)."""
    gen = torch.Generator().manual_seed(seed)

    def act(obs):
        with torch.no_grad():
            logits, _ = net(torch.from_numpy(np.ascontiguousarray(obs)))
        return torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1).numpy()
    return act


def race_stats(final, who, k=0):
    """Summary for the seats flown by policy k in mixed races."""
    st, dist = final[:, :, sim.S_STATUS], final[:, :, sim.S_DIST]
    res = np.where(st == sim.LANDED, dist, 0.0)
    mine = who == k
    win_seat = res.argmax(1)
    has_winner = res.max(1) > 0
    won = (who[np.arange(len(res)), win_seat] == k) & has_winner
    hours = final[:, :, sim.S_T] - final[:, :, sim.S_T0]
    return dict(win_rate=float(won.mean()), fair_share=float(mine.mean()),
                mean_km=float(res[mine].mean()), sd_km=float(res[mine].std()),
                void=float((res[mine] == 0).mean()), sea=float((st[mine] == sim.SEA_END).mean()),
                closed=float((st[mine] == sim.CLOSED_END).mean()), hours=float(hours[mine].mean()),
                p90_km=float(np.quantile(res[mine], 0.9)))


def train(name, steps, reward, init, n_group=128, horizon=128, lr=1e-4, gamma=0.999, lam=0.95, clip=0.2,
          epochs=4, batch=8192, ent=0.003, warm=3, seed=0, rules=geo.RULES_2021, field=None, learners=SIZE):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    world = data.load_world(splits=("train", "valid"))
    envs = E.VecGroups(world, "train", n_group, SIZE, rules, reward, seed)
    valid = launches.launch_set(world, "valid", 6, seed=123)
    net = load_net(init)
    base = load_net(init)
    # With a field: only `learners` seats of each race are flown by the pilot being trained. The other
    # seats are flown by fixed pilots, taken in turn from the field list. Seats rotate from race to race.
    field_nets = [load_net(p) for p in (field or [])]
    seat = (np.arange(SIZE)[None, :] - np.arange(n_group)[:, None]) % SIZE
    learner = (seat < learners).ravel() if field_nets else np.ones(n_group * SIZE, np.bool_)
    field_of = ((seat - learners) % max(1, len(field_nets))).ravel()
    field_acts = [sampler(f, 50 + i) for i, f in enumerate(field_nets)]
    if reward != "dist":                       # the old value head predicted kilometres; start it afresh
        nn.init.zeros_(net.v.weight)
        nn.init.zeros_(net.v.bias)
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    n_env = envs.n
    D = E.GROUP_OBS_DIM
    obs = envs.reset().copy()
    n_upd = int(steps // (n_env * horizon))
    B_obs = np.zeros((horizon, n_env, D), np.float32)
    B_act = np.zeros((horizon, n_env), np.int64)
    B_logp = np.zeros((horizon, n_env), np.float32)
    B_val = np.zeros((horizon + 1, n_env), np.float32)
    B_rew = np.zeros((horizon, n_env), np.float32)
    B_done = np.zeros((horizon, n_env), np.float32)
    B_act_mask = np.zeros((horizon, n_env), np.float32)
    best = -1.0
    t_start = time.time()
    log = open(out / "log.jsonl", "a")
    for u in range(n_upd):
        envs.finished.clear()
        for t in range(horizon):
            with torch.no_grad():
                logits, v = net(torch.from_numpy(obs))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                B_logp[t] = dist.log_prob(a).numpy()
            B_obs[t] = obs
            B_act[t] = a.numpy()
            for i, fn in enumerate(field_acts):
                m = ~learner & (field_of == i)
                B_act[t, m] = fn(obs[m])
            B_val[t] = v.numpy()
            o, r, d = envs.step(B_act[t])
            obs = o.copy()
            B_rew[t] = r
            B_done[t] = d
            B_act_mask[t] = envs.active & learner  # waiting balloons and field pilots have nothing to learn from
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
        f_obs = torch.from_numpy(B_obs.reshape(-1, D))
        f_act = torch.from_numpy(B_act.reshape(-1))
        f_logp = torch.from_numpy(B_logp.reshape(-1))
        f_adv = torch.from_numpy(adv.reshape(-1))
        f_ret = torch.from_numpy(ret.reshape(-1))
        f_m = torch.from_numpy(B_act_mask.reshape(-1))
        f_l = torch.from_numpy(np.tile(learner, horizon).astype(np.float32))
        live = f_m > 0
        f_adv = (f_adv - f_adv[live].mean()) / (f_adv[live].std() + 1e-8)
        n = f_obs.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                logits, v = net(f_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                m = f_m[idx]
                w = m / m.sum().clamp(min=1.0)
                ratio = torch.exp(dist.log_prob(f_act[idx]) - f_logp[idx])
                pg = -(torch.min(ratio * f_adv[idx], torch.clamp(ratio, 1 - clip, 1 + clip) * f_adv[idx]) * w).sum()
                vl = 0.5 * ((v - f_ret[idx]).pow(2) * f_l[idx]).sum() / f_l[idx].sum().clamp(min=1.0)
                loss = 0.5 * vl
                if u >= warm:                    # first let the value head settle, then move the policy
                    loss = loss + pg - ent * (dist.entropy() * w).sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        res = np.concatenate([f[0] for f in envs.finished]) if envs.finished else np.zeros(1)   # all seats
        row = dict(update=u, steps=(u + 1) * n_env * horizon, minutes=round((time.time() - t_start) / 60, 1),
                   train_km=float(res.mean()), train_void=float((res == 0).mean()),
                   races=len(envs.finished), reward=float(B_rew.sum() / max(1, B_done.sum())))
        if u % 5 == 4 or u == n_upd - 1:
            if field_nets:
                fns = [sampler(net, 1)] * learners + [sampler(field_nets[i % len(field_nets)], 2 + i)
                                                      for i in range(SIZE - learners)]
                final, who = E.fly_groups(world, rules, valid, fns, SIZE, seed=7)
                who = (who >= learners).astype(int)
            else:
                final, who = E.fly_groups(world, rules, valid, [sampler(net, 1), sampler(base, 2)], SIZE, seed=7)
            s = race_stats(final, who, 0)
            row.update({"valid_" + k: v for k, v in s.items()})
            torch.save(net.state_dict(), out / "last.pt")
            score = s["mean_km"] if reward == "dist" else s["win_rate"]
            if score > best:
                best = score
                torch.save(net.state_dict(), out / "best.pt")
        log.write(json.dumps(row) + "\n")
        log.flush()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--reward", required=True, choices=("dist", "win", "rank"))
    ap.add_argument("--init", required=True)
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--field", nargs="*", default=None, help="fixed pilots that fly the other seats")
    ap.add_argument("--learners", type=int, default=SIZE, help="seats per race flown by the pilot in training")
    args = ap.parse_args()
    train(args.name, args.steps, args.reward, args.init, seed=args.seed, field=args.field, learners=args.learners)
