"""Physics and rule checks on the race windows (needs the downloaded data)."""
import numpy as np
import pytest

from gbrace import data, geo, sim


@pytest.fixture(scope="module")
def world():
    return data.load_world(splits=("race",), limit=1)


def _launch(world, lat=50.0, lon=10.0, t0=20.0):
    S = np.zeros(sim.N_S)
    sim.launch(S, 0, world.doy[0], t0, lat, lon, world.zone, world.terrain)
    return S


def test_launch_is_light_and_loaded(world):
    S = _launch(world)
    assert 450.0 <= S[sim.S_MB] <= 600.0
    assert 0.0 < sim.net_lift(S[sim.S_Z], S[sim.S_MG], S[sim.S_MB], S[sim.S_DT]) < 10.0


def test_holds_a_height_and_spends_sand(world):
    S = _launch(world)
    args = world.args(geo.RULES_ALL_OPEN)
    for _ in range(12):
        sim.advance(S, 3, *args, -1, 0.0, 0.0)
    assert abs(S[sim.S_Z] - 1500.0) < 200.0
    assert S[sim.S_MB] < S[sim.S_MB0]


def test_landing_on_open_land_counts(world):
    S = _launch(world)
    args = world.args(geo.RULES_ALL_OPEN)
    for _ in range(4):
        sim.advance(S, 2, *args, -1, 0.0, 0.0)
    for _ in range(10):
        sim.advance(S, sim.A_LAND, *args, -1, 0.0, 0.0)
    assert S[sim.S_STATUS] == sim.LANDED
    assert sim.result_km(S) == S[sim.S_DIST] > 0.0


def test_closed_zone_voids_the_flight(world):
    S = _launch(world, lat=53.9, lon=27.6)          # Minsk
    sim.advance(S, 2, *world.args(geo.RULES_2021), -1, 0.0, 0.0)
    assert S[sim.S_STATUS] == sim.CLOSED_END
    assert sim.result_km(S) == 0.0


def test_forecast_run_is_never_from_the_future():
    for t in np.arange(17.0, 119.0, 0.5):
        run_time = 12.0 * (sim.latest_cycle(t) + 1)
        assert run_time + 5.0 <= t


def test_win_reward_pays_one_balloon_per_race():
    import numpy as np
    from gbrace import data, env as E, geo, sim
    world = data.load_world(splits=("valid",), limit=1)
    env = E.VecGroups(world, "valid", 4, 8, geo.RULES_2021, "win", seed=3)
    env.reset()
    rng = np.random.default_rng(0)
    paid = 0.0
    for _ in range(300):
        _, r, d = env.step(rng.integers(0, sim.N_ACT, env.n))
        paid += float(r.sum())
        assert set(np.unique(r)) <= {0.0, 1.0}
        assert (r[~d] == 0).all()
    with_winner = sum(1 for res, _, _ in env.finished if res.max() > 0)
    assert len(env.finished) > 0 and paid == with_winner


def test_planner_scores_match_a_reflight_under_uncertainty():
    """The optimiser must imagine with the simulator as it is now, not a stale compiled copy."""
    import numpy as np
    from gbrace import data, geo, launches, planner, sim
    world = data.load_world(splits=("valid",))
    spec = launches.launch_set(world, "valid", 1, seed=123)[0]
    args = world.args(geo.RULES_2021)
    win, t0, lat, lon = spec
    S = np.zeros(sim.N_S)
    sim.launch(S, win, world.doy[win], t0, lat, lon, world.zone, world.terrain, 1.0, launches.spec_seed(spec))
    b = planner.bias_set(0.0)
    plan, score = planner.search(S, np.zeros(0, np.int64), 64, 1, 8, *args, -1, b, 0)
    again = sim.result_km(sim.fly_plan(S, plan, planner.BLOCK, *args, -1, 0.0, 0.0))
    assert abs(score - again) < 1e-6


def test_shifted_rival_inputs_match_the_plain_ones_at_zero_shift():
    import numpy as np
    from gbrace import data, env as E, geo, sim
    world = data.load_world(splits=("valid",), limit=1)
    envs = [E.VecGroups(world, "valid", 4, 8, geo.RULES_2021, "dist", seed=3) for _ in range(3)]
    envs[1].shift = np.zeros(envs[1].n)
    envs[2].shift = np.full(envs[2].n, 300.0)
    for e in envs:
        e.reset()
    rng = np.random.default_rng(0)
    seen_behind = False
    for _ in range(60):
        a = rng.integers(0, sim.N_ACT - 1, envs[0].n)
        o = [e.step(a, relaunch=False)[0] for e in envs]
        r0, r1, r2 = (x[:, E.OBS_DIM:] for x in o)
        cols = [0, 1, 2, 3, 4, 5, 6, 7]                    # the direction to the leader may differ on exact ties
        assert np.allclose(r0[:, cols], r1[:, cols])
        assert (r2[:, 4] <= r0[:, 4] + 1e-6).all()         # rivals moved ahead: my margin can only shrink
        assert np.allclose(r0[:, [0, 1, 5, 6]], r2[:, [0, 1, 5, 6]])
        seen_behind |= bool((r2[:, 4] < r0[:, 4] - 0.1).any())
    assert seen_behind
