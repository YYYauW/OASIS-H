from __future__ import annotations

import math
import random

import numpy as np

from sat_marl_env.config import EnvConfig
from sat_marl_env.env import SatTaskingEnv
from sat_marl_env.orbital import sun_unit_ecef


def _env(flag: bool) -> SatTaskingEnv:
    return SatTaskingEnv(
        EnvConfig(
            num_satellites=24,
            num_tasks=600,
            num_planes=4,
            max_steps=60,
            random_seed=3,
            visibility_window_input=flag,
        )
    )


def test_noaa_sun_model_matches_reference_points():
    # Subsolar point near 23.4 N at the June solstice, near 0 at equinox.
    june = sun_unit_ecef(172.0, 12.0)
    assert abs(math.degrees(math.asin(june[2])) - 23.44) < 0.3
    march = sun_unit_ecef(80.0, 12.0)
    assert abs(math.degrees(math.asin(march[2]))) < 1.0
    # Equation of time: early November the Sun crosses Greenwich ~16 min
    # before 12:00 UTC, so at noon UTC the subsolar point is ~4 deg west.
    nov = sun_unit_ecef(307.0, 12.0)
    lon = math.degrees(math.atan2(nov[1], nov[0]))
    assert -4.6 < lon < -3.0


def test_window_features_widen_observations_only_when_enabled():
    plain, windowed = _env(False), _env(True)
    obs_plain, _ = plain.reset(seed=3)
    obs_win, _ = windowed.reset(seed=3)
    agent = plain.agents[0]
    assert obs_plain[agent]["self"].shape == (24,)
    assert obs_plain[agent]["candidates"].shape[1] == 24
    assert obs_win[agent]["self"].shape == (24 + SatTaskingEnv.self_window_dim,)
    assert obs_win[agent]["candidates"].shape[1] == 24 + SatTaskingEnv.task_window_dim
    for observation in obs_win.values():
        assert np.all(np.abs(observation["self"]) <= 1.0 + 1e-6)
        assert np.all(np.abs(observation["candidates"]) <= 1.0 + 1e-6)


def test_window_restriction_never_changes_feasibility_and_respects_sun():
    env = _env(True)
    env.reset(seed=3)
    vis = env._visibility
    assert vis is not None
    # Every optical window satisfies the request's sun-elevation threshold.
    for w in range(vis.task.size):
        task = env._tasks[int(vis.task[w])]
        if task.required_mode == "optical":
            assert vis.min_sun_elevation_deg[w] >= task.min_sun_elevation_deg - 1e-9
    rng = random.Random(0)
    pairs = [(rng.randrange(24), rng.randrange(600)) for _ in range(400)]
    for sat_id, task_id in pairs:
        sat, task = env._satellites[sat_id], env._tasks[task_id]
        env._plan_cache.clear()
        restricted = env._plan_task(sat, task)[0]
        original = env._window_steps
        env._window_steps = lambda *args: None
        env._plan_cache.clear()
        unrestricted = env._plan_task(sat, task)[0]
        env._window_steps = original
        assert restricted == unrestricted
