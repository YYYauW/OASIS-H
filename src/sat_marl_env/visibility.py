"""Precomputed satellite--target access windows and ground contacts.

An access window is a maximal run of time samples during which *every*
imaging constraint that does not depend on the spacecraft's dynamic state is
met at once:

* the target lies inside its request interval ``[release, deadline]``;
* elevation >= ``min_observation_elevation_deg`` and off-nadir <= ``max_off_nadir_deg``;
* LVLH roll / pitch / yaw stay inside the attitude envelope;
* effective ground resolution and swath satisfy the request;
* the payload mode matches;
* for optical requests, the target's sun elevation >= ``min_sun_elevation_deg``.

The table is built once per episode from the ephemeris and then serves as an
explicit policy input (time to window open, window remaining, competing
supply, sun margin) and as the candidate shortlist.  Dynamic constraints such
as slew time, energy, storage and payload warm-up remain in ``_plan_task``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .orbital import geodetic_to_ecef, propagate_kepler, sun_unit_ecef

MODE_INDEX = {"optical": 0, "sar": 1, "infrared": 2}


@dataclass(slots=True)
class VisibilityWindows:
    sample_seconds: float
    horizon_seconds: float
    task: np.ndarray
    sat: np.ndarray
    start_s: np.ndarray
    end_s: np.ndarray
    peak_elevation_deg: np.ndarray
    min_off_nadir_deg: np.ndarray
    min_sun_elevation_deg: np.ndarray
    by_sat: list[np.ndarray]
    by_task: list[np.ndarray]
    pair: dict[tuple[int, int], np.ndarray]
    contact_station: list[np.ndarray]
    contact_start_s: list[np.ndarray]
    contact_end_s: list[np.ndarray]
    stats: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def pair_windows(self, task_id: int, sat_id: int) -> np.ndarray:
        return self.pair.get((task_id, sat_id), _EMPTY)

    def pair_future(self, task_id: int, sat_id: int, now_s: float) -> np.ndarray:
        idx = self.pair_windows(task_id, sat_id)
        if idx.size == 0:
            return idx
        return idx[self.end_s[idx] + self.sample_seconds > now_s + 1e-9]

    def pair_overlaps(
        self, task_id: int, sat_id: int, t0: float, t1: float, pad: float = 0.0
    ) -> bool:
        idx = self.pair_windows(task_id, sat_id)
        if idx.size == 0:
            return False
        return bool(
            np.any(
                (self.start_s[idx] - pad <= t1 + 1e-9)
                & (self.end_s[idx] + pad >= t0 - 1e-9)
            )
        )

    def sat_overlapping(self, sat_id: int, t0: float, t1: float) -> np.ndarray:
        idx = self.by_sat[sat_id]
        if idx.size == 0:
            return idx
        return idx[(self.start_s[idx] <= t1 + 1e-9) & (self.end_s[idx] >= t0 - 1e-9)]

    def task_supply(self, task_id: int, now_s: float) -> int:
        """Distinct satellites that still have an access window for the task."""
        idx = self.by_task[task_id]
        if idx.size == 0:
            return 0
        alive = idx[self.end_s[idx] >= now_s - 1e-9]
        return int(np.unique(self.sat[alive]).size)

    def next_contact(self, sat_id: int, now_s: float) -> tuple[float, float]:
        """Return (seconds until a contact opens, seconds left in the current one)."""
        starts = self.contact_start_s[sat_id]
        ends = self.contact_end_s[sat_id]
        if starts.size == 0:
            return math.inf, 0.0
        current = (starts <= now_s + 1e-9) & (ends >= now_s - 1e-9)
        remaining = float(np.max(ends[current] - now_s)) if np.any(current) else 0.0
        future = starts[starts > now_s + 1e-9]
        until = 0.0 if remaining > 0 else (float(future.min() - now_s) if future.size else math.inf)
        return until, remaining

    def summary(self) -> dict[str, Any]:
        return dict(self.stats)


_EMPTY = np.empty(0, dtype=np.int64)


def _sat_states(env: Any, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ECEF position/velocity, shape [T, N, 3], at ``times`` seconds."""
    cfg = env.config
    sats = env._satellites
    n, t = len(sats), len(times)
    positions = np.empty((t, n, 3))
    velocities = np.empty((t, n, 3))
    ephem = env._ephemeris
    if ephem is not None and hasattr(ephem, "_interpolate"):
        for sat in sats:
            p, v = ephem._interpolate(times, sat.sat_id, "ecef")
            positions[:, sat.sat_id], velocities[:, sat.sat_id] = p, v
        return positions, velocities
    if ephem is not None:
        index = np.rint(times / ephem.step_duration_seconds).astype(int)
        if not np.allclose(index * ephem.step_duration_seconds, times, atol=1e-6):
            raise ValueError("Visibility samples must align with ephemeris samples")
        index = np.minimum(index, ephem.num_steps - 1)
        return (
            ephem.position_ecef_km[index].astype(np.float64),
            ephem.velocity_ecef_km_s[index].astype(np.float64),
        )
    for sat in sats:
        for row, seconds in enumerate(times):
            _, v_eci, p_ecef = propagate_kepler(
                sat.orbital_elements,
                float(seconds),
                cfg.earth_mu_km3_s2,
                cfg.earth_rotation_rate_rad_s,
            )
            positions[row, sat.sat_id] = p_ecef
            velocities[row, sat.sat_id] = env._ecef_velocity_from_eci(
                p_ecef, v_eci, float(seconds)
            )
    return positions, velocities


def _runs(keys: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Start offsets of maximal consecutive-sample runs within equal keys."""
    if keys.size == 0:
        return np.empty(0, dtype=np.int64)
    breaks = np.flatnonzero((keys[1:] != keys[:-1]) | (samples[1:] != samples[:-1] + 1)) + 1
    return np.concatenate(([0], breaks)).astype(np.int64)


def build_visibility_windows(env: Any, sample_seconds: float | None = None) -> VisibilityWindows:
    cfg = env.config
    step = float(cfg.step_duration_seconds)
    if sample_seconds is None:
        sample_seconds = float(getattr(cfg, "visibility_sample_seconds", 0.0) or step)
    horizon = (cfg.max_steps + cfg.planning_lookahead_steps) * step
    times = np.arange(0.0, horizon + 1e-9, sample_seconds)
    positions, velocities = _sat_states(env, times)
    radius = cfg.earth_radius_km

    tasks = env._tasks
    m = len(tasks)
    target_ecef = np.asarray(
        [geodetic_to_ecef(t.target_lat_deg, t.target_lon_deg, radius) for t in tasks]
    ).reshape(m, 3)
    target_up = target_ecef / np.linalg.norm(target_ecef, axis=1, keepdims=True)
    release_s = np.asarray([t.release_step * step for t in tasks])
    deadline_s = np.asarray([t.deadline_step * step for t in tasks])
    task_mode = np.asarray([MODE_INDEX[t.required_mode] for t in tasks])
    task_res = np.asarray([t.required_resolution_m for t in tasks])
    task_swath = np.asarray([0.0 if t.is_area else t.required_swath_km for t in tasks])
    task_min_sun = np.asarray(
        [t.min_sun_elevation_deg if t.required_mode == "optical" else -90.0 for t in tasks]
    )

    sats = env._satellites
    sat_mode = np.asarray([MODE_INDEX[s.payload_mode] for s in sats])
    sat_res = np.asarray([s.resolution_m for s in sats])
    sat_swath = np.asarray([s.swath_width_km for s in sats])
    sat_half_fov = np.radians(np.asarray([s.field_of_view_deg for s in sats]) / 2.0)

    # Conservative central-angle cap: the largest Earth angle reachable at
    # the off-nadir limit from the highest satellite, plus a 1-degree margin.
    max_alt = float(np.max(np.linalg.norm(positions, axis=2)) - radius)
    eta = math.radians(cfg.max_off_nadir_deg)
    ratio = (radius + max_alt) / radius * math.sin(eta)
    lam = (math.asin(ratio) - eta) if ratio < 1.0 else math.acos(radius / (radius + max_alt))
    cos_cap = math.cos(lam + math.radians(1.0))

    epoch_day, epoch_hour = cfg.epoch_day_of_year, cfg.epoch_utc_hour
    rows: list[np.ndarray] = []
    for k, seconds in enumerate(times):
        active = np.flatnonzero((release_s <= seconds + 1e-9) & (deadline_s >= seconds - 1e-9))
        if active.size == 0:
            continue
        p = positions[k]
        sub = p / np.linalg.norm(p, axis=1, keepdims=True)
        near = (target_up[active] @ sub.T) >= cos_cap
        a_idx, s_idx = np.nonzero(near)
        if a_idx.size == 0:
            continue
        j = active[a_idx]
        compatible = task_mode[j] == sat_mode[s_idx]
        j, s_idx = j[compatible], s_idx[compatible]
        if j.size == 0:
            continue
        sp, sv = p[s_idx], velocities[k][s_idx]
        los = target_ecef[j] - sp
        rng = np.maximum(np.linalg.norm(los, axis=1), 1e-9)
        los_u = los / rng[:, None]
        up = target_up[j]
        elev = np.degrees(np.arcsin(np.clip(np.sum(-los_u * up, axis=1), -1, 1)))
        radial = sp / np.linalg.norm(sp, axis=1, keepdims=True)
        nadir = -radial
        off = np.degrees(np.arccos(np.clip(np.sum(los_u * nadir, axis=1), -1, 1)))
        along = sv - np.sum(sv * radial, axis=1, keepdims=True) * radial
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
        cross = np.cross(along, nadir)
        cross /= np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-9)
        nadir_comp = np.maximum(np.sum(los_u * nadir, axis=1), 1e-9)
        roll = np.degrees(np.arctan2(np.sum(los_u * cross, axis=1), nadir_comp))
        pitch = np.degrees(np.arctan2(np.sum(los_u * along, axis=1), nadir_comp))
        altitude = np.maximum(1.0, np.linalg.norm(sp, axis=1) - radius)
        cos_off = np.maximum(np.cos(np.radians(off)), 0.1)
        eff_res = sat_res[s_idx] * rng / altitude
        eff_swath = np.minimum(sat_swath[s_idx] / cos_off, 2.0 * rng * np.tan(sat_half_fov[s_idx]))
        day = epoch_day + seconds / 86400.0
        hour = (epoch_hour + seconds / 3600.0) % 24.0
        sun = np.degrees(np.arcsin(np.clip(up @ sun_unit_ecef(day, hour), -1, 1)))
        ok = (
            (elev >= cfg.min_observation_elevation_deg)
            & (off <= cfg.max_off_nadir_deg)
            & (np.abs(roll) <= cfg.max_roll_deg)
            & (np.abs(pitch) <= cfg.max_pitch_deg)
            & (eff_res <= task_res[j])
            & (eff_swath >= task_swath[j])
            & (sun >= task_min_sun[j])
        )
        if np.any(ok):
            rows.append(
                np.column_stack(
                    [np.full(int(ok.sum()), k), j[ok], s_idx[ok], elev[ok], off[ok], sun[ok]]
                )
            )

    if rows:
        data = np.concatenate(rows)
        order = np.lexsort((data[:, 0], data[:, 2], data[:, 1]))
        data = data[order]
        sample_idx = data[:, 0].astype(np.int64)
        task_idx = data[:, 1].astype(np.int64)
        sat_idx = data[:, 2].astype(np.int64)
        keys = task_idx * (len(sats) + 1) + sat_idx
        starts = _runs(keys, sample_idx)
        ends = np.concatenate((starts[1:], [len(data)])) - 1
        w_task, w_sat = task_idx[starts], sat_idx[starts]
        w_start = times[sample_idx[starts]]
        w_end = times[sample_idx[ends]]
        w_peak = np.maximum.reduceat(data[:, 3], starts)
        w_off = np.minimum.reduceat(data[:, 4], starts)
        w_sun = np.minimum.reduceat(data[:, 5], starts)
    else:
        w_task = w_sat = np.empty(0, dtype=np.int64)
        w_start = w_end = w_peak = w_off = w_sun = np.empty(0)

    by_sat = [np.empty(0, dtype=np.int64) for _ in sats]
    by_task = [np.empty(0, dtype=np.int64) for _ in tasks]
    pair: dict[tuple[int, int], np.ndarray] = {}
    if w_task.size:
        order = np.lexsort((w_start, w_sat))
        cuts = np.flatnonzero(np.diff(w_sat[order])) + 1
        for chunk in np.split(order, cuts):
            by_sat[int(w_sat[chunk[0]])] = chunk
        order = np.lexsort((w_start, w_task))
        cuts = np.flatnonzero(np.diff(w_task[order])) + 1
        for chunk in np.split(order, cuts):
            by_task[int(w_task[chunk[0]])] = chunk
        pkeys = w_task * (len(sats) + 1) + w_sat
        order = np.lexsort((w_start, pkeys))
        cuts = np.flatnonzero(np.diff(pkeys[order])) + 1
        for chunk in np.split(order, cuts):
            pair[(int(w_task[chunk[0]]), int(w_sat[chunk[0]]))] = chunk

    # Ground contacts: elevation-valid runs per satellite/station.
    stations = env._ground_stations
    max_ground = float(getattr(cfg, "max_ground_elevation_deg", 90.0))
    station_ecef = np.asarray(
        [geodetic_to_ecef(g.latitude_deg, g.longitude_deg, radius) for g in stations]
    ).reshape(len(stations), 3)
    contact_station, contact_start, contact_end = [], [], []
    for sat in sats:
        st, a_list, b_list = [], [], []
        for g_idx, g in enumerate(stations):
            los = positions[:, sat.sat_id] - station_ecef[g_idx]
            up = station_ecef[g_idx] / np.linalg.norm(station_ecef[g_idx])
            elev = np.degrees(np.arcsin(np.clip((los @ up) / np.linalg.norm(los, axis=1), -1, 1)))
            visible = (elev >= g.min_elevation_deg) & (elev <= max_ground)
            edges = np.diff(np.concatenate(([0], visible.astype(np.int8), [0])))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
                st.append(g_idx)
                a_list.append(times[a])
                b_list.append(times[b])
        contact_station.append(np.asarray(st, dtype=np.int64))
        contact_start.append(np.asarray(a_list))
        contact_end.append(np.asarray(b_list))

    point_tasks = [t for t in tasks if not t.is_area]
    servable = 0
    for t in point_tasks:
        idx = by_task[t.task_id]
        if idx.size and np.unique(w_sat[idx]).size >= t.required_observers:
            servable += 1
    optical = np.flatnonzero(task_mode == 0)
    night = 0
    if optical.size:
        # Optical requests whose whole request interval has the target below
        # the sun-elevation threshold: unservable by any satellite.
        for jj in optical:
            grid = times[(times >= release_s[jj] - 1e-9) & (times <= deadline_s[jj] + 1e-9)]
            if grid.size == 0:
                continue
            best = max(
                math.degrees(
                    math.asin(
                        float(
                            np.clip(
                                target_up[jj]
                                @ sun_unit_ecef(
                                    epoch_day + g / 86400.0, (epoch_hour + g / 3600.0) % 24.0
                                ),
                                -1,
                                1,
                            )
                        )
                    )
                )
                for g in grid[:: max(1, len(grid) // 4)]
            )
            if best < task_min_sun[jj]:
                night += 1
    stats = dict(
        windows=int(w_task.size),
        sample_seconds=float(sample_seconds),
        point_tasks=len(point_tasks),
        servable_point_tasks=int(servable),
        servable_point_fraction=float(servable / max(1, len(point_tasks))),
        optical_tasks=int(optical.size),
        optical_tasks_dark_whole_request=int(night),
        tasks_with_any_window=int(sum(1 for idx in by_task if idx.size)),
        mean_windows_per_satellite=float(w_task.size / max(1, len(sats))),
    )
    return VisibilityWindows(
        sample_seconds=float(sample_seconds),
        horizon_seconds=float(horizon),
        task=w_task,
        sat=w_sat,
        start_s=w_start,
        end_s=w_end,
        peak_elevation_deg=w_peak,
        min_off_nadir_deg=w_off,
        min_sun_elevation_deg=w_sun,
        by_sat=by_sat,
        by_task=by_task,
        pair=pair,
        contact_station=contact_station,
        contact_start_s=contact_start,
        contact_end_s=contact_end,
        stats=stats,
    )
