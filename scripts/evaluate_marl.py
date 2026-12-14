from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluate_policy import collect_events, collect_frame, config_from_checkpoint
from marl_common import (
    ActorCritic,
    AgentQNetwork,
    FastSlowOpportunityGraphActorCritic,
    HierarchicalCoalitionActorCritic,
    OpportunityGraphActorCritic,
    flatten_hierarchical_coalition_all,
    flatten_local_all,
    flatten_opportunity_graph_all,
    resolve_device,
    slow_strategy_features,
)
from sat_marl_env import SatTaskingEnv
from train_dqn import QNetwork, flatten_all




def write_progress(args, episodes_done, episodes_total, step, max_steps, started, rows):
    """Live progress next to the output file: <output>.progress.json."""
    import json, os, time as _time

    elapsed = _time.perf_counter() - started
    fraction = (episodes_done + step / max(1, max_steps)) / max(1, episodes_total)
    done = [float(row["completed_tasks"]) for row in rows if "completed_tasks" in row]
    payload = {
        "episodes_done": episodes_done,
        "episodes_total": episodes_total,
        "step": step,
        "max_steps": max_steps,
        "fraction": round(fraction, 4),
        "elapsed_seconds": round(elapsed, 1),
        "eta_seconds": round(elapsed * (1 - fraction) / fraction, 1) if fraction > 0 else None,
        "mean_completed_tasks": round(sum(done) / len(done), 2) if done else None,
        "updated_at": _time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = args.output.with_name(args.output.name + ".progress.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)

def test_payload_overrides(config, args):
    """Apply test-only payload power rules on top of the checkpoint's env config."""
    from dataclasses import replace

    changes = {}
    if getattr(args, "no_payload_warmup_cooldown", False):
        changes.update(
            payload_warmup_seconds=0.0,
            payload_warmup_energy=0.0,
            payload_cooldown_seconds=0.0,
        )
    if getattr(args, "payload_min_switch_seconds", None) is not None:
        changes["payload_min_switch_interval_seconds"] = float(args.payload_min_switch_seconds)
    if getattr(args, "downlink_total_gbps", None) is not None:
        # Total station rate shared equally by its channels; Gb/s -> MB/s is /8*1000.
        per_channel_mb_s = args.downlink_total_gbps * 1000.0 / 8.0 / config.ground_station_channels
        changes["ground_station_rate_mb_per_step"] = per_channel_mb_s * config.step_duration_seconds
    if getattr(args, "compression_ratio", None) is not None:
        changes["compression_ratio_override"] = float(args.compression_ratio)
    simple = {
        "max_storage_mb": "max_storage",
        "solar_charge_per_step": "solar_charge_per_step",
        "max_angular_rate_deg_s": "max_angular_rate_deg_s",
        "max_angular_accel_deg_s2": "max_angular_accel_deg_s2",
        "stabilization_seconds": "stabilization_seconds",
        "min_sun_elevation_deg": "optical_min_sun_elevation_deg",
        "uniform_payload_mode": "uniform_payload_mode",
        "uniform_payload_resolution_m": "uniform_payload_resolution_m",
        "uniform_payload_swath_km": "uniform_payload_swath_km",
    }
    for arg_name, field_name in simple.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            changes[field_name] = value
    return replace(config, **changes) if changes else config

def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.eval.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def algorithm_id(checkpoint: dict, metrics: dict) -> str:
    explicit = checkpoint.get("algorithm_id")
    if explicit:
        return str(explicit)
    name = str((metrics.get("algorithm") or {}).get("name", "ps_dqn"))
    return "ps_dqn" if "dqn" in name else name


def build_policy(
    checkpoint: dict,
    metrics: dict,
    observations: dict,
    device: torch.device,
) -> tuple[str, Callable[[dict], dict[str, int]]]:
    algo = algorithm_id(checkpoint, metrics)
    train_args = metrics.get("args") or {}
    if algo == "ps_dqn":
        include_global = not bool(train_args.get("local_observation_only", False))
        _, vectors, masks = flatten_all(observations, include_global)
        network = QNetwork(
            vectors.shape[1],
            masks.shape[1],
            int(train_args.get("hidden_dim", 256)),
            int(train_args.get("hidden_layers", 2)),
            str(train_args.get("activation", "relu")),
            bool(train_args.get("layer_norm", True)),
        ).to(device)
        network.load_state_dict(checkpoint["policy"])
        network.eval()

        def choose(current: dict) -> dict[str, int]:
            agents, current_vectors, current_masks = flatten_all(
                current, include_global
            )
            with torch.no_grad():
                q_values = network(
                    torch.as_tensor(
                        current_vectors, dtype=torch.float32, device=device
                    )
                ).cpu().numpy()
            q_values[~current_masks] = -1e9
            actions = np.argmax(q_values, axis=1)
            return {agent: int(actions[row]) for row, agent in enumerate(agents)}

        return algo, choose

    agents, local, global_state, masks = flatten_local_all(observations)
    if algo in {
        "oasis_graph",
        "oasis_fast_slow_graph",
        "oasis_hierarchical_coalition_graph",
    }:
        hierarchical = algo == "oasis_hierarchical_coalition_graph"
        flatten_graph = (
            flatten_hierarchical_coalition_all
            if hierarchical
            else flatten_opportunity_graph_all
        )
        graph_agents, graph_local, graph_global, graph_masks = flatten_graph(
            observations
        )
        candidate_k = int(train_args.get("candidate_k", graph_masks.shape[1] - 2))
        first_obs = observations[graph_agents[0]]
        feature_dims = dict(
            self_dim=int(first_obs["self"].shape[0]),
            task_dim=int(first_obs["candidates"].shape[1]),
        )
        neighbor_k = int(train_args.get("neighbor_k", 6))
        fast_slow = algo == "oasis_fast_slow_graph"
        if hierarchical:
            model = HierarchicalCoalitionActorCritic(
                critic_dim=graph_local.shape[1] + len(graph_global),
                **feature_dims,
                candidate_k=candidate_k,
                neighbor_k=neighbor_k,
                hidden_dim=int(train_args.get("hidden_dim", 256)),
                activation=str(train_args.get("activation", "relu")),
                layer_norm=bool(train_args.get("layer_norm", True)),
                factorized_critic=bool(
                    train_args.get("factorized_critic", True)
                ),
            ).to(device)
        elif fast_slow:
            initial_slow = slow_strategy_features(
                graph_local, candidate_k, neighbor_k
            )
            critic_dim = graph_local.shape[1] + initial_slow.shape[1] + len(graph_global)
            model = FastSlowOpportunityGraphActorCritic(
                critic_dim=critic_dim,
                **feature_dims,
                candidate_k=candidate_k,
                neighbor_k=neighbor_k,
                hidden_dim=int(train_args.get("hidden_dim", 256)),
                intent_dim=int(train_args.get("slow_intent_dim", 64)),
                activation=str(train_args.get("activation", "relu")),
                layer_norm=bool(train_args.get("layer_norm", True)),
            ).to(device)
        else:
            model = OpportunityGraphActorCritic(
                critic_dim=graph_local.shape[1] + len(graph_global),
                **feature_dims,
                candidate_k=candidate_k,
                neighbor_k=neighbor_k,
                hidden_dim=int(train_args.get("hidden_dim", 256)),
                activation=str(train_args.get("activation", "relu")),
                layer_norm=bool(train_args.get("layer_norm", True)),
            ).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        factor_messages = bool(train_args.get("graph_factor_messages", True))
        weak_mean_field = bool(train_args.get("weak_mean_field", True))
        learned_resource_bids = bool(train_args.get("learned_resource_bids", True))
        slow_interval = max(1, int(train_args.get("slow_interval", 8)))
        slow_snapshot: np.ndarray | None = None
        policy_step = 0

        def choose_graph(current: dict) -> dict[str, int | dict[str, float | int]]:
            nonlocal slow_snapshot, policy_step
            current_agents, current_local, _, current_masks = flatten_graph(current)
            if not factor_messages:
                current_local = current_local.copy()
                factor_stop = -12 if hierarchical else None
                factor_start = (
                    factor_stop - candidate_k * 4
                    if factor_stop is not None
                    else -candidate_k * 4
                )
                current_local[:, factor_start:factor_stop] = 0.0
            if hierarchical and not weak_mean_field:
                current_local = current_local.copy()
                current_local[:, -12:] = 0.0
            if fast_slow:
                if slow_snapshot is None or policy_step % slow_interval == 0:
                    slow_snapshot = slow_strategy_features(
                        current_local, candidate_k, neighbor_k
                    )
                current_local = np.concatenate(
                    [current_local, slow_snapshot], axis=1
                )
            policy_step += 1
            with torch.no_grad():
                logits = model.policy_logits(
                    torch.as_tensor(
                        current_local, dtype=torch.float32, device=device
                    )
                ).cpu().numpy()
            logits[~current_masks] = -1e9
            actions = np.argmax(logits, axis=1)
            return {
                agent: (
                    {"action": int(actions[row]), "bid": float(logits[row, actions[row]])}
                    if int(actions[row]) >= 2 and learned_resource_bids
                    else int(actions[row])
                )
                for row, agent in enumerate(current_agents)
            }

        def reset_strategy() -> None:
            nonlocal slow_snapshot, policy_step
            slow_snapshot = None
            policy_step = 0

        choose_graph.reset_strategy = reset_strategy  # type: ignore[attr-defined]

        return algo, choose_graph

    if algo in {"ippo", "mappo", "oasis"}:
        critic_dim = local.shape[1] + (
            len(global_state) if algo in {"mappo", "oasis"} else 0
        )
        model = ActorCritic(
            local.shape[1],
            critic_dim,
            masks.shape[1],
            int(train_args.get("hidden_dim", 256)),
            int(train_args.get("hidden_layers", 2)),
            str(train_args.get("activation", "relu")),
            bool(train_args.get("layer_norm", True)),
        ).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()

        def choose(current: dict) -> dict[str, int]:
            current_agents, current_local, _, current_masks = flatten_local_all(
                current
            )
            with torch.no_grad():
                logits = model.policy_logits(
                    torch.as_tensor(
                        current_local, dtype=torch.float32, device=device
                    )
                ).cpu().numpy()
            logits[~current_masks] = -1e9
            actions = np.argmax(logits, axis=1)
            return {
                agent: int(actions[row])
                for row, agent in enumerate(current_agents)
            }

        return algo, choose

    if algo == "qmix":
        agent_network = AgentQNetwork(
            local.shape[1],
            masks.shape[1],
            int(train_args.get("hidden_dim", 256)),
            int(train_args.get("hidden_layers", 2)),
            str(train_args.get("activation", "relu")),
            bool(train_args.get("layer_norm", True)),
        ).to(device)
        agent_network.load_state_dict(checkpoint["agent_net"])
        agent_network.eval()

        def choose(current: dict) -> dict[str, int]:
            current_agents, current_local, _, current_masks = flatten_local_all(
                current
            )
            with torch.no_grad():
                q_values = agent_network(
                    torch.as_tensor(
                        current_local, dtype=torch.float32, device=device
                    )
                ).cpu().numpy()
            q_values[~current_masks] = -1e9
            actions = np.argmax(q_values, axis=1)
            return {
                agent: int(actions[row])
                for row, agent in enumerate(current_agents)
            }

        return algo, choose
    raise ValueError(f"Unsupported algorithm: {algo}")


def task_payload(env: SatTaskingEnv) -> list[dict]:
    return [
        {
            "id": task.task_id,
            "phase": round(float(task.target_phase), 6),
            "latitude": round(float(task.target_lat_deg), 5),
            "longitude": round(float(task.target_lon_deg), 5),
            "priority": round(float(task.priority), 3),
            "release": task.release_step,
            "deadline": task.deadline_step,
            "duration": task.duration,
            "required_mode": task.required_mode,
            "required_resolution_m": round(float(task.required_resolution_m), 3),
            "required_swath_km": round(float(task.required_swath_km), 3),
            "original_data_mb": round(float(task.original_data_mb), 3),
            "compressed_data_mb": round(float(task.compressed_data_mb), 3),
            "cooperation_mode": task.cooperation_mode,
            "required_observers": task.required_observers,
            "target_type": task.target_type,
            "area_width_km": round(float(task.area_width_km), 3),
            "area_height_km": round(float(task.area_height_km), 3),
            "area_orientation_deg": round(float(task.area_orientation_deg), 3),
            "coverage_threshold": round(float(task.coverage_threshold), 6),
            "coverage_fraction": round(float(task.coverage_fraction), 6),
            "required_strips": task.required_strips,
            "min_contributing_satellites": task.min_contributing_satellites,
            "strip_count": task.strip_count,
            "inside_imaged_area_km2": round(
                float(task.inside_imaged_area_km2), 6
            ),
            "outside_imaged_area_km2": round(
                float(task.outside_imaged_area_km2), 6
            ),
            "redundant_imaged_area_km2": round(
                float(task.redundant_imaged_area_km2), 6
            ),
            "strip_headings_deg": [
                round(float(value), 4) for value in task.strip_headings_deg
            ],
            "strip_footprints_local": task.strip_footprints_local,
            "observed_by": list(task.observed_by),
            "completed_by": task.completed_by,
            "completed_step": task.completed_step,
            "expired": task.expired,
        }
        for task in env.tasks
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--satellites", type=int, default=None)
    parser.add_argument("--tasks", type=int, default=None)
    parser.add_argument("--planes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--candidate-k", type=int, default=None)
    parser.add_argument("--neighbor-k", type=int, default=None)
    parser.add_argument("--ephemeris-cache", type=Path, default=None)
    parser.add_argument("--task-catalog", type=Path, default=None)
    parser.add_argument(
        "--eval-task-layout",
        choices=[
            "global_random",
            "curriculum_visible",
            "mixed",
            "mixed_curriculum",
            "catalog",
        ],
        default=None,
    )
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument(
        "--capture-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store the representative orbit animation; disable for large-scale benchmarks.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--no-payload-warmup-cooldown",
        action="store_true",
        help="Test-time physics: drop payload warm-up (time and energy) and cool-down.",
    )
    parser.add_argument(
        "--downlink-total-gbps",
        type=float,
        default=None,
        help="Test-time: total downlink rate per ground station (all channels), in Gb/s.",
    )
    parser.add_argument(
        "--compression-ratio",
        type=float,
        default=None,
        help="Test-time: fixed onboard compression ratio for every request (e.g. 0.25).",
    )
    parser.add_argument(
        "--payload-min-switch-seconds",
        type=float,
        default=None,
        help="Test-time physics: minimum seconds between two payload power switches.",
    )
    parser.add_argument("--max-storage-mb", type=float, default=None)
    parser.add_argument("--solar-charge-per-step", type=float, default=None)
    parser.add_argument("--max-angular-rate-deg-s", type=float, default=None)
    parser.add_argument("--max-angular-accel-deg-s2", type=float, default=None)
    parser.add_argument("--stabilization-seconds", type=float, default=None)
    parser.add_argument("--min-sun-elevation-deg", type=float, default=None)
    parser.add_argument("--uniform-payload-mode", type=str, default=None)
    parser.add_argument("--uniform-payload-resolution-m", type=float, default=None)
    parser.add_argument("--uniform-payload-swath-km", type=float, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    metrics = dict(checkpoint.get("metrics") or {})
    eval_episodes = max(1, args.eval_episodes)
    benchmark_rows: list[dict] = []
    representative_env: SatTaskingEnv | None = None
    representative_frames: list[dict] = []
    representative_schedule: list[dict] = []
    representative_summary: dict = {}
    choose_actions: Callable[[dict], dict[str, int]] | None = None
    algo = "unknown"
    summary_keys = (
        "completed_tasks",
        "delivery_servable_tasks",
        "observation_success_tasks",
        "observation_and_downlink_success_tasks",
        "observation_rate_servable",
        "delivery_rate_servable",
        "delivery_rate_observed",
        "delivered_priority",
        "cooperative_completed_tasks",
        "expired_tasks",
        "total_priority_completed",
        "mean_observation_quality",
        "downlinked_data_mb",
        "task_reward_total",
        "downlink_reward_total",
        "team_reward_total",
        "total_conflicts",
        "total_ground_conflicts",
        "total_invalid_actions",
        "total_window_misses",
        "decision_opportunity_rate",
        "task_decision_opportunity_rate",
        "avoidable_idle_actions",
        "forced_idle_actions",
        "area_tasks",
        "area_completed_tasks",
        "area_cooperative_completed_tasks",
        "mean_area_coverage",
        "priority_weighted_area_coverage",
        "area_strip_count",
        "area_inside_imaged_km2",
        "area_outside_imaged_km2",
        "area_redundant_imaged_km2",
        "area_outside_ratio",
        "area_redundancy_ratio",
        "active_reservations",
        "reserved_satellites",
        "reservation_created",
        "reservation_committed",
        "reservation_expired",
        "reservation_member_waste",
        "reservation_commit_rate",
        "mean_reservation_fill",
        "servable_point_tasks",
        "completed_over_servable",
    )

    benchmark_started = time.perf_counter()
    for episode_index in range(eval_episodes):
        episode_seed = args.seed + episode_index
        episode_started = time.perf_counter()
        env = SatTaskingEnv(test_payload_overrides(config_from_checkpoint(metrics, args), args))
        observations, _ = env.reset(seed=episode_seed)
        reset_seconds = time.perf_counter() - episode_started
        if choose_actions is None:
            algo, choose_actions = build_policy(
                checkpoint, metrics, observations, device
            )
        reset_strategy = getattr(choose_actions, "reset_strategy", None)
        if callable(reset_strategy):
            reset_strategy()
        capture_representative = episode_index == 0
        capture_frames = capture_representative and args.capture_frames
        frames = [collect_frame(env)] if capture_frames else []
        schedule_rows: list[dict] = []
        total_reward = 0.0
        episode_steps = 0
        for _ in range(env.config.max_steps):
            actions = choose_actions(observations)
            observations, rewards, terminations, truncations, infos = env.step(actions)
            mean_reward = float(np.mean(list(rewards.values())))
            total_reward += mean_reward
            episode_steps += 1
            if capture_representative:
                events = collect_events(infos)
                if capture_frames:
                    frames.append(collect_frame(env, mean_reward, events))
                for event in events:
                    schedule_rows.append(
                        {
                            "decision_step": env.step_count - 1,
                            "satellite": event.get("agent"),
                            **{key: value for key, value in event.items() if key != "agent"},
                        }
                    )
            if episode_steps % 20 == 0:
                write_progress(
                    args, episode_index, eval_episodes, episode_steps,
                    env.config.max_steps, benchmark_started, benchmark_rows,
                )
            if all(terminations.values()) or all(truncations.values()):
                break

        episode_summary = env.summary()
        episode_summary.update(env._delivery_summary())
        done_steps = np.asarray(
            [t.completed_step for t in env._tasks if t.completed_step is not None],
            dtype=np.int64,
        )
        curve = np.cumsum(np.bincount(done_steps, minlength=env.config.max_steps + 1))
        row = {
            "seed": episode_seed,
            "episode_steps": episode_steps,
            "episode_wall_seconds": time.perf_counter() - episode_started,
            "reset_wall_seconds": reset_seconds,
            "completed_by_step_every20": [int(v) for v in curve[::20]],
            "mean_episode_reward": total_reward / max(1, episode_steps),
            **{key: episode_summary[key] for key in summary_keys if key in episode_summary},
        }
        benchmark_rows.append(row)
        partial_path = args.output.with_name(args.output.name + ".episodes.partial.json")
        atomic_write_json(partial_path, {
            "status": "complete" if len(benchmark_rows) == eval_episodes else "running",
            "checkpoint": str(args.checkpoint),
            "episodes_completed": len(benchmark_rows),
            "episodes_requested": eval_episodes,
            "episodes_detail": benchmark_rows,
        })
        print(
            f"[eval {episode_index + 1:02d}/{eval_episodes}] seed={episode_seed} "
            f"completed={row.get('completed_tasks')} "
            f"elapsed={time.perf_counter() - benchmark_started:.0f}s",
            flush=True,
        )
        write_progress(
            args, episode_index + 1, eval_episodes, 0,
            env.config.max_steps, benchmark_started, benchmark_rows,
        )
        if capture_representative:
            representative_env = env
            representative_frames = frames
            representative_schedule = schedule_rows
            representative_summary = episode_summary

    assert representative_env is not None
    aggregate: dict[str, dict[str, float]] = {}
    aggregate_keys = ("mean_episode_reward", *summary_keys)
    for key in aggregate_keys:
        if any(key not in row for row in benchmark_rows):
            continue
        defined = [row[key] for row in benchmark_rows if row[key] is not None]
        if not defined:
            continue
        values = np.asarray([float(value) for value in defined])
        aggregate[key] = {
            "defined_episodes": len(defined),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    env = representative_env
    final_summary = representative_summary
    frames = representative_frames
    schedule = representative_schedule
    evaluation_wall_seconds = max(1e-9, time.perf_counter() - benchmark_started)
    total_env_steps = sum(int(row["episode_steps"]) for row in benchmark_rows)
    total_agent_steps = total_env_steps * int(env.config.num_satellites)
    benchmark = {
        "episodes": eval_episodes,
        "seed_start": args.seed,
        "seed_end": args.seed + eval_episodes - 1,
        "aggregate": aggregate,
        "episodes_detail": benchmark_rows,
        "runtime": {
            "evaluation_wall_seconds": evaluation_wall_seconds,
            "total_env_steps": total_env_steps,
            "total_agent_steps": total_agent_steps,
            "env_steps_per_second": total_env_steps / evaluation_wall_seconds,
            "agent_steps_per_second": total_agent_steps / evaluation_wall_seconds,
            "scope": "policy rollout excluding result serialization",
        },
    }
    created_at = time.time()
    payload = {
        "status": "complete",
        "created_at": created_at,
        "algorithm_id": algo,
        "checkpoint": str(args.checkpoint),
        "checkpoint_episode": metrics.get("episode"),
        "seed": args.seed,
        "env_config": asdict(env.config),
        "algorithm": metrics.get("algorithm") or {"name": algo},
        "training_args": metrics.get("args") or {},
        "final_summary": final_summary,
        "mean_episode_reward": aggregate["mean_episode_reward"]["mean"],
        "benchmark": benchmark,
        "tasks": task_payload(env),
        "ground_stations": [
            {
                "id": station.station_id,
                "name": station.name,
                "latitude": station.latitude_deg,
                "longitude": station.longitude_deg,
                "channels": station.channel_capacity,
                "rate_mb_per_step": station.rate_mb_per_step,
                "delivered_mb": round(float(station.delivered_mb), 3),
                "conflicts": station.conflict_count,
            }
            for station in env.ground_stations
        ],
        "satellite_specs": [
            {
                "id": sat.sat_id,
                "plane": sat.plane_id,
                "orbital_elements": asdict(sat.orbital_elements),
                "payload_mode": sat.payload_mode,
                "swath_width_km": sat.swath_width_km,
                "field_of_view_deg": sat.field_of_view_deg,
                "resolution_m": sat.resolution_m,
            }
            for sat in env.satellites
        ],
        "frames": frames,
        "schedule": schedule,
    }
    atomic_write_json(args.output, payload)
    schedule_path = args.output.with_name("schedule.csv")
    schedule_fields = (
        "decision_step",
        "satellite",
        "event",
        "task_id",
        "observation_start_step",
        "finish_step",
        "quality",
        "task_reward",
        "completion_bonus",
        "total_energy",
        "compressed_data_mb",
        "observers",
        "station_id",
        "station_name",
        "elevation_deg",
        "downlinked",
        "winner",
        "reason",
        "target_type",
        "strip_heading_deg",
        "strip_length_km",
        "strip_width_km",
        "marginal_coverage",
        "coverage_fraction",
        "coverage_threshold",
        "inside_area_km2",
        "outside_area_km2",
        "redundant_area_km2",
        "outside_penalty",
        "redundancy_penalty",
    )
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    with schedule_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=schedule_fields, extrasaction="ignore")
        writer.writeheader()
        for row in schedule:
            normalized = dict(row)
            if isinstance(normalized.get("observers"), list):
                normalized["observers"] = ",".join(
                    str(value) for value in normalized["observers"]
                )
            writer.writerow(normalized)
    summary_path = args.output.with_name("summary.json")
    atomic_write_json(
        summary_path,
        {
            "status": "complete",
            "created_at": created_at,
            "algorithm_id": algo,
            "checkpoint_episode": metrics.get("episode"),
            "seed": args.seed,
            "eval_episodes": eval_episodes,
            "final_summary": final_summary,
            "mean_episode_reward": payload["mean_episode_reward"],
            "benchmark": benchmark,
            "rollout": str(args.output),
            "schedule": str(schedule_path),
        },
    )
    print(summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
