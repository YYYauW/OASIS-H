#!/usr/bin/env python3
"""Summarize window-input ablation task-delivery rates from per-episode results.

Two rates are reported in percent: delivered / servable tasks and delivered /
observed tasks. Each method is evaluated once using the same held-out scenario and one training
seed. A sample standard deviation is not defined for a single observation.
Missing files, invalid counts and zero denominators remain missing.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from run_window_ablation_2h import EVALUATION_DIR, EVAL_EPISODES, SCALES, SEEDS, eval_complete, training_checkpoint

METHODS = ("full", "no_duration_correction", "no_opportunity_balance",
           "no_factor_messages", "no_factorized_critic", "no_learned_bids",
           "no_weak_mean_field")
RATES = ("delivered_over_servable_pct", "delivered_over_observed_pct")
PROVENANCE = ("training_stopped_episode", "selected_checkpoint_episode", "early_stop_reason")


def training_provenance(root, method, seed):
    path = training_checkpoint(root, method, seed)
    if not path.exists():
        return dict.fromkeys(PROVENANCE)
    import torch
    metrics = torch.load(path, map_location="cpu", weights_only=False)["metrics"]
    episode = int(metrics.get("episode", 0))
    if method == "full":
        return dict(training_stopped_episode=episode, selected_checkpoint_episode=episode,
                    early_stop_reason="pretrained_full_model")
    state = metrics.get("early_stopping") or {}
    return dict(training_stopped_episode=state.get("stopped_episode"),
                selected_checkpoint_episode=state.get("best_episode"),
                early_stop_reason=state.get("reason"))


def csv_write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def count(row, name):
    value = row.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} missing or not numeric")
    if not math.isfinite(value) or value < 0 or int(value) != value:
        raise ValueError(f"{name} is not a nonnegative integer")
    return int(value)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True,
                    help="run root containing the 512-satellite, 10000-task evaluation directory")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--scales", nargs="+", type=int, default=[512])
    ap.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    ap.add_argument("--steps", type=int, default=240)
    args = ap.parse_args()
    if (args.episodes != EVAL_EPISODES or args.steps != 240 or args.scales != [512]
            or args.seeds != list(SEEDS)):
        ap.error("expected 512 satellites, seed 701, one evaluation episode and 240 steps")

    episode_rows, seed_rows, summary_rows = [], [], []
    for method in args.methods:
        for scale in args.scales:
            group = []
            for seed in args.seeds:
                source = args.input_dir / EVALUATION_DIR / method / f"seed_{seed}" / f"n{scale}" / f"n{scale}.json"
                issues = []
                raw = []
                try:
                    payload = json.loads(source.read_text(encoding="utf-8"))
                    if not eval_complete(source, scale):
                        issues.append("evaluation incomplete or scenario does not match 512 satellites and 10000 tasks")
                    raw = payload["benchmark"]["episodes_detail"]
                    if not isinstance(raw, list):
                        raise ValueError("episodes_detail is not a list")
                except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    issues.append(f"missing or unreadable input: {exc}")
                    raw = []
                if len(raw) != args.episodes:
                    issues.append(f"expected {args.episodes} episodes, found {len(raw)}")
                seen = set()
                valid_rows = []
                for index, row in enumerate(raw, 1):
                    out = dict(method=method, training_seed=seed, scale=scale, scenario_tasks=SCALES[scale][1],
                               episode_index=index, episode_seed=row.get("seed") if isinstance(row, dict) else None,
                               episode_steps=row.get("episode_steps") if isinstance(row, dict) else None,
                               source=str(source), status="ok")
                    try:
                        if not isinstance(row, dict):
                            raise ValueError("episode row is not an object")
                        episode_seed = count(row, "seed")
                        if episode_seed in seen:
                            raise ValueError("duplicate episode seed")
                        seen.add(episode_seed)
                        if count(row, "episode_steps") != args.steps:
                            raise ValueError(f"episode does not have {args.steps} intervals")
                        srv = count(row, "delivery_servable_tasks")
                        obs = count(row, "observation_success_tasks")
                        delivered = count(row, "observation_and_downlink_success_tasks")
                        out.update(servable_tasks=srv, observed_tasks=obs, delivered_tasks=delivered,
                                   delivered_priority=row.get("delivered_priority"))
                        if delivered > obs or obs > srv:
                            raise ValueError("counts violate delivered <= observed <= servable")
                        out.update(
                                   delivered_over_servable_pct=100 * delivered / srv if srv else None,
                                   delivered_over_observed_pct=100 * delivered / obs if obs else None,
                                   observed_over_servable_pct=100 * obs / srv if srv else None)
                        if not srv or not obs:
                            out["status"] = "zero denominator"
                        valid_rows.append(out)
                    except ValueError as exc:
                        out["status"] = str(exc)
                        issues.append(f"episode {index}: {exc}")
                    episode_rows.append(out)
                undefined = sum(r["status"] == "zero denominator" for r in valid_rows)
                status = "incomplete" if issues else "complete_with_undefined_rate" if undefined else "complete"
                descriptions = issues + ([f"zero denominator in {undefined} episodes"] if undefined else [])
                seed_result = dict(method=method, scale=scale, scenario_tasks=SCALES[scale][1], training_seed=seed,
                                   source=str(source), episodes_found=len(raw),
                                   episodes_valid=len(valid_rows), status=status,
                                   issues="; ".join(descriptions))
                seed_result.update(training_provenance(args.input_dir, method, seed))
                for rate in RATES:
                    values = [r[rate] for r in valid_rows if r.get(rate) is not None]
                    seed_result[f"{rate}_defined_episodes"] = len(values)
                    seed_result[f"{rate}_mean"] = (statistics.mean(values)
                        if not issues and len(values) == args.episodes else None)
                seed_rows.append(seed_result)
                group.append(seed_result)
            summary = dict(method=method, scale=scale, scenario_tasks=SCALES[scale][1], expected_seeds=" ".join(map(str, args.seeds)),
                           expected_episodes_per_seed=args.episodes,
                           complete_seeds=sum(r["status"] == "complete" for r in group),
                           status="complete" if all(r["status"] == "complete" for r in group) else "incomplete")
            summary.update({key: group[0].get(key) for key in PROVENANCE})
            for rate in RATES:
                values = [r[f"{rate}_mean"] for r in group if r[f"{rate}_mean"] is not None]
                summary[f"{rate}_defined_seeds"] = len(values)
                summary[f"{rate}_mean"] = statistics.mean(values) if len(values) == len(args.seeds) else None
                summary[f"{rate}_sample_sd"] = statistics.stdev(values) if len(values) == len(args.seeds) and len(values) > 1 else None
            summary_rows.append(summary)
    episode_fields = ["method", "training_seed", "scale", "scenario_tasks", "episode_index", "episode_seed", "episode_steps", "servable_tasks", "observed_tasks", "delivered_tasks", "delivered_priority", *RATES, "observed_over_servable_pct", "status", "source"]
    seed_fields = ["method", "scale", "scenario_tasks", "training_seed", *PROVENANCE, "episodes_found", "episodes_valid", "status", "issues"] + [f"{rate}_{suffix}" for rate in RATES for suffix in ("defined_episodes", "mean")] + ["source"]
    summary_fields = ["method", "scale", "scenario_tasks", "expected_seeds", "expected_episodes_per_seed", *PROVENANCE, "complete_seeds", "status"] + [f"{rate}_{suffix}" for rate in RATES for suffix in ("defined_seeds", "mean", "sample_sd")]
    csv_write(args.output_dir / "delivery_episodes.csv", episode_rows, episode_fields)
    csv_write(args.output_dir / "delivery_seed_means.csv", seed_rows, seed_fields)
    csv_write(args.output_dir / "delivery_summary.csv", summary_rows, summary_fields)
    print(f"Wrote {len(episode_rows)} episode rows, {len(seed_rows)} seed rows, and {len(summary_rows)} summary rows to {args.output_dir}")


if __name__ == "__main__":
    main()
