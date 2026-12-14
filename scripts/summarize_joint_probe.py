"""Summarize manifest-scoped frozen-policy joint-task probes (stdlib only).

Only ``jobs/<manifest job id>/episode_NNN.json`` is read. Old job directories,
extra episodes, incomplete writes, and records from another manifest/checkpoint
are never silently pooled. Missing/undefined rates remain blank, never zero.

CSV statistics have explicit levels: evaluation episodes within one training
seed, then independent training-seed means. Paired effects are Full minus probe:
positive means Full is numerically larger, NOT necessarily better (e.g. costs).
No significance test, confidence claim, or causal conclusion is automated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


JOB_FIELDS = (
    "id", "satellites", "tasks", "demand_ratio", "support_ratio",
    "training_seed", "probe",
)
CELL_FIELDS = ("satellites", "tasks", "demand_ratio", "support_ratio", "probe")
PAIR_FIELDS = ("satellites", "tasks", "demand_ratio", "support_ratio", "training_seed", "episode_index")
REQUIRED_FINGERPRINTS = ("physical", "task_labels", "support_ids")
POSITIVE_DELTA = "Full minus probe; positive means Full is larger; desirability depends on metric"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def finite(value: Any) -> bool:
    return is_number(value) and math.isfinite(value)


def stats(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def atomic_json(path: Path, data: Any) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_csv(path: Path, rows: list[dict[str, Any]], leading: tuple[str, ...]) -> None:
    fields = list(leading)
    fields.extend(sorted({key for row in rows for key in row} - set(fields)))
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def validate_job(job: Any) -> dict[str, Any]:
    if not isinstance(job, dict) or any(field not in job for field in JOB_FIELDS):
        raise ValueError(f"Every manifest job must contain {JOB_FIELDS!r}")
    if not isinstance(job["id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", job["id"]):
        raise ValueError(f"Unsafe or unsupported job id: {job.get('id')!r}")
    for field in ("satellites", "tasks", "training_seed"):
        value = job[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < (1 if field != "training_seed" else 0):
            raise ValueError(f"Invalid {field} in job {job['id']}")
    for field in ("demand_ratio", "support_ratio"):
        value = job[field]
        if field == "demand_ratio" and value == "original":
            continue
        if not finite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {field} in job {job['id']}: expected [0,1]")
    if not isinstance(job["probe"], str) or not job["probe"]:
        raise ValueError(f"Invalid probe in job {job['id']}")
    return dict(job)


def record_metrics(record: dict[str, Any]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for section in ("summary", "diagnostics"):
        values = record.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"Missing or non-object {section}")
        for name, value in values.items():
            if value is None:
                result[f"{section}.{name}"] = None
            elif is_number(value):
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {section}.{name}")
                result[f"{section}.{name}"] = value
            # Nested config/scenario/text metadata are not observations to average.
    wall_seconds = record.get("wall_seconds")
    if not finite(wall_seconds) or wall_seconds < 0:
        raise ValueError("Missing, negative, or non-finite wall_seconds")
    result["wall_seconds"] = wall_seconds
    return result


def expected_checkpoint(manifest: dict[str, Any], seed: int) -> str:
    checkpoints = manifest.get("checkpoints")
    item = checkpoints.get(str(seed)) if isinstance(checkpoints, dict) else None
    digest = item.get("sha256") if isinstance(item, dict) else None
    if not isinstance(digest, str) or not digest:
        raise ValueError(f"Manifest lacks checkpoints[{str(seed)!r}].sha256")
    return digest.lower()


def validate_record(
    record: Any, job: dict[str, Any], episode_index: int, manifest: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(record, dict) or record.get("status") != "complete":
        raise ValueError("Record is not status=complete")
    actual_job = record.get("job")
    if not isinstance(actual_job, dict) or any(actual_job.get(key) != job[key] for key in JOB_FIELDS):
        raise ValueError("Record job metadata differs from manifest")
    if record.get("episode_index") != episode_index:
        raise ValueError("episode_index differs from filename/manifest position")
    if record.get("manifest_digest") != manifest["manifest_digest"]:
        raise ValueError("Record manifest_digest differs from active manifest")
    checkpoint_digest = record.get("checkpoint_sha256")
    if not isinstance(checkpoint_digest, str) or checkpoint_digest.lower() != expected_checkpoint(manifest, job["training_seed"]):
        raise ValueError("Checkpoint SHA-256 differs from manifest")
    for field in ("seed", "assignment_seed"):
        if not isinstance(record.get(field), int) or isinstance(record[field], bool):
            raise ValueError(f"Missing/non-integer {field}")
        manifest_key = "eval_seed" if field == "seed" else "assignment_seed"
        if record[field] != manifest[manifest_key] + episode_index:
            raise ValueError(f"{field} differs from manifest base seed + episode_index")
    fingerprints = record.get("fingerprints")
    if not isinstance(fingerprints, dict):
        raise ValueError("Missing fingerprints")
    for key in REQUIRED_FINGERPRINTS:
        if not isinstance(fingerprints.get(key), str) or not fingerprints[key]:
            raise ValueError(f"Missing fingerprint {key}")
    metrics = record_metrics(record)
    diagnostics = record["diagnostics"]
    for section, names in (
        ("summary", ("total_priority_completed", "completed_tasks")),
        ("diagnostics", ("joint_requested", "single_requested", "joint_completed", "single_completed", "capability_violation_count")),
    ):
        for name in names:
            value = record[section].get(name)
            if not finite(value) or value < 0:
                raise ValueError(f"Missing/non-finite/negative required metric {section}.{name}")
            if name != "total_priority_completed" and int(value) != value:
                raise ValueError(f"Required count {section}.{name} must be integral")
    if diagnostics["joint_requested"] + diagnostics["single_requested"] != job["tasks"]:
        raise ValueError("Joint plus single requested count differs from manifest tasks")
    if job["demand_ratio"] == 0 and diagnostics["joint_requested"] != 0:
        raise ValueError("Zero joint-demand condition contains joint requests")
    if job["support_ratio"] == 0 and diagnostics["joint_completed"] != 0:
        raise ValueError("Zero joint capability cannot complete joint requests")
    # Rates with an empty denominator are undefined. Refuse accidental zero-fill.
    for kind in ("joint", "single"):
        requested = diagnostics.get(f"{kind}_requested")
        completed = diagnostics.get(f"{kind}_completed")
        rate = diagnostics.get(f"{kind}_completion_rate")
        if completed > requested:
            raise ValueError(f"{kind}_completed exceeds requested count")
        if f"{kind}_completion_rate" not in diagnostics:
            raise ValueError(f"Missing {kind}_completion_rate")
        if requested == 0 and rate is not None:
            raise ValueError(f"{kind}_completion_rate must be null when requested=0")
        if finite(requested) and requested > 0 and finite(completed):
            if not finite(rate) or not math.isclose(rate, completed / requested, rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError(f"{kind}_completion_rate disagrees with counts")
    flat: dict[str, Any] = {key: job[key] for key in JOB_FIELDS}
    flat["job_id"] = flat.pop("id")
    flat.update({key: record[key] for key in ("episode_index", "seed", "assignment_seed", "checkpoint_sha256", "manifest_digest")})
    flat.update({f"fingerprint.{key}": value for key, value in fingerprints.items() if isinstance(value, (str, int, float))})
    flat.update(metrics)
    return {"job": job, "record": record, "metrics": metrics, "flat": flat}


def grouped_rows(
    jobs: list[dict[str, Any]], accepted: dict[str, list[dict[str, Any]]], episodes: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cells: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        cells[tuple(job[key] for key in CELL_FIELDS)].append(job)
    for key, cell_jobs in sorted(cells.items(), key=lambda item: repr(item[0])):
        common = dict(zip(CELL_FIELDS, key))
        metric_names = sorted({name for job in cell_jobs for item in accepted[job["id"]] for name in item["metrics"]})
        for metric in metric_names:
            complete_seed_means: list[float] = []
            included_seed_ids: list[int] = []
            for job in cell_jobs:
                items = accepted[job["id"]]
                values = [item["metrics"][metric] for item in items if finite(item["metrics"].get(metric))]
                mean, sd = stats(values)
                complete = len(items) == episodes
                rows.append({
                    **common, "level": "within_training_seed_episodes", "training_seed": job["training_seed"],
                    "job_id": job["id"], "metric": metric, "mean": mean, "sample_sd": sd,
                    "n_units": len(values), "unit": "evaluation_episode", "expected_episodes": episodes,
                    "valid_complete_records": len(items), "null_or_absent_values": len(items) - len(values),
                    "complete_job": complete,
                })
                if complete and len(values) == episodes:
                    complete_seed_means.append(mean)
                    included_seed_ids.append(job["training_seed"])
            mean, sd = stats(complete_seed_means)
            rows.append({
                **common, "level": "across_complete_training_seed_means", "training_seed": "",
                "metric": metric, "mean": mean, "sample_sd": sd, "n_units": len(complete_seed_means),
                "unit": "independent_training_seed_mean", "seed_ids": ",".join(map(str, included_seed_ids)),
                "expected_training_seeds": len(cell_jobs),
                "complete_seed_set_for_metric": len(complete_seed_means) == len(cell_jobs),
                "note": "Only complete seed jobs with finite values for every episode enter this aggregate; undefined rates remain absent.",
            })
    return rows


def paired_rows(
    items: list[dict[str, Any]], jobs: list[dict[str, Any]], episodes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    baseline: dict[tuple[Any, ...], dict[str, Any]] = {}
    probes: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for item in items:
        if item["job"]["probe"].lower() == "full":
            key = tuple(item["flat"][field] for field in PAIR_FIELDS)
            if key in baseline:
                raise ValueError("Duplicate Full pairing key; manifest jobs are ambiguous")
            baseline[key] = item
        else:
            probes.append(item)
    rows: list[dict[str, Any]] = []
    metric_pairs: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    matched_per_job: Counter[str] = Counter()
    pair_group_fields = ("satellites", "tasks", "demand_ratio", "support_ratio", "probe", "training_seed", "metric")
    for probe in probes:
        key = tuple(probe["flat"][field] for field in PAIR_FIELDS)
        full = baseline.get(key)
        if full is None:
            counts["missing_full_episode"] += 1
            continue
        reasons = []
        for name in REQUIRED_FINGERPRINTS:
            if full["record"]["fingerprints"][name] != probe["record"]["fingerprints"][name]:
                reasons.append(f"fingerprint.{name}")
        for name in ("seed", "assignment_seed"):
            if full["record"][name] != probe["record"][name]:
                reasons.append(name)
        full_rng = full["record"]["fingerprints"].get("rng_at_reset")
        probe_rng = probe["record"]["fingerprints"].get("rng_at_reset")
        if full_rng != probe_rng:
            reasons.append("fingerprint.rng_at_reset")
        if reasons:
            counts["incompatible_pair"] += 1
            issues.append({"full_job_id": full["job"]["id"], "probe_job_id": probe["job"]["id"], "episode_index": probe["record"]["episode_index"], "mismatched_fields": reasons})
            continue
        counts["matched_episode_pairs"] += 1
        matched_per_job[probe["job"]["id"]] += 1
        for metric in sorted(full["metrics"].keys() | probe["metrics"].keys()):
            full_value = full["metrics"].get(metric)
            probe_value = probe["metrics"].get(metric)
            available = finite(full_value) and finite(probe_value)
            row = {
                **{name: probe["flat"][name] for name in PAIR_FIELDS},
                "probe": probe["job"]["probe"], "level": "paired_episode", "metric": metric,
                "full_job_id": full["job"]["id"], "probe_job_id": probe["job"]["id"],
                "seed": probe["record"]["seed"], "assignment_seed": probe["record"]["assignment_seed"],
                "full_value": full_value, "probe_value": probe_value,
                "delta_full_minus_probe": full_value - probe_value if available else None,
                "n_units": int(available), "unit": "matched_evaluation_episode",
                "fingerprints_match": True, "value_status": "available" if available else "undefined_or_absent",
                "positive_delta_means": POSITIVE_DELTA,
            }
            rows.append(row)
            metric_pairs[tuple(row[name] for name in pair_group_fields)].append(row)
    seed_aggregates: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for key, pairs in sorted(metric_pairs.items(), key=lambda item: repr(item[0])):
        common = dict(zip(pair_group_fields, key))
        values = [pair["delta_full_minus_probe"] for pair in pairs if finite(pair["delta_full_minus_probe"])]
        mean, sd = stats(values)
        complete = len(pairs) == episodes and len(values) == episodes
        row = {
            **common, "level": "within_training_seed_paired_mean", "delta_full_minus_probe": mean,
            "delta_sample_sd": sd, "n_units": len(values), "unit": "matched_evaluation_episode",
            "matched_episodes": len(pairs), "expected_episodes": episodes, "complete_pair_for_metric": complete,
            "full_value": stats([p["full_value"] for p in pairs if finite(p["delta_full_minus_probe"])])[0],
            "probe_value": stats([p["probe_value"] for p in pairs if finite(p["delta_full_minus_probe"])])[0],
            "positive_delta_means": POSITIVE_DELTA,
        }
        rows.append(row)
        cell_key = tuple(common[name] for name in pair_group_fields if name != "training_seed")
        seed_aggregates[cell_key].append(row)
    aggregate_fields = tuple(field for field in pair_group_fields if field != "training_seed")
    for key, seed_rows in sorted(seed_aggregates.items(), key=lambda item: repr(item[0])):
        common = dict(zip(aggregate_fields, key))
        eligible = [row for row in seed_rows if row["complete_pair_for_metric"]]
        mean, sd = stats([row["delta_full_minus_probe"] for row in eligible])
        expected_seeds = {job["training_seed"] for job in jobs if all(job[field] == common[field] for field in CELL_FIELDS)}
        rows.append({
            **common, "level": "across_complete_training_seed_paired_means", "training_seed": "",
            "delta_full_minus_probe": mean, "delta_sample_sd": sd, "n_units": len(eligible),
            "unit": "independent_training_seed_paired_mean", "expected_training_seeds": len(expected_seeds),
            "seed_ids": ",".join(str(row["training_seed"]) for row in eligible),
            "complete_seed_set_for_metric": len(eligible) == len(expected_seeds),
            "positive_delta_means": POSITIVE_DELTA,
        })
    counts["complete_paired_probe_jobs"] = sum(count == episodes for count in matched_per_job.values())
    return rows, issues, dict(counts)


def zero_demand_controls(items: list[dict[str, Any]]) -> dict[str, Any]:
    """At q=0, eligibility must not change trajectories across support ratios."""
    fields = ("satellites", "tasks", "training_seed", "episode_index", "probe")
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        if item["job"]["demand_ratio"] == 0:
            groups[tuple(item["flat"][key] for key in fields)].append(item)
    issues: list[dict[str, Any]] = []
    comparisons = 0
    comparable_groups = 0
    for key, group in sorted(groups.items(), key=lambda pair: repr(pair[0])):
        if len(group) < 2:
            continue
        comparable_groups += 1
        # Use c=1 as reference when available, otherwise the largest observed c.
        ordered = sorted(group, key=lambda item: item["job"]["support_ratio"], reverse=True)
        reference = ordered[0]
        for item in ordered[1:]:
            comparisons += 1
            mismatches: list[str] = []
            for fingerprint in ("physical", "rng_at_reset", "task_labels"):
                a = reference["record"]["fingerprints"].get(fingerprint)
                b = item["record"]["fingerprints"].get(fingerprint)
                if not a or not b or a != b:
                    mismatches.append(f"fingerprint.{fingerprint}")
            action_a = reference["record"].get("action_sha256")
            action_b = item["record"].get("action_sha256")
            if not isinstance(action_a, str) or not action_a or action_a != action_b:
                mismatches.append("action_sha256")
            numeric_keys = {name for name in reference["metrics"].keys() | item["metrics"].keys() if name.startswith("summary.")}
            for name in sorted(numeric_keys):
                if name not in reference["metrics"] or name not in item["metrics"] or reference["metrics"][name] != item["metrics"][name]:
                    mismatches.append(name)
            if mismatches:
                issues.append({
                    **dict(zip(fields, key)), "reference_job_id": reference["job"]["id"],
                    "other_job_id": item["job"]["id"],
                    "reference_support_ratio": reference["job"]["support_ratio"],
                    "other_support_ratio": item["job"]["support_ratio"],
                    "mismatched_fields": mismatches,
                })
    return {
        "status": "needs_review" if issues else "passed" if comparisons else "not_tested",
        "compared_groups": comparable_groups, "compared_support_pairs": comparisons,
        "issues": issues,
        "scope": "q=0; same N/tasks/training seed/episode/probe across support ratios; exact numeric summary and action hash, physical/task labels/reset RNG equality; runtime excluded",
        "note": "Only available valid complete records are compared; not_tested means fewer than two support ratios, not a pass. Global coverage separately detects missing episodes.",
    }


def summarize(output_root: Path) -> dict[str, Any]:
    root = output_root.resolve()
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("manifest_digest"), str) or not manifest["manifest_digest"]:
        raise ValueError("Manifest must contain a nonempty manifest_digest")
    core = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    computed_digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    if computed_digest != manifest["manifest_digest"]:
        raise ValueError("Manifest digest does not match canonical JSON of its content")
    for field in ("eval_seed", "assignment_seed"):
        if not isinstance(manifest.get(field), int) or isinstance(manifest[field], bool) or manifest[field] < 0:
            raise ValueError(f"Manifest {field} must be a nonnegative integer")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes <= 0:
        raise ValueError("Manifest episodes must be a positive integer")
    raw_jobs = manifest.get("jobs")
    if isinstance(raw_jobs, dict):
        raw_jobs = [{**value, "id": key} for key, value in raw_jobs.items()]
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError("Manifest jobs must be a nonempty list or mapping")
    jobs = [validate_job(job) for job in raw_jobs]
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate job ids in manifest")
    semantic_keys = [tuple(job[field] for field in CELL_FIELDS) + (job["training_seed"],) for job in jobs]
    if len(set(semantic_keys)) != len(semantic_keys):
        raise ValueError("Duplicate experimental condition/seed/probe jobs in manifest")
    for job in jobs:
        expected_checkpoint(manifest, job["training_seed"])
    accepted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    inventory, missing, invalid = [], [], []
    items = []
    for job in jobs:
        directory = (root / "jobs" / job["id"]).resolve()
        if not directory.is_relative_to(root):
            raise ValueError(f"Job path escapes output root: {job['id']}")
        job_missing, job_invalid = 0, 0
        for episode_index in range(episodes):
            path = directory / f"episode_{episode_index:03d}.json"
            descriptor = {"job_id": job["id"], "episode_index": episode_index, "path": str(path)}
            if not path.is_file():
                missing.append(descriptor)
                job_missing += 1
                continue
            try:
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Episode file resolves outside output root")
                item = validate_record(read_json(path), job, episode_index, manifest)
            except (OSError, ValueError, TypeError, KeyError) as error:
                invalid.append({**descriptor, "reason": str(error)})
                job_invalid += 1
                continue
            accepted[job["id"]].append(item)
            items.append(item)
        inventory.append({
            **{key: job[key] for key in JOB_FIELDS}, "expected_episodes": episodes,
            "valid_complete_episodes": len(accepted[job["id"]]), "missing_episodes": job_missing,
            "invalid_episodes": job_invalid, "directory_missing": not directory.is_dir(),
            "complete": len(accepted[job["id"]]) == episodes,
        })
    grouped = grouped_rows(jobs, accepted, episodes)
    pairs, pairing_issues, pairing_counts = paired_rows(items, jobs, episodes)
    negative_controls = zero_demand_controls(items)
    expected = len(jobs) * episodes
    all_episodes_complete = len(items) == expected
    violations = sum(float(item["metrics"]["diagnostics.capability_violation_count"]) for item in items)
    needs_review = bool(pairing_issues or pairing_counts.get("missing_full_episode") or violations or negative_controls["issues"])
    status = "complete" if all_episodes_complete and not needs_review else "needs_review" if all_episodes_complete else "incomplete"
    paths = {name: str(root / name) for name in ("summary.json", "episodes.csv", "grouped.csv", "paired_deltas.csv")}
    notes = [
        "Only manifest-listed job IDs and expected episode indices were read; other directories/files were ignored.",
        "Manifest digest is verified from canonical JSON (sorted keys, compact separators, UTF-8, ensure_ascii=False), excluding its digest field.",
        "Within-seed sample SD describes evaluation episodes; across-seed SD describes independent training-seed means.",
        "Across-seed aggregates exclude incomplete seed jobs and metrics with null/absent episode values.",
        "Undefined rates remain null/blank; positive paired differences mean Full is larger, not automatically better.",
        "Runtime interventions on frozen models are not retrained ablations. No significance or causal claim is generated.",
        "Completion means artifact coverage and stated validation only, not independent physical-feasibility certification.",
    ]
    report = {
        "status": status, "all_expected_episodes_complete": all_episodes_complete,
        "manifest_path": str(manifest_path), "manifest_digest": manifest["manifest_digest"],
        "manifest_file_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "expected_jobs": len(jobs), "complete_jobs": sum(row["complete"] for row in inventory),
        "expected_episodes": expected, "valid_complete_episodes": len(items),
        "missing_episode_count": len(missing), "invalid_episode_count": len(invalid),
        "missing_job_ids": [row["id"] for row in inventory if row["directory_missing"]],
        "training_seed_ids": sorted({job["training_seed"] for job in jobs}),
        "pairing": {**pairing_counts, "issues": pairing_issues, "required_matching_fingerprints": list(REQUIRED_FINGERPRINTS)},
        "zero_demand_negative_controls": negative_controls,
        "capability_violation_count_sum": violations,
        "warnings": ["Nonzero capability violations are recorded; inspect before scientific reporting."] if violations else [],
        "jobs": inventory, "missing": missing, "invalid": invalid,
        "outputs": paths, "interpretation_notes": notes,
    }
    atomic_csv(root / "episodes.csv", [item["flat"] for item in items], ("job_id", *CELL_FIELDS, "training_seed", "episode_index", "seed"))
    atomic_csv(root / "grouped.csv", grouped, ("level", *CELL_FIELDS, "training_seed", "metric", "mean", "sample_sd", "n_units", "unit"))
    atomic_csv(root / "paired_deltas.csv", pairs, ("level", *CELL_FIELDS, "training_seed", "episode_index", "metric", "full_value", "probe_value", "delta_full_minus_probe", "delta_sample_sd", "n_units", "unit"))
    # Publish the completion record last, after every CSV has been replaced.
    atomic_json(root / "summary.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true", help="Exit nonzero unless summary status is complete.")
    args = parser.parse_args()
    try:
        report = summarize(args.output_root)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"Summarization failed: {error}\n")
    print(f"status: {report['status']}")
    print(f"episodes: {report['valid_complete_episodes']}/{report['expected_episodes']}; jobs: {report['complete_jobs']}/{report['expected_jobs']}")
    for name, path in report["outputs"].items():
        print(f"{name}: {path}")
    return 1 if args.require_complete and report["status"] != "complete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
