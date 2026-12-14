"""Frozen-checkpoint joint-demand x satellite-eligibility evaluation.

Only new outputs are written. The original catalog is read unchanged; labels are
applied to newly initialized TaskState objects by the evaluation-only subclass.
Run --help. This file deliberately imports torch only for bridge/run, not planning.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALES = {128: (8, 6144), 256: (8, 12288), 512: (16, 24576), 1024: (32, 49152)}
PROBES = ("full", "factor_off", "weak_off", "bids_off", "neighbors_off", "reservations_off")
PROTOCOL_VERSION = 1


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def stable_rank(seed, namespace, value):
    return hashlib.sha256(f"{seed}:{namespace}:{value}".encode()).digest()


def make_labels(task_count, ratio, assignment_seed):
    """Exact nested prefixes at every paper scale, no environment RNG draws.

    A repeating, shuffled 12-item design has two sequential tasks per simultaneous
    task, and equal counts of 2/3/4/5 observers. Every chosen task has one immutable
    latent type and requirement as q increases. Original catalog is a separate case.
    """
    if ratio == "original":
        return None
    ratio = float(ratio)
    if not 0 <= ratio <= 1:
        raise ValueError("demand ratio must be between 0 and 1")
    labels = {i: ("single", 1) for i in range(task_count)}
    start = 0
    boundaries = [x for x in (6144, 12288, 24576, 49152) if x < task_count] + [task_count]
    pattern = [(mode, k) for k in range(2, 6) for mode in ("sequential", "sequential", "simultaneous")]
    for stop in boundaries:
        ranked = sorted(range(start, stop), key=lambda i: stable_rank(assignment_seed, "task", i))
        selected = int(math.floor((stop - start) * ratio + 0.5))
        cycle = sorted(range(12), key=lambda i: stable_rank(assignment_seed, f"type:{start}", i))
        for rank, task_id in enumerate(ranked[:selected]):
            labels[task_id] = pattern[cycle[rank % 12]]
        start = stop
    return labels


def comma_list(value, cast):
    return list(dict.fromkeys(cast(x.strip()) for x in value.split(",") if x.strip()))


def ratio_value(text):
    if text == "original":
        return text
    value = float(text)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("ratios must be in [0,1], or 'original' for demand")
    return value


def ratio_tag(value):
    return "original" if value == "original" else format(float(value), ".8g").replace(".", "p")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preflight", "bridge", "run"))
    p.add_argument("--preset", choices=("smoke", "grid", "mechanisms"), default="smoke")
    p.add_argument("--run-root", type=Path, default=ROOT / "runs/thousand_paper_suite")
    p.add_argument("--scenario-root", type=Path, default=ROOT / "runs/thousand_paper_shared/scenario")
    p.add_argument("--catalog", type=Path)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--scales", help="comma separated subset of 128,256,512,1024")
    p.add_argument("--demand-ratios", help="comma separated fractions; also accepts original")
    p.add_argument("--support-ratios", help="comma separated fractions")
    p.add_argument("--seeds", default="701,702", help="original training checkpoint seeds")
    p.add_argument("--probes", help="comma separated: " + ",".join(PROBES))
    p.add_argument("--episodes", type=int)
    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--assignment-seed", type=int, default=20260919)
    p.add_argument("--eval-seed", type=int, default=917001, help="held-out episode seed start, shared by both checkpoints")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--trust-checkpoints", action="store_true", help="allow loading YOUR trusted PyTorch checkpoints (pickle)")
    return p


def options(args):
    defaults = {
        "smoke": ("128", "0,1", "0,1", "full", 1),
        "grid": ("128,256,512,1024", "0,0.25,0.5,0.75,1", "0,0.25,0.5,0.75,1", "full", 10),
        "mechanisms": ("512,1024", "0,0.5,1", "0.25,0.5,1", ",".join(PROBES), 10),
    }[args.preset]
    scales = comma_list(args.scales or defaults[0], int)
    q = comma_list(args.demand_ratios or defaults[1], ratio_value)
    c = comma_list(args.support_ratios or defaults[2], float)
    seeds = comma_list(args.seeds, int)
    probes = comma_list(args.probes or defaults[3], str)
    episodes = args.episodes if args.episodes is not None else defaults[4]
    if not scales or any(n not in SCALES for n in scales):
        raise ValueError("Use paper scales 128,256,512,1024")
    if not q or not c or any(not math.isfinite(x) or not 0 <= x <= 1 for x in c):
        raise ValueError("Ratios must be nonempty and support ratios in [0,1]")
    if not seeds or any(s < 0 for s in seeds) or not probes or set(probes) - set(PROBES):
        raise ValueError("Invalid seeds or probes")
    if episodes < 1 or args.max_steps < 1 or args.torch_threads < 1:
        raise ValueError("Episodes/steps/threads must be positive")
    if args.eval_seed < 0 or args.assignment_seed < 0:
        raise ValueError("Seeds must be nonnegative")
    return scales, q, c, seeds, probes, episodes


def create_manifest(args):
    scales, qs, cs, seeds, probes, episodes = options(args)
    run_root, scenario = args.run_root.resolve(), args.scenario_root.resolve()
    catalog = (args.catalog or run_root / "catalogs/thousand_test_requests.csv").resolve()
    checkpoints = {str(seed): run_root / f"training/full/seed_{seed}/checkpoints/latest.pt" for seed in seeds}
    caches = {str(n): scenario / f"kepler_n{n}.npz" for n in scales}
    source_paths = ["scripts/run_joint_probe.py", "scripts/joint_probe_env.py", "scripts/summarize_joint_probe.py",
                    "scripts/evaluate_marl.py", "scripts/evaluate_policy.py", "scripts/marl_common.py"]
    source_paths += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "src/sat_marl_env").rglob("*.py"))]
    required = [catalog, *checkpoints.values(), *caches.values(), *(ROOT / p for p in source_paths)]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing files (nothing started):\n" + "\n".join(missing))
    with catalog.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < max(SCALES[n][1] for n in scales):
        raise ValueError("Original catalog has too few tasks")
    if any(r.get("target_type", "point") != "point" for r in rows[:max(SCALES[n][1] for n in scales)]):
        raise ValueError("This point-request protocol does not redefine area/coverage tasks")
    fields = {"latitude_deg", "longitude_deg", "priority", "release_step", "deadline_step", "cooperation_mode", "required_observers"}
    if not fields.issubset(rows[0]):
        raise ValueError("Catalog schema is not the paper point-request catalog")
    paths_with_hash = lambda items: {key: {"path": str(path), "sha256": file_digest(path)} for key, path in items.items()}
    jobs = []
    for n in scales:
        planes, tasks = SCALES[n]
        for q in qs:
            for c in cs:
                for seed in seeds:
                    for probe in probes:
                        jid = f"n{n}_q{ratio_tag(q)}_c{ratio_tag(c)}_seed{seed}_{probe}"
                        jobs.append(dict(id=jid, satellites=n, planes=planes, tasks=tasks, demand_ratio=q,
                                         support_ratio=c, training_seed=seed, probe=probe))
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Ratio labels collide at 8 significant digits; use more widely separated ratios")
    manifest = {
        "protocol_version": PROTOCOL_VERSION, "preset": args.preset,
        "protocol": "Frozen original Full weights; point-task demand labels and per-satellite joint eligibility only",
        "task_label_protocol": "Original catalog initialized first; alter only cooperation_mode and required_observers afterwards. Nested task prefixes; sequential:simultaneous 2:1 and observers 2..5 balanced in cycles of 12.",
        "eligibility_protocol": "Exact rounded count; nested stratified rank by orbital plane and payload; filter before Top-K; no message gating",
        "randomness_protocol": "Assignment seed + episode index, shared across scales/checkpoints/probes. Original environment RNG stream is not consumed by assignment. q/c changes can change subsequent trajectory RNG call counts.",
        "checkpoints": paths_with_hash(checkpoints), "caches": paths_with_hash(caches),
        "catalog": {"path": str(catalog), "sha256": file_digest(catalog), "rows": len(rows)},
        "source_sha256": {p: file_digest(ROOT / p) for p in source_paths},
        "episodes": episodes, "max_steps": args.max_steps, "assignment_seed": args.assignment_seed,
        "eval_seed": args.eval_seed, "device_requested": args.device, "torch_threads": args.torch_threads,
        "jobs": jobs,
    }
    manifest["manifest_digest"] = digest(manifest)
    return manifest


def store_manifest(output, manifest):
    output = output.resolve()
    old = output / "manifest.json"
    if old.exists():
        previous = json.loads(old.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Output root belongs to a different protocol/source/checkpoint. Use a NEW output root; no results overwritten.")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output root is nonempty without this protocol manifest; choose a new directory")
        atomic_json(old, manifest)


def runtime(args):
    if not args.trust_checkpoints:
        raise ValueError("Loading PyTorch files can execute pickle code. Only for YOUR trusted original checkpoints, add --trust-checkpoints.")
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import numpy as np
    import torch
    from evaluate_marl import build_policy
    from evaluate_policy import config_from_checkpoint
    from sat_marl_env import SatTaskingEnv
    from marl_common import resolve_device
    from joint_probe_env import create_probe_env_class
    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    return np, torch, build_policy, config_from_checkpoint, SatTaskingEnv, create_probe_env_class(SatTaskingEnv, np), device


def env_config(metrics, job, manifest, seed, config_from_checkpoint):
    ns = argparse.Namespace(satellites=job["satellites"], tasks=job["tasks"], planes=job["planes"],
                            max_steps=manifest["max_steps"], candidate_k=None, neighbor_k=None, seed=seed,
                            ephemeris_cache=Path(manifest["caches"][str(job["satellites"])]["path"]),
                            task_catalog=Path(manifest["catalog"]["path"]), eval_task_layout="catalog")
    return config_from_checkpoint(metrics, ns)


def numeric_summary(env):
    return {k: v for k, v in env.summary().items() if isinstance(v, (int, float, bool))}


def initial_fingerprints(env):
    tasks = []
    for task in env.tasks:
        row = asdict(task)
        row.pop("cooperation_mode")
        row.pop("required_observers")
        tasks.append(row)
    physical = {"tasks": tasks, "satellites": [asdict(s) for s in env.satellites],
                "stations": [asdict(s) for s in env.ground_stations]}
    return {"physical": digest(physical),
            "task_labels": digest([(t.task_id, t.cooperation_mode, t.required_observers) for t in env.tasks]),
            "support_ids": digest(sorted(env.supported_ids)),
            "rng_at_reset": digest(env._rng.bit_generator.state)}


def action_index(value):
    return int(value["action"]) if isinstance(value, dict) else int(value)


def validate_checkpoint(checkpoint):
    metrics = checkpoint.get("metrics") or {}
    training = metrics.get("args") or {}
    if checkpoint.get("algorithm_id") != "oasis_hierarchical_coalition_graph":
        raise ValueError("This protocol requires the original Full hierarchical checkpoint")
    for name in ("graph_factor_messages", "weak_mean_field", "learned_resource_bids"):
        if training.get(name) is not True:
            raise ValueError(f"Full checkpoint must have {name}=True; refusing an ablation/missing-metadata checkpoint")
    if training.get("neighbor_k") != 6 or training.get("candidate_k") != 24:
        raise ValueError("Expected the paper model with neighbor_k=6 and candidate_k=24")
    if not (metrics.get("env_config") or {}).get("coalition_reservations"):
        raise ValueError("Expected original Full reservation setting enabled")
    if int(metrics.get("episode", -1)) < 300:
        raise ValueError("Expected a completed original checkpoint (at least 300 training episodes)")


def build_probe_policy(checkpoint, metrics, observations, device, build_policy, probe):
    if probe != "neighbors_off":
        return build_policy(checkpoint, metrics, observations, device)
    import evaluate_marl
    original = evaluate_marl.flatten_hierarchical_coalition_all
    sample = next(iter(observations.values()))
    first = sample["self"].size
    stop = first + sample["neighbors"].size + sample["neighbor_action_mean"].size

    def flatten_with_local_channels_masked(current):
        agents, local, global_state, masks = original(current)
        local = local.copy()
        local[:, first:stop] = 0.0
        return agents, local, global_state, masks

    # build_policy captures this function in its closure. Restore the module
    # immediately; no shared environment arrays or weak-group inputs are changed.
    evaluate_marl.flatten_hierarchical_coalition_all = flatten_with_local_channels_masked
    try:
        return build_policy(checkpoint, metrics, observations, device)
    finally:
        evaluate_marl.flatten_hierarchical_coalition_all = original


def run_episode(job, index, manifest, checkpoint, rt, output):
    np, torch, build_policy, make_config, _, ProbeEnv, device = rt
    seed = manifest["eval_seed"] + index
    assignment_seed = manifest["assignment_seed"] + index
    metrics = copy.deepcopy(checkpoint.get("metrics") or {})
    effective = copy.deepcopy(metrics)
    flags = effective.setdefault("args", {})
    if job["probe"] == "factor_off":
        flags["graph_factor_messages"] = False
    elif job["probe"] == "weak_off":
        flags["weak_mean_field"] = False
    elif job["probe"] == "bids_off":
        flags["learned_resource_bids"] = False
    config = env_config(metrics, job, manifest, seed, make_config)
    if job["probe"] == "reservations_off":
        config.coalition_reservations = False
    labels = make_labels(job["tasks"], job["demand_ratio"], assignment_seed)
    env = ProbeEnv(config, support_ratio=job["support_ratio"], assignment_seed=assignment_seed, task_labels=labels)
    started = time.perf_counter()
    observations, _ = env.reset(seed=seed)
    fingerprints = initial_fingerprints(env)
    algo, choose = build_probe_policy(checkpoint, effective, observations, device, build_policy, job["probe"])
    if algo != "oasis_hierarchical_coalition_graph":
        raise ValueError(f"Expected original Full hierarchical checkpoint, found {algo}")
    reset = getattr(choose, "reset_strategy", None)
    if reset:
        reset()
    joint_ids = {t.task_id for t in env.tasks if t.required_observers > 1}
    valid_seen = set()
    seen_stars = {}
    counters = Counter({key: 0 for key in ("opportunity_task_edges", "candidate_joint_edges", "valid_joint_edges",
                                           "requested_joint_actions", "requested_single_actions")})
    action_hash = hashlib.sha256()
    total_reward = 0.0
    for step in range(config.max_steps):
        for agent, obs in observations.items():
            for slot, tid in enumerate(obs["candidate_ids"]):
                tid = int(tid)
                if tid < 0:
                    continue
                feasible = bool(obs["action_mask"][slot + 2])
                counters["opportunity_task_edges"] += int(feasible)
                if tid in joint_ids:
                    counters["candidate_joint_edges"] += 1
                    counters["valid_joint_edges"] += int(feasible)
                    if feasible:
                        valid_seen.add(tid)
                        seen_stars.setdefault(tid, set()).add(agent)
        actions = choose(observations)
        action_hash.update(canonical(actions).encode())
        for agent, value in actions.items():
            action = action_index(value)
            if action >= 2:
                tid = int(observations[agent]["candidate_ids"][action - 2])
                counters["requested_joint_actions"] += int(tid in joint_ids)
                counters["requested_single_actions"] += int(tid not in joint_ids)
        observations, rewards, terminations, truncations, _ = env.step(actions)
        total_reward += float(np.mean(list(rewards.values())))
        if all(terminations.values()) or all(truncations.values()):
            break
    summary = numeric_summary(env)
    summary["mean_episode_reward"] = total_reward / max(1, step + 1)
    joint = [t for t in env.tasks if t.required_observers > 1]
    singles = [t for t in env.tasks if t.required_observers == 1]
    completed = lambda tasks: sum(t.completed_by is not None for t in tasks)
    diagnostics = dict(counters)
    diagnostics.update(joint_requested=len(joint), single_requested=len(singles), joint_completed=completed(joint),
                       single_completed=completed(singles), joint_completion_rate=completed(joint) / len(joint) if joint else None,
                       single_completion_rate=completed(singles) / len(singles) if singles else None,
                       support_count=len(env.supported_ids), capability_violation_count=env.capability_violation_count,
                       joint_tasks_with_valid_edge=len(valid_seen),
                       joint_tasks_with_enough_distinct_valid_candidates=sum(len(seen_stars.get(t.task_id, ())) >= t.required_observers for t in joint))
    diagnostics["realized_demand_ratio"] = len(joint) / len(env.tasks)
    diagnostics["realized_support_ratio"] = len(env.supported_ids) / len(env.satellites)
    diagnostics["priority_per_satellite"] = summary["total_priority_completed"] / len(env.satellites)
    # The candidate union ignores temporal compatibility and resource coupling; not a feasibility oracle.
    for mode in ("sequential", "simultaneous"):
        group = [t for t in joint if t.cooperation_mode == mode]
        diagnostics[f"{mode}_requested"] = len(group)
        diagnostics[f"{mode}_completed"] = completed(group)
    for need in range(2, 6):
        group = [t for t in joint if t.required_observers == need]
        diagnostics[f"observers_{need}_requested"] = len(group)
        diagnostics[f"observers_{need}_completed"] = completed(group)
    diagnostics.update(joint_observation_contributions=env.joint_observation_contributions,
                       joint_started_tasks=len(env.joint_started_task_ids),
                       joint_incomplete_started_tasks=sum(t.task_id in env.joint_started_task_ids and t.completed_by is None for t in joint),
                       discarded_joint_contributions=env.discarded_joint_contributions)
    retained = sum(len(t.observed_by) for t in joint)
    diagnostics["retained_joint_contributions"] = retained
    if env.joint_observation_contributions != env.discarded_joint_contributions + retained:
        raise AssertionError("Joint contribution accounting does not reconcile")
    if sum(s.completed_count for s in env.satellites) != env.joint_observation_contributions + sum(len(t.observed_by) for t in singles):
        raise AssertionError("Satellite contribution accounting does not reconcile")
    if job["support_ratio"] == 0 and diagnostics["joint_completed"] != 0:
        raise AssertionError("Zero capability must give zero joint completions")
    if env.capability_violation_count:
        raise AssertionError("Capability bypass detected")
    record = dict(status="complete", job=job, episode_index=index, seed=seed, assignment_seed=assignment_seed,
                  summary=summary, diagnostics=diagnostics, fingerprints=fingerprints,
                  support_counts=env.support_counts, action_sha256=action_hash.hexdigest(),
                  wall_seconds=time.perf_counter() - started,
                  checkpoint_sha256=manifest["checkpoints"][str(job["training_seed"])]["sha256"],
                  manifest_digest=manifest["manifest_digest"], env_config=asdict(config),
                  training_args=metrics.get("args"), effective_inference_args=effective.get("args"),
                  explicit_neighbor_channels_masked=job["probe"] == "neighbors_off",
                  software={"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "device": str(device)})
    # Large task arrays/animations are intentionally omitted. The deterministic
    # label manifest recipe, original catalog hash and seeds fully identify inputs.
    atomic_json(output, record)
    return record


def bridge(args, manifest, rt):
    np, torch, build_policy, make_config, BaseEnv, ProbeEnv, device = rt
    job = manifest["jobs"][0]
    checkpoint = torch.load(manifest["checkpoints"][str(job["training_seed"])]["path"], map_location=device, weights_only=False)
    validate_checkpoint(checkpoint)
    metrics = checkpoint["metrics"]
    config = env_config(metrics, job, manifest, manifest["eval_seed"], make_config)
    original = BaseEnv(copy.deepcopy(config))
    wrapped = ProbeEnv(copy.deepcopy(config), support_ratio=1.0, assignment_seed=manifest["assignment_seed"], task_labels=None)
    oa, _ = original.reset(seed=manifest["eval_seed"])
    ob, _ = wrapped.reset(seed=manifest["eval_seed"])
    _, pa = build_policy(checkpoint, metrics, oa, device)
    _, pb = build_policy(checkpoint, metrics, ob, device)
    if original._rng.bit_generator.state != wrapped._rng.bit_generator.state:
        raise AssertionError("No-op wrapper changed initialization RNG")
    for step in range(config.max_steps):
        if oa.keys() != ob.keys():
            raise AssertionError("Bridge agent mismatch")
        for agent in oa:
            for field in oa[agent]:
                if not np.array_equal(oa[agent][field], ob[agent][field]):
                    raise AssertionError(f"Bridge mismatch at step={step}, agent={agent}, field={field}")
        aa, ab = pa(oa), pb(ob)
        if aa != ab:
            raise AssertionError(f"Bridge action mismatch at step={step}")
        oa, ra, ta, xa, _ = original.step(aa)
        ob, rb, tb, xb, _ = wrapped.step(ab)
        if (ra, ta, xa) != (rb, tb, xb):
            raise AssertionError(f"Bridge transition mismatch at step={step}")
        if all(ta.values()) or all(xa.values()):
            break
    if numeric_summary(original) != numeric_summary(wrapped):
        raise AssertionError("Bridge summary mismatch")
    if [asdict(t) for t in original.tasks] != [asdict(t) for t in wrapped.tasks]:
        raise AssertionError("Bridge terminal task mismatch")
    report = {"status": "passed", "scope": "Current server source: original environment + original build_policy versus no-op wrapper; NOT historical source identity",
              "steps": step + 1, "satellites": job["satellites"], "training_seed": job["training_seed"],
              "manifest_digest": manifest["manifest_digest"], "summary": numeric_summary(original)}
    atomic_json(args.output_root / "bridge.json", report)
    print("BRIDGE PASSED: every observation, action, reward and terminal task state matched.", flush=True)


def run(args, manifest, rt):
    output = args.output_root.resolve()
    bridge_path = output / "bridge.json"
    if not bridge_path.exists():
        raise RuntimeError("Run mode 'bridge' with the SAME options/output-root first; long runs require no-op equivalence proof")
    bridge_result = json.loads(bridge_path.read_text(encoding="utf-8"))
    if bridge_result.get("status") != "passed" or bridge_result.get("manifest_digest") != manifest["manifest_digest"]:
        raise RuntimeError("Bridge proof does not match this manifest")
    lock = output / "runner.lock"
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        raise RuntimeError(f"Runner lock exists: {lock}. Do not launch duplicate runners. Confirm the recorded PID is no longer running before moving a stale lock aside.")
    with os.fdopen(descriptor, "w") as handle:
        handle.write(str(os.getpid()))
    np, torch, _, _, _, _, device = rt
    cache = {}
    try:
        for job_index, job in enumerate(manifest["jobs"]):
            seed_key = str(job["training_seed"])
            for episode in range(manifest["episodes"]):
                path = output / "jobs" / job["id"] / f"episode_{episode:03d}.json"
                if path.exists():
                    row = json.loads(path.read_text(encoding="utf-8"))
                    if row.get("status") != "complete" or row.get("manifest_digest") != manifest["manifest_digest"] or row.get("job") != job or row.get("episode_index") != episode:
                        raise ValueError(f"Existing result is incompatible: {path}; no overwrite")
                    print(f"SKIP {job['id']} episode={episode}", flush=True)
                    continue
                atomic_json(output / "progress.json", {"status": "running", "job": job["id"], "job_index": job_index,
                                                      "jobs": len(manifest["jobs"]), "episode": episode, "pid": os.getpid()})
                if seed_key not in cache:
                    if file_digest(manifest["checkpoints"][seed_key]["path"]) != manifest["checkpoints"][seed_key]["sha256"]:
                        raise RuntimeError("Checkpoint changed after preflight; stop training and choose a stable checkpoint")
                    cache[seed_key] = torch.load(manifest["checkpoints"][seed_key]["path"], map_location=device, weights_only=False)
                    validate_checkpoint(cache[seed_key])
                print(f"RUN [{job_index+1}/{len(manifest['jobs'])}] {job['id']} episode={episode}", flush=True)
                row = run_episode(job, episode, manifest, cache[seed_key], rt, path)
                print(f"DONE utility={row['summary']['total_priority_completed']:.3f} joint={row['diagnostics']['joint_completed']} seconds={row['wall_seconds']:.1f}", flush=True)
        from summarize_joint_probe import summarize
        report = summarize(output)
        if report["status"] != "complete":
            raise RuntimeError("Episodes finished but summary audit is not complete; inspect summary.json")
        atomic_json(output / "progress.json", {"status": "complete", "jobs": len(manifest["jobs"]), "episodes": manifest["episodes"]})
    except BaseException as error:
        atomic_json(output / "progress.json", {"status": "failed", "error": str(error), "pid": os.getpid()})
        raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    args = parser().parse_args()
    manifest = create_manifest(args)
    store_manifest(args.output_root, manifest)
    print(f"PREFLIGHT OK: {len(manifest['jobs'])} jobs x {manifest['episodes']} episodes = {len(manifest['jobs'])*manifest['episodes']} rollouts", flush=True)
    print(f"Read-only checkpoints: {list(manifest['checkpoints'])}; outputs: {args.output_root.resolve()}", flush=True)
    if args.mode == "preflight":
        return
    rt = runtime(args)
    if args.mode == "bridge":
        bridge(args, manifest, rt)
    else:
        run(args, manifest, rt)


if __name__ == "__main__":
    main()
