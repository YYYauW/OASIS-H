#!/usr/bin/env python3
"""12-hour (1440 x 30 s) evaluation of the RL baselines under the OASIS-H reference setting.

For every constellation size N that has an OASIS-H 12-h reference result, each
baseline checkpoint is evaluated once with exactly the reference simulator:

* the environment config is the reference ``final_summary.config``; only the
  checkpoint's architecture keys (candidate_k, neighbor_k, reservation keys,
  window-feature keys) are taken from the checkpoint, following
  ``run_transmission_load.py``;
* the same evaluation seed, number of episodes, orbit cache, task catalogue,
  visibility index and episode length are used;
* a probe (one environment step) checks the environment class, the full config
  and the summary keys before the 12-h runs start;
* after every run the produced ``final_summary.config`` is compared with the
  reference again, together with the policy-independent quantities
  (servable point tasks, visibility windows).

Outputs (under --run-root):
    plan.json                              jobs and exact commands
    preflight_training_configs.csv         training-config differences vs the OASIS-H checkpoint
    probe_report.csv                       probe result per job
    <method>/seed_<s>/n<N>/n<N>.json       rollout (evaluate_marl.py output)
    <method>/seed_<s>/n<N>/summary.json    evaluate_marl.py summary
    <method>/seed_<s>/n<N>/schedule.csv    executed schedule
    <method>/seed_<s>/n<N>/job_meta.json   command, wall time, verification result
    twelve_hour_comparison.csv             one row per method/seed/N, incl. the OASIS-H reference
    twelve_hour_comparison_by_method.csv   mean/std over training seeds
    twelve_hour_all_metrics.csv            every scalar final_summary metric
    twelve_hour_comparison.md              per-N tables for a quick look
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DISPLAY = {
    "full": "OASIS-H",
    "mlp_opportunity": "MLP-Opportunity",
    "ippo": "IPPO",
    "mappo": "MAPPO",
    "qmix": "QMIX",
    "ps_dqn": "PS-DQN",
}
DEFAULT_METHODS = "mlp_opportunity,ippo,mappo,qmix,ps_dqn"
REFERENCE_ALGORITHM = "oasis_hierarchical_coalition_graph"
# Same list as run_transmission_load.py: widths/flags that belong to the trained policy.
METHOD_KEYS = (
    "candidate_k",
    "neighbor_k",
    "coalition_reservations",
    "reservation_ttl_steps",
    "reservation_failure_penalty",
    "visibility_window_input",
)
METHOD_KEY_PREFIXES = ("window_feature",)
SCALE_KEYS = {
    "num_satellites", "num_tasks", "num_planes", "max_steps", "random_seed", "task_layout",
    "ephemeris_cache_path", "task_catalog_path", "curriculum_visible_fraction",
}
HARD_INVARIANTS = ("servable_point_tasks", "visibility_windows")
SOFT_INVARIANTS = ("scenario",)
BASE_FLAGS = {
    "--checkpoint", "--output", "--satellites", "--tasks", "--planes", "--max-steps",
    "--candidate-k", "--neighbor-k", "--ephemeris-cache", "--task-catalog", "--seed",
    "--eval-episodes", "--capture-frames", "--no-capture-frames", "--device", "--eval-task-layout",
}
CURATED = (
    "completed_tasks",
    "servable_point_tasks",
    "completion_rate_servable",
    "completion_rate_all",
    "cooperative_completed_tasks",
    "expired_tasks",
    "total_priority_completed",
    "mean_priority_per_completed",
    "priority_per_satellite",
    "mean_observation_quality",
    "downlinked_data_mb",
    "pending_data_mb",
    "downlinked_share",
    "decision_opportunity_rate",
    "task_decision_opportunity_rate",
    "total_conflicts",
    "conflicts_per_completed",
    "total_invalid_actions",
    "total_window_misses",
    "team_reward_total",
    "mean_episode_reward",
    "episode_wall_seconds",
    "simulated_hours",
    "realtime_factor",
)
GAIN_METRICS = ("completed_tasks", "total_priority_completed", "downlinked_data_mb", "completion_rate_servable")

PRINT_LOCK = threading.Lock()


def log(message: str) -> None:
    with PRINT_LOCK:
        print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k)) for k in fields})


def _fmt(value: Any) -> Any:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else value


def int_list(text: str | None) -> list[int] | None:
    if not text:
        return None
    return [int(part) for part in text.replace(" ", "").split(",") if part]


# --------------------------------------------------------------------------- comparison helpers
def values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, str) and isinstance(b, str):
        if a == b:
            return True
        if ("/" in a or "\\" in a) and ("/" in b or "\\" in b):
            try:
                return Path(a).resolve() == Path(b).resolve()
            except OSError:
                return False
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b))
    return a == b


def is_method_key(key: str, method_keys: tuple[str, ...]) -> bool:
    return key in method_keys or any(prefix in key for prefix in METHOD_KEY_PREFIXES)


def compare_configs(actual: dict, expected: dict, dropped: set[str], method_keys: tuple[str, ...]) -> list[dict]:
    """Differences between the environment that ran and the prescribed one."""
    issues = []
    for key, value in expected.items():
        if key not in actual:
            issues.append(dict(key=key, expected=value, actual="<missing>", kind="missing-in-run"))
        elif not values_equal(actual[key], value):
            kind = "method-key" if is_method_key(key, method_keys) else "environment"
            issues.append(dict(key=key, expected=value, actual=actual[key], kind=kind))
    for key in actual:
        if key not in expected and key not in dropped:
            issues.append(dict(key=key, expected="<absent in reference>", actual=actual[key], kind="extra-in-run"))
    return issues


# --------------------------------------------------------------------------- references
ROLLOUT_NAME = re.compile(r"n\d+\.json")


def find_reference_files(paths: list[Path]) -> list[Path]:
    """summary.json files and per-scale rollouts (n128.json, ...) that evaluate_marl.py wrote.

    Several scales are often evaluated into one directory; summary.json then only
    describes the last one, so the rollouts are read as well.
    """
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            for item in sorted(path.rglob("*.json")):
                if item.name == "summary.json" or ROLLOUT_NAME.fullmatch(item.name):
                    found.append(item)
        elif path.exists():
            found.append(path)
        else:
            raise FileNotFoundError(path)
    return found


CHECKPOINT_RE = re.compile(r'"checkpoint"\s*:\s*"((?:[^"\\]|\\.)*)"')


def rollout_checkpoint(rollout: Path) -> str | None:
    with rollout.open("rb") as handle:
        head = handle.read(1 << 20).decode("utf-8", errors="ignore")
    match = CHECKPOINT_RE.search(head)
    return json.loads(f'"{match.group(1)}"') if match else None


def resolve_rollout(summary_path: Path, rollout_field: str | None) -> Path | None:
    if not rollout_field:
        return None
    candidates = [Path(rollout_field), Path.cwd() / rollout_field, summary_path.parent / Path(rollout_field).name]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def parse_training_path(checkpoint: str) -> tuple[Path | None, str | None, int | None]:
    """<model_root>/<method>/seed_<s>/checkpoints/<file>.pt -> (model_root, method, seed)."""
    parts = Path(checkpoint).parts
    for index in range(len(parts) - 1, 0, -1):
        match = re.fullmatch(r"seed_(\d+)", parts[index])
        if match and index >= 2:
            return Path(*parts[: index - 1]), parts[index - 1], int(match.group(1))
    return None, None, None


def load_reference(path: Path, override_checkpoint: str | None) -> dict | None:
    data = read_json(path)
    if data.get("status") != "complete":
        return None
    final = data.get("final_summary") or {}
    benchmark = data.get("benchmark") or {}
    if path.name == "summary.json":
        rollout = resolve_rollout(path, data.get("rollout"))
        config = final.get("config")
        if config is None and rollout is not None:
            config = read_json(rollout).get("env_config")
        checkpoint = override_checkpoint or (rollout_checkpoint(rollout) if rollout else None)
        episodes = data.get("eval_episodes")
        summary = data
    else:  # per-scale rollout written by evaluate_marl.py --output
        rollout = path
        config = final.get("config") or data.get("env_config")
        checkpoint = override_checkpoint or data.get("checkpoint")
        episodes = benchmark.get("episodes") or len(benchmark.get("episodes_detail") or []) or 1
        summary = dict(status="complete", created_at=data.get("created_at"), algorithm_id=data.get("algorithm_id"),
                       seed=data.get("seed"), eval_episodes=episodes, final_summary=final,
                       mean_episode_reward=data.get("mean_episode_reward"), benchmark=benchmark, rollout=str(path))
    del data
    if not config:
        return None
    model_root, method, seed = parse_training_path(checkpoint) if checkpoint else (None, None, None)
    runtime = benchmark.get("runtime") or {}
    return dict(
        summary_path=path,
        rollout=rollout,
        algorithm_id=summary.get("algorithm_id"),
        created_at=summary.get("created_at") or 0.0,
        seed=int(summary.get("seed")),
        eval_episodes=int(episodes or 1),
        config=config,
        final_summary=final,
        summary=summary,
        wall=runtime.get("evaluation_wall_seconds"),
        checkpoint=checkpoint,
        model_root=model_root,
        method=method or "full",
        training_seed=seed,
        satellites=int(config["num_satellites"]),
    )


def select_references(args) -> dict[tuple[int, int | None], dict]:
    """One reference per (constellation size, training seed)."""
    refs: dict[tuple, list[dict]] = {}
    for path in find_reference_files(args.reference):
        try:
            ref = load_reference(path, args.reference_checkpoint)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log(f"skip {path}: {exc}")
            continue
        if ref is None:
            continue
        if ref["model_root"] is not None:  # the same folder may be recorded as a relative or an absolute path
            root = Path(ref["model_root"])
            ref["model_root"] = (root if root.is_absolute() else args.repo.resolve() / root).resolve()
        if args.reference_algorithm != "any" and ref["algorithm_id"] != args.reference_algorithm:
            continue
        if args.max_steps and int(ref["config"].get("max_steps", -1)) != args.max_steps:
            continue
        if args.satellites and ref["satellites"] not in args.satellites:
            continue
        refs.setdefault((ref["satellites"], ref["training_seed"]), []).append(ref)
    roots = {str(r["model_root"]) for items in refs.values() for r in items if r["model_root"] is not None}
    if len(roots) > 1 and args.model_root is None:
        detail = "\n  ".join(sorted({f"{r['model_root']}  <- {r['summary_path'].parent}" for items in refs.values() for r in items}))
        raise SystemExit("The references were produced by checkpoints from different training roots:\n  " + detail +
                         "\nPass the reference directories of one model family only (e.g. old_full_* or window_full_*).")
    chosen = {}
    for key, items in sorted(refs.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        # summary.json and its rollout describe the same run: keep one entry per rollout file.
        unique: dict[str, dict] = {}
        for item in items:
            rollout_key = str(Path(item["rollout"]).resolve()) if item["rollout"] else str(item["summary_path"])
            if rollout_key not in unique or item["summary_path"].name != "summary.json":
                unique[rollout_key] = item
        items = sorted(unique.values(), key=lambda r: r["created_at"], reverse=True)
        if len(items) > 1:
            log(f"N={key[0]} seed={key[1]}: {len(items)} matching references, using the newest {items[0]['summary_path']}")
            for other in items[1:]:
                log(f"        ignored {other['summary_path']}")
        chosen[key] = items[0]
    return chosen


def reference_for(refs: dict, n: int, seed: int | None) -> dict | None:
    if (n, seed) in refs:
        return refs[(n, seed)]
    same_n = [r for (size, _), r in sorted(refs.items(), key=lambda kv: kv[0][1] or 0) if size == n]
    return same_n[0] if same_n else None


# --------------------------------------------------------------------------- checkpoints
_CKPT_CACHE: dict[str, dict] = {}


def checkpoint_meta(path: Path) -> dict:
    key = str(path.resolve())
    if key not in _CKPT_CACHE:
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        metrics = dict(checkpoint.get("metrics") or {})
        _CKPT_CACHE[key] = dict(
            algorithm_id=checkpoint.get("algorithm_id") or metrics.get("algorithm_id"),
            episode=metrics.get("episode"),
            env_config=dict(metrics.get("env_config") or {}),
        )
        del checkpoint
    return _CKPT_CACHE[key]


def merge_config(reference: dict, trained: dict, method_keys: tuple[str, ...]) -> tuple[dict, set[str], dict]:
    merged = dict(reference)
    dropped: set[str] = set()
    taken = {}
    keys = set(method_keys) | {k for k in set(reference) | set(trained) if is_method_key(k, method_keys)}
    for key in sorted(keys):
        if key in trained:
            merged[key] = trained[key]
            taken[key] = trained[key]
        elif key in merged:
            # Trained without this field: let the config class default apply.
            merged.pop(key)
            dropped.add(key)
    return merged, dropped, taken


def training_diffs(method: str, seed: int, trained: dict, reference_trained: dict, method_keys) -> list[dict]:
    rows = []
    for key in sorted(set(trained) | set(reference_trained)):
        a, b = reference_trained.get(key, "<absent>"), trained.get(key, "<absent>")
        if values_equal(a, b):
            continue
        if is_method_key(key, method_keys):
            category = "method"
        elif key in SCALE_KEYS or (isinstance(a, str) and ("/" in a or "\\" in a)):
            category = "scale/scenario"
        else:
            category = "other"
        rows.append(dict(method=method, training_seed=seed, key=key, category=category,
                         oasis_h_trained=a, method_trained=b))
    return rows


# --------------------------------------------------------------------------- evaluator flags
FLAG_RE = re.compile(r"add_argument\(\s*[\"'](--[A-Za-z0-9][A-Za-z0-9_-]*)[\"']")


def evaluator_flags(evaluator: Path) -> dict[str, dict]:
    text = evaluator.read_text(encoding="utf-8")
    flags = {}
    for match in FLAG_RE.finditer(text):
        segment = text[match.end(): match.end() + 800]
        cut = segment.find("add_argument(")
        segment = segment if cut < 0 else segment[:cut]
        flags[match.group(1)] = dict(
            boolean_optional="BooleanOptionalAction" in segment,
            store_true="store_true" in segment,
            store_false="store_false" in segment,
        )
    return flags


def auto_flags(config: dict, flags: dict[str, dict], skip: set[str]) -> list[str]:
    """Pass config values for evaluator flags named after config fields (e.g. --snap-targets-to-grid)."""
    out: list[str] = []
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if flag not in flags or flag in BASE_FLAGS or flag in skip or value is None:
            continue
        info = flags[flag]
        if isinstance(value, bool):
            if value and (info["store_true"] or info["boolean_optional"]):
                out.append(flag)
            elif not value and info["boolean_optional"]:
                out.append("--no-" + flag[2:])
        elif isinstance(value, (int, float, str)) and not (info["store_true"] or info["store_false"]):
            out.extend([flag, str(value)])
    return out


def flags_in(args: list[str]) -> set[str]:
    out = set()
    for item in args:
        if item.startswith("--"):
            out.add(item.split("=", 1)[0])
            if item.startswith("--no-"):
                out.add("--" + item[5:])
    return out


# --------------------------------------------------------------------------- jobs
def build_jobs(args, refs: dict[tuple, dict], repo: Path) -> tuple[list[dict], list[dict]]:
    first = next(iter(refs.values()))
    roots = {str(r["model_root"]) for r in refs.values() if r["model_root"] is not None}
    if len(roots) > 1 and args.model_root is None:
        raise SystemExit(f"The references come from different training roots {sorted(roots)}; "
                         "pass references of one model family only, or set --model-root.")
    model_root = args.model_root or first["model_root"]
    if model_root is None:
        raise SystemExit("Cannot infer --model-root from the reference checkpoint path; pass --model-root.")
    model_root = Path(model_root)
    if not model_root.is_absolute():
        model_root = repo / model_root
    seeds = args.training_seeds or sorted({r["training_seed"] for r in refs.values() if r["training_seed"]})
    if not seeds:
        raise SystemExit("Cannot infer the training seed from the reference; pass --training-seeds.")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.include_reference_method and first["method"] not in methods:
        methods.append(first["method"])
    method_keys = tuple(args.method_keys.split(",")) if args.method_keys else METHOD_KEYS
    flags = evaluator_flags(args.evaluator)
    extra = shlex.split(args.extra_args) if args.extra_args else []
    capture = ["--no-capture-frames"] if "--capture-frames" in flags else []

    for path in (args.evaluator, args.wrapper):
        if not path.exists():
            raise SystemExit(f"Not found: {path}")
    reference_trained: dict[int | None, dict] = {}
    for ref_seed in sorted({k[1] for k in refs}, key=lambda v: v or 0):
        checkpoints = {r["checkpoint"] for (n, s), r in refs.items() if s == ref_seed}
        if len(checkpoints) > 1:
            log(f"warning: seed {ref_seed} references use different checkpoints {sorted(map(str, checkpoints))}")
        ref_ckpt = Path(sorted(map(str, checkpoints))[0]) if checkpoints and None not in checkpoints else None
        if ref_ckpt is not None and not ref_ckpt.is_absolute():
            ref_ckpt = repo / ref_ckpt
        if ref_ckpt is not None and ref_ckpt.exists():
            meta = checkpoint_meta(ref_ckpt)
            reference_trained[ref_seed] = meta["env_config"]
            for (n, s), r in refs.items():
                if s == ref_seed:
                    r["checkpoint_episode"] = meta["episode"]
        else:
            log(f"warning: reference checkpoint for seed {ref_seed} not found; training-config preflight skipped")
    sizes = sorted({k[0] for k in refs}, reverse=True)

    preflight: list[dict] = []
    jobs: list[dict] = []
    missing = []
    for method in methods:
        for seed in seeds:
            checkpoint = model_root / method / f"seed_{seed}" / "checkpoints" / args.checkpoint_name
            if not checkpoint.exists():
                missing.append(str(checkpoint))
                continue
            meta = checkpoint_meta(checkpoint)
            base_trained = reference_trained.get(seed) or next(iter(reference_trained.values()), None)
            if base_trained:
                preflight.extend(training_diffs(method, seed, meta["env_config"], base_trained, method_keys))
            for n in sizes:
                ref = reference_for(refs, n, seed)
                if ref["training_seed"] != seed:
                    log(f"note: no reference for N={n} seed {seed}; using the seed-{ref['training_seed']} scenario")
                if method == ref["method"] and seed == ref["training_seed"] and not args.rerun_reference:
                    continue  # this is the reference run itself
                config = ref["config"]
                expected, dropped, taken = merge_config(config, meta["env_config"], method_keys)
                job_dir = args.run_root / method / f"seed_{seed}" / f"n{n}"
                output = job_dir / f"n{n}.json"
                core = [
                    "--checkpoint", str(checkpoint), "--output", str(output),
                    "--satellites", str(n), "--tasks", str(config["num_tasks"]),
                    "--planes", str(config["num_planes"]), "--max-steps", str(config["max_steps"]),
                    "--seed", str(ref["seed"]), "--eval-episodes", str(ref["eval_episodes"]),
                ]
                for key, flag in (("candidate_k", "--candidate-k"), ("neighbor_k", "--neighbor-k")):
                    if key in expected and flag in flags:
                        core.extend([flag, str(expected[key])])
                if config.get("ephemeris_cache_path") and config.get("task_catalog_path"):
                    core.extend(["--ephemeris-cache", str(config["ephemeris_cache_path"]),
                                 "--task-catalog", str(config["task_catalog_path"])])
                auto = auto_flags(expected, flags, flags_in(extra)) if args.auto_flags else []
                evaluator_args = core + capture + auto + extra
                jobs.append(dict(
                    key=f"{method}_seed{seed}_n{n}", method=method, display=DISPLAY.get(method, method),
                    training_seed=seed, satellites=n, tasks=int(config["num_tasks"]), eval_seed=ref["seed"],
                    checkpoint=str(checkpoint), checkpoint_episode=meta["episode"],
                    checkpoint_algorithm=meta["algorithm_id"], job_dir=job_dir, output=output,
                    reference_summary=str(ref["summary_path"]), ref_key=(n, ref["training_seed"]),
                    expected=expected, dropped=sorted(dropped),
                    method_values=taken, method_keys=list(method_keys), evaluator_args=evaluator_args,
                    auto_flags=auto,
                ))
    if missing:
        message = "Missing checkpoints:\n  " + "\n  ".join(missing)
        if not args.skip_missing:
            raise SystemExit(message + "\n(use --skip-missing to run the rest)")
        log(message)
    jobs.sort(key=lambda j: (-j["satellites"], j["method"], j["training_seed"]))
    return jobs, preflight


def wrapper_command(args, job: dict, mode: str) -> list[str]:
    env_json = job["job_dir"] / "reference_env.json"
    command = [args.python, "-u", str(args.wrapper), "--reference-env-json", str(env_json),
               "--evaluator", str(args.evaluator)]
    evaluator_args = list(job["evaluator_args"])
    if mode == "probe":
        probe_dir = job["job_dir"] / "probe"
        command += ["--probe-out", str(probe_dir / "probe.json")]
        index = evaluator_args.index("--output")
        evaluator_args[index + 1] = str(probe_dir / f"n{job['satellites']}.json")
    else:
        command += ["--meta-out", str(job["job_dir"] / "runtime.json")]
    return command + ["--"] + evaluator_args


def run_job(args, job: dict, slot: str, mode: str, repo: Path) -> dict:
    job["job_dir"].mkdir(parents=True, exist_ok=True)
    if mode == "run":  # never let a stale result be mistaken for this run
        for name in ("summary.json", f"n{job['satellites']}.json", "schedule.csv", "runtime.json", "job_meta.json"):
            (job["job_dir"] / name).unlink(missing_ok=True)
    write_json(job["job_dir"] / "reference_env.json", dict(
        env_config=job["expected"], reference_summary=job["reference_summary"],
        method_values=job["method_values"], dropped_keys=job["dropped"],
    ))
    device = "cpu" if slot == "cpu" else "cuda"
    command = wrapper_command(args, job, mode) + ["--device", device]
    env = dict(os.environ)
    if slot != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = slot
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(name, str(args.threads))
    log_path = job["job_dir"] / ("probe.log" if mode == "probe" else "job.log")
    load_start = os.getloadavg() if hasattr(os, "getloadavg") else None
    started = time.time()
    log(f"start {mode:5s} {job['key']} on {'GPU ' + slot if slot != 'cpu' else 'CPU'}")
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("$ " + shlex.join(command) + "\n\n")
        handle.flush()
        try:
            proc = subprocess.run(command, cwd=repo, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                  timeout=args.probe_timeout if mode == "probe" else None)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -9
            handle.write(f"\n[orchestrator] timeout after {args.probe_timeout} s\n")
    wall = time.time() - started
    log(f"done  {mode:5s} {job['key']} exit={code} wall={wall/60:.1f} min")
    return dict(exit_code=code, wall=wall, slot=slot, command=command, log=str(log_path),
                loadavg_start=load_start, loadavg_end=os.getloadavg() if hasattr(os, "getloadavg") else None)


def run_pool(args, jobs: list[dict], mode: str, repo: Path, worker) -> dict[str, Any]:
    slots: "queue.Queue[str]" = queue.Queue()
    names = ["cpu"] if args.gpus == "cpu" else [g.strip() for g in args.gpus.split(",") if g.strip()]
    per = args.probe_jobs_per_gpu if mode == "probe" else args.jobs_per_gpu
    for _ in range(per):
        for name in names:
            slots.put(name)
    results: dict[str, Any] = {}

    def task(job):
        slot = slots.get()
        try:
            return worker(job, run_job(args, job, slot, mode, repo))
        finally:
            slots.put(slot)

    with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
        futures = {pool.submit(task, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                results[job["key"]] = future.result()
            except Exception as exc:  # keep the other jobs running
                log(f"{job['key']}: orchestrator error {exc!r}")
                results[job["key"]] = dict(ok=False, error=repr(exc))
    return results


# --------------------------------------------------------------------------- verification
def check_probe(job: dict, ref: dict) -> dict:
    path = job["job_dir"] / "probe" / "probe.json"
    if not path.exists():
        return dict(ok=False, problem="probe produced no output (see probe.log)")
    probe = read_json(path)
    problems = []
    if probe.get("stage") != "step":
        problems.append("stopped before the first environment step (policy or step failed; see probe.log)")
    issues = compare_configs(probe.get("env_config") or {}, job["expected"], set(job["dropped"]), tuple(job["method_keys"]))
    problems += [f"config {i['key']}: expected {i['expected']!r}, got {i['actual']!r} ({i['kind']})" for i in issues]
    missing = sorted(set(ref["final_summary"]) - set(probe.get("summary_keys") or []))
    if missing:
        problems.append(f"summary keys missing vs reference (different env class?): {missing}")
    notes = []
    for key in HARD_INVARIANTS:
        if key in ref["final_summary"]:
            value = (probe.get("invariants_after_step") or {}).get(key)
            if value is not None and not values_equal(value, ref["final_summary"][key]):
                notes.append(f"{key} after first step {value} vs reference {ref['final_summary'][key]} (re-checked after the run)")
    return dict(ok=not problems, problems=problems, notes=notes, env_class=probe.get("env_class"))


def verify_run(job: dict, ref: dict) -> dict:
    summary_path = job["job_dir"] / "summary.json"
    if not summary_path.exists():
        return dict(verified=False, problems=["summary.json missing"])
    summary = read_json(summary_path)
    final = summary.get("final_summary") or {}
    problems = []
    if summary.get("status") != "complete":
        problems.append(f"status={summary.get('status')}")
    if int(summary.get("seed", -1)) != ref["seed"]:
        problems.append(f"seed {summary.get('seed')} != reference {ref['seed']}")
    if int(summary.get("eval_episodes") or 0) != ref["eval_episodes"]:
        problems.append(f"eval_episodes {summary.get('eval_episodes')} != reference {ref['eval_episodes']}")
    issues = compare_configs(final.get("config") or {}, job["expected"], set(job["dropped"]), tuple(job["method_keys"]))
    problems += [f"config {i['key']}: expected {i['expected']!r}, got {i['actual']!r} ({i['kind']})" for i in issues]
    missing = sorted(set(ref["final_summary"]) - set(final))
    if missing:
        problems.append(f"summary keys missing vs reference: {missing}")
    for key in HARD_INVARIANTS:
        if key in ref["final_summary"] and not values_equal(final.get(key), ref["final_summary"][key]):
            problems.append(f"{key}={final.get(key)} differs from reference {ref['final_summary'][key]}")
    warnings = [f"{key} differs from reference" for key in SOFT_INVARIANTS
                if key in ref["final_summary"] and not values_equal(final.get(key), ref["final_summary"][key])]
    return dict(verified=not problems, problems=problems, warnings=warnings)


# --------------------------------------------------------------------------- tables
def ratio(a: Any, b: Any) -> float | None:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return None
    return a / b if b else None


def metric_row(summary: dict, n: int) -> dict:
    final = summary.get("final_summary") or {}
    config = final.get("config") or {}
    runtime = (summary.get("benchmark") or {}).get("runtime") or {}
    episodes = int(summary.get("eval_episodes") or 1)
    row = {key: final.get(key) for key in CURATED if key in final}
    row["mean_episode_reward"] = summary.get("mean_episode_reward")
    completed = final.get("completed_tasks")
    row["completion_rate_servable"] = ratio(completed, final.get("servable_point_tasks"))
    row["completion_rate_all"] = ratio(completed, config.get("num_tasks"))
    row["mean_priority_per_completed"] = ratio(final.get("total_priority_completed"), completed)
    row["priority_per_satellite"] = ratio(final.get("total_priority_completed"), n)
    if "pending_data_mb" in final:
        row["downlinked_share"] = ratio(final.get("downlinked_data_mb"),
                                        float(final.get("downlinked_data_mb") or 0) + float(final.get("pending_data_mb") or 0))
    row["conflicts_per_completed"] = ratio(final.get("total_conflicts"), completed)
    wall = runtime.get("evaluation_wall_seconds")
    row["episode_wall_seconds"] = wall / episodes if wall else None
    steps = runtime.get("total_env_steps")
    step_seconds = float(config.get("step_duration_seconds", 30.0))
    simulated = (steps / episodes * step_seconds) if steps else float(config.get("max_steps", 0)) * step_seconds
    row["simulated_hours"] = simulated / 3600.0
    row["realtime_factor"] = ratio(simulated, row["episode_wall_seconds"])
    return row


def scalar_metrics(final: dict) -> dict:
    return {k: v for k, v in final.items() if isinstance(v, (int, float))}


def build_tables(args, refs: dict[tuple, dict], jobs: list[dict]) -> None:
    rows, wide = [], []
    for (n, _), ref in sorted(refs.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        base = dict(method=ref["method"], display="OASIS-H", training_seed=ref["training_seed"],
                    checkpoint_episode=ref.get("checkpoint_episode"), satellites=n,
                    tasks=ref["config"]["num_tasks"], eval_seed=ref["seed"], source="reference", verified=True,
                    summary=str(ref["summary_path"]))
        rows.append({**base, **metric_row(ref["summary"], n)})
        wide.append({**base, **scalar_metrics(ref["final_summary"])})
    for job in jobs:
        summary_path = job["job_dir"] / "summary.json"
        if not summary_path.exists():
            continue
        summary = read_json(summary_path)
        meta_path = job["job_dir"] / "job_meta.json"
        verified = read_json(meta_path).get("verification", {}).get("verified") if meta_path.exists() else None
        base = dict(method=job["method"], display=job["display"], training_seed=job["training_seed"],
                    checkpoint_episode=job["checkpoint_episode"], satellites=job["satellites"], tasks=job["tasks"], eval_seed=job["eval_seed"],
                    source="this-run", verified=verified, summary=str(summary_path))
        rows.append({**base, **metric_row(summary, job["satellites"])})
        wide.append({**base, **scalar_metrics(summary.get("final_summary") or {})})

    # Gains are measured against the OASIS-H reference with the same training seed (same test scenario).
    reference_rows = {(r["satellites"], r["training_seed"]): r for r in rows if r["source"] == "reference"}
    for row in rows:
        ref = reference_rows.get((row["satellites"], row["training_seed"])) or next(
            (r for (n, _), r in sorted(reference_rows.items(), key=lambda kv: kv[0][1] or 0) if n == row["satellites"]), None)
        for metric in GAIN_METRICS:
            value = ratio(ref.get(metric) if ref else None, row.get(metric))
            row[f"oasis_h_gain_{metric}_pct"] = None if value is None or row["source"] == "reference" else (value - 1.0) * 100.0

    order = {m: i for i, m in enumerate(["full", *DEFAULT_METHODS.split(",")])}
    rows.sort(key=lambda r: (r["satellites"], order.get(r["method"], 99), r["training_seed"] or 0, r["source"]))
    head = ["display", "method", "training_seed", "checkpoint_episode", "satellites", "tasks", "eval_seed", "source", "verified"]
    gains = [f"oasis_h_gain_{m}_pct" for m in GAIN_METRICS]
    write_csv(args.run_root / "twelve_hour_comparison.csv", rows, head + list(CURATED) + gains + ["summary"])
    write_csv(args.run_root / "twelve_hour_all_metrics.csv", wide)

    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["verified"] is False and not args.include_unverified:
            continue
        grouped.setdefault((row["satellites"], row["method"]), []).append(row)
    agg = []
    for (n, method), items in sorted(grouped.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], 99))):
        out = dict(display=items[0]["display"], method=method, satellites=n, seeds=len(items),
                   training_seeds=",".join(str(i["training_seed"]) for i in items))
        for metric in (*CURATED, *gains):
            values = [float(i[metric]) for i in items if isinstance(i.get(metric), (int, float))]
            if values:
                out[f"{metric}_mean"] = statistics.fmean(values)
                out[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        agg.append(out)
    write_csv(args.run_root / "twelve_hour_comparison_by_method.csv", agg)

    lines = ["# 12-h evaluation (1 episode per method and constellation size)", ""]
    columns = [("completed_tasks", "Completed", "{:.0f}"), ("completion_rate_servable", "Completed/servable", "{:.1%}"),
               ("total_priority_completed", "Priority", "{:.0f}"), ("mean_priority_per_completed", "Mean priority", "{:.2f}"),
               ("downlinked_data_mb", "Downlinked (MB)", "{:.0f}"), ("decision_opportunity_rate", "ρ", "{:.3f}"),
               ("conflicts_per_completed", "Conflicts/completed", "{:.2f}"), ("episode_wall_seconds", "Episode wall (h)", "{:.2f}"),
               ("oasis_h_gain_total_priority_completed_pct", "OASIS-H priority gain", "{:+.1f}%")]
    for n in sorted({r["satellites"] for r in rows}):
        tasks = next(r["tasks"] for r in rows if r["satellites"] == n)
        lines += [f"## N = {n} satellites, M = {tasks} tasks", "",
                  "| Method | Seed | Train ep. | " + " | ".join(c[1] for c in columns) + " | Verified |",
                  "|---|---|---|" + "---|" * len(columns) + "---|"]
        for row in rows:
            if row["satellites"] != n:
                continue
            cells = []
            for key, _, fmt in columns:
                value = row.get(key)
                if key == "episode_wall_seconds" and isinstance(value, (int, float)):
                    value = value / 3600.0
                cells.append(fmt.format(value) if isinstance(value, (int, float)) else "–")
            flag = "ref" if row["source"] == "reference" else ("yes" if row["verified"] else "NO")
            lines.append(f"| {row['display']} | {row['training_seed']} | {row.get('checkpoint_episode') or '–'} | "
                         + " | ".join(cells) + f" | {flag} |")
        lines.append("")
    (args.run_root / "twelve_hour_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"tables written to {args.run_root}")


# --------------------------------------------------------------------------- main
def main() -> int:
    here = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, nargs="+", required=True,
                        help="OASIS-H 12-h summary.json files, or directories searched recursively")
    parser.add_argument("--reference-algorithm", default=REFERENCE_ALGORITHM, help="algorithm_id of the reference ('any' to disable)")
    parser.add_argument("--reference-checkpoint", default=None, help="use when the reference rollout JSON is no longer available")
    parser.add_argument("--max-steps", type=int, default=1440, help="only use references with this episode length (0 = any)")
    parser.add_argument("--satellites", type=int_list, default=None, help="e.g. 128,256,512,1024 (default: every reference)")
    parser.add_argument("--methods", default=DEFAULT_METHODS)
    parser.add_argument("--include-reference-method", action="store_true",
                        help="also evaluate the reference method's other training seeds")
    parser.add_argument("--rerun-reference", action="store_true", help="re-run the reference checkpoint itself (reproducibility check)")
    parser.add_argument("--training-seeds", type=int_list, default=None, help="default: the reference's training seed")
    parser.add_argument("--model-root", type=Path, default=None, help="default: inferred from the reference checkpoint path")
    parser.add_argument("--checkpoint-name", default="latest.pt")
    parser.add_argument("--method-keys", default=None, help=f"comma list (default: {','.join(METHOD_KEYS)} + window_feature*)")
    parser.add_argument("--run-root", type=Path, default=Path("runs/twelve_hour_baselines"))
    parser.add_argument("--repo", type=Path, default=here.parents[1])
    parser.add_argument("--evaluator", type=Path, default=None, help="default: <repo>/scripts/evaluate_marl.py")
    parser.add_argument("--wrapper", type=Path, default=here.with_name("eval_with_reference_env.py"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", default="0", help="comma-separated GPU ids, or 'cpu'")
    parser.add_argument("--jobs-per-gpu", type=int, default=1, help="concurrent 12-h runs per GPU (1 keeps timings clean)")
    parser.add_argument("--probe-jobs-per-gpu", type=int, default=2)
    parser.add_argument("--probe-timeout", type=int, default=3600)
    parser.add_argument("--extra-args", default="", help="extra evaluate_marl.py arguments, passed verbatim")
    parser.add_argument("--auto-flags", action=argparse.BooleanOptionalAction, default=True,
                        help="pass reference config values for evaluator flags named after config fields")
    parser.add_argument("--probe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continue-on-probe-failure", action="store_true", help="drop failed jobs instead of stopping")
    parser.add_argument("--probe-only", action="store_true", help="run the probes and stop (compatibility check)")
    parser.add_argument("--threads-per-job", type=int, default=0, help="CPU threads per job (0 = cores / parallel jobs)")
    parser.add_argument("--strict-training-match", action="store_true",
                        help="stop if a baseline was trained under a different environment ('other' differences)")
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip jobs that already have a verified result")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-only", action="store_true", help="verify existing results and rebuild the tables")
    parser.add_argument("--include-unverified", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    args.evaluator = (args.evaluator or repo / "scripts" / "evaluate_marl.py").resolve()
    args.wrapper = args.wrapper.resolve()
    args.run_root = (args.run_root if args.run_root.is_absolute() else repo / args.run_root).resolve()
    args.reference = [p if p.is_absolute() else (Path.cwd() / p) for p in args.reference]

    names = ["cpu"] if args.gpus == "cpu" else [g for g in args.gpus.split(",") if g.strip()]
    slots_total = len(names) * max(args.jobs_per_gpu, args.probe_jobs_per_gpu)
    args.threads = args.threads_per_job or max(1, (os.cpu_count() or 2) // max(1, slots_total))
    refs = select_references(args)
    if not refs:
        raise SystemExit("No matching OASIS-H reference summary.json found "
                         f"(algorithm={args.reference_algorithm}, max_steps={args.max_steps}).")
    for (n, _), ref in sorted(refs.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        wall = f"{ref['wall']/3600:.2f} h" if ref["wall"] else "?"
        log(f"reference N={n} training seed {ref['training_seed']}: M={ref['config']['num_tasks']} seed={ref['seed']} episodes={ref['eval_episodes']} "
            f"steps={ref['config']['max_steps']} wall={wall} ckpt={ref['checkpoint']}")

    jobs, preflight = build_jobs(args, refs, repo)
    args.run_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.run_root / "preflight_training_configs.csv", preflight,
              ["method", "training_seed", "key", "category", "oasis_h_trained", "method_trained"])
    for row in preflight:
        if row["category"] in ("method", "other"):
            log(f"training config {row['method']} seed {row['training_seed']}: {row['key']} = {row['method_trained']!r} "
                f"(OASIS-H {row['oasis_h_trained']!r}) [{row['category']}]")
    if args.strict_training_match and any(r["category"] == "other" for r in preflight):
        raise SystemExit("Baselines were trained under a different environment (see preflight_training_configs.csv).")

    plan = [dict(key=j["key"], checkpoint=j["checkpoint"], checkpoint_episode=j["checkpoint_episode"],
                 checkpoint_algorithm=j["checkpoint_algorithm"], reference_summary=j["reference_summary"],
                 method_values=j["method_values"], dropped_keys=j["dropped"], auto_flags=j["auto_flags"],
                 command=shlex.join(wrapper_command(args, j, "run") + ["--device", "cuda"])) for j in jobs]
    write_json(args.run_root / "plan.json", dict(created_at=time.time(), evaluator=str(args.evaluator),
                                                 references={f"n{k[0]}_seed{k[1]}": str(r["summary_path"]) for k, r in refs.items()},
                                                 jobs=plan))
    log(f"{len(jobs)} jobs planned -> {args.run_root / 'plan.json'}")
    if args.dry_run:
        for item in plan:
            print(f"\n# {item['key']} (checkpoint episode {item['checkpoint_episode']})\n{item['command']}")
        return 0

    def ref_of(job):
        return refs[tuple(job["ref_key"])]
    if args.summary_only:
        for job in jobs:
            if (job["job_dir"] / "summary.json").exists():
                meta_path = job["job_dir"] / "job_meta.json"
                meta = read_json(meta_path) if meta_path.exists() else {}
                meta["verification"] = verify_run(job, ref_of(job))
                write_json(meta_path, meta)
        build_tables(args, refs, jobs)
        return 0

    todo = []
    for job in jobs:
        meta_path = job["job_dir"] / "job_meta.json"
        if args.resume and meta_path.exists() and read_json(meta_path).get("verification", {}).get("verified"):
            log(f"skip {job['key']} (verified result exists)")
            continue
        todo.append(job)

    if args.probe and todo:
        def probe_worker(job, result):
            check = check_probe(job, ref_of(job))
            check.update(exit_code=result["exit_code"], wall=result["wall"])
            if result["exit_code"] != 0:
                check["ok"] = False
                check.setdefault("problems", []).insert(0, f"exit code {result['exit_code']} (see {result['log']})")
            return check

        probes = run_pool(args, todo, "probe", repo, probe_worker)
        report = []
        for job in todo:
            check = probes.get(job["key"], {})
            report.append(dict(job=job["key"], ok=check.get("ok"), env_class=check.get("env_class"),
                               wall_seconds=check.get("wall"), problems=" | ".join(check.get("problems", [])),
                               notes=" | ".join(check.get("notes", []))))
            if not check.get("ok"):
                log(f"PROBE FAILED {job['key']}: " + " | ".join(check.get("problems", [check.get("problem", "?")])))
        write_csv(args.run_root / "probe_report.csv", report)
        failed = {r["job"] for r in report if not r["ok"]}
        if args.probe_only:
            log(f"probe-only: {len(report) - len(failed)} passed, {len(failed)} failed (probe_report.csv)")
            return 1 if failed else 0
        if failed and not args.continue_on_probe_failure:
            log(f"{len(failed)} probe(s) failed; nothing was run. See probe_report.csv and */probe.log.")
            return 1
        todo = [j for j in todo if j["key"] not in failed]

    def run_worker(job, result):
        verification = verify_run(job, ref_of(job)) if result["exit_code"] == 0 else \
            dict(verified=False, problems=[f"exit code {result['exit_code']}"])
        runtime_path = job["job_dir"] / "runtime.json"
        meta = dict(job=job["key"], method=job["method"], training_seed=job["training_seed"],
                    satellites=job["satellites"], checkpoint=job["checkpoint"],
                    checkpoint_episode=job["checkpoint_episode"], reference_summary=job["reference_summary"],
                    method_values=job["method_values"], dropped_keys=job["dropped"], auto_flags=job["auto_flags"],
                    env_class=(read_json(runtime_path).get("env_class") if runtime_path.exists() else None),
                    command=shlex.join(result["command"]), exit_code=result["exit_code"],
                    job_wall_seconds=result["wall"], gpu=result["slot"],
                    loadavg_start=result["loadavg_start"], loadavg_end=result["loadavg_end"],
                    verification=verification)
        write_json(job["job_dir"] / "job_meta.json", meta)
        state = "verified" if verification["verified"] else "NOT VERIFIED: " + " | ".join(verification["problems"])
        log(f"{job['key']}: {state}")
        return meta

    if todo:
        log(f"running {len(todo)} 12-h evaluations, largest constellations first")
        run_pool(args, todo, "run", repo, run_worker)
    build_tables(args, refs, jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
