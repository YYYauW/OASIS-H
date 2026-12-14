#!/usr/bin/env python3
"""Train the RL baselines with the access-window input, exactly like the window-input OASIS-H.

The window-input OASIS-H (runs/visibility_window_v1/training/full/seed_<s>) was trained with
train_oasis.py and the paper-suite settings plus --visibility-window-input.  This launcher
trains MLP-Opportunity, IPPO, MAPPO, QMIX and PS-DQN the same way:

* every environment argument that a trainer's make_config() passes to EnvConfig is set to
  the value recorded in the OASIS-H checkpoint (metrics["args"]), so the training
  environments are identical apart from the method's own coalition/reservation switches;
* the algorithm-specific flags are the ones run_thousand_paper_suite.py uses for each method;
* episodes, hidden size, checkpoint interval and scenario cycle are copied from OASIS-H.

Each command is checked against the trainer's own argparse definitions before anything
starts, and every finished checkpoint is compared with the OASIS-H training environment.

    python scripts/train_window_baselines.py --dry-run          # show the commands
    python scripts/train_window_baselines.py --smoke            # 1 episode per job, separate folder
    python scripts/train_window_baselines.py --gpus 0,1         # full training
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DEFAULT_METHODS = "mlp_opportunity,ippo,mappo,qmix,ps_dqn"
TRAINER = {"mlp_opportunity": "train_oasis.py", "ippo": "train_ppo.py", "mappo": "train_ppo.py",
           "qmix": "train_qmix.py", "ps_dqn": "train_dqn.py", "full": "train_oasis.py"}
# Set by each method's own flags (run_thousand_paper_suite.py), never copied from OASIS-H.
METHOD_ENV_KEYS = {"coalition_reservations", "reservation_ttl_steps", "reservation_failure_penalty"}
RUN_ARGS = ("episodes", "scenario_seed_cycle", "hidden_dim", "checkpoint_every")
WINDOW_FIELD = "visibility_window_input"
LOCK = threading.Lock()


def log(message: str) -> None:
    with LOCK:
        print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def method_flags(method: str) -> tuple[list[str], list[str]]:
    """(flags before the common arguments, flags after) as in run_thousand_paper_suite.py."""
    if method == "mlp_opportunity":
        return (["--architecture", "mlp", "--no-coalition-reservations", "--reservation-ttl-steps", "2"],
                ["--semantic-opportunity-balancing", "--no-adaptive-curriculum", "--min-decision-samples", "4096",
                 "--max-buffered-episodes", "2", "--minibatch-size", "2048", "--progress-every-steps", "10",
                 "--tensorboard"])
    if method == "full":
        return (["--architecture", "hierarchical_coalition_graph", "--coalition-reservations", "--weak-mean-field",
                 "--factorized-critic", "--reservation-ttl-steps", "2"],
                ["--semantic-opportunity-balancing", "--no-adaptive-curriculum", "--min-decision-samples", "4096",
                 "--max-buffered-episodes", "2", "--minibatch-size", "2048", "--progress-every-steps", "10",
                 "--tensorboard"])
    if method in ("ippo", "mappo"):
        return ["--algorithm", method], ["--minibatch-size", "2048"]
    if method == "qmix":
        return [], ["--buffer-size", "1200", "--batch-size", "16", "--learning-starts", "128"]
    if method == "ps_dqn":
        return [], ["--buffer-size", "60000", "--batch-size", "256", "--learning-starts", "2048", "--store-agents", "96"]
    raise SystemExit(f"unknown method {method}")


# --------------------------------------------------------------------------- trainer introspection
class Trainer:
    """argparse definitions and make_config() fields of one training script."""

    def __init__(self, path: Path, repo: Path):
        self.path = path
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        self.env_args: dict[str, str] = {}  # EnvConfig field -> args attribute
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "make_config":
                param = node.args.args[0].arg if node.args.args else "args"
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "EnvConfig":
                        for keyword in call.keywords:
                            for sub in ast.walk(keyword.value):
                                if (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                                        and sub.value.id == param):
                                    self.env_args[keyword.arg] = sub.attr
                                    break
        self.parser = argparse.ArgumentParser(prog=path.name, add_help=False, exit_on_error=False)
        self.unverified: list[str] = []
        namespace = {"argparse": argparse, "Path": Path, "PROJECT_ROOT": repo, "parser": self.parser}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "add_argument"
                    and isinstance(node.value.func.value, ast.Name)):
                call = node.value
                statement = ast.get_source_segment(text, call)
                statement = "parser." + statement.split(".", 1)[1]
                try:
                    exec(statement, namespace)  # noqa: S102 - the repository's own argparse definitions
                except Exception:
                    flag = call.args[0].value if call.args and isinstance(call.args[0], ast.Constant) else None
                    if flag:
                        try:
                            self.parser.add_argument(flag, nargs="?", default=None)
                            self.unverified.append(flag)
                        except argparse.ArgumentError:
                            pass
        self.actions = {a.dest: a for a in self.parser._actions}

    def has_dest(self, dest: str) -> bool:
        return dest in self.actions

    def flag_for(self, dest: str, value: Any) -> list[str]:
        action = self.actions[dest]
        option = next((o for o in action.option_strings if o.startswith("--") and not o.startswith("--no-")),
                      action.option_strings[0])
        if isinstance(action, argparse.BooleanOptionalAction):
            return [option] if value else ["--no-" + option[2:]]
        if isinstance(action, argparse._StoreTrueAction):
            return [option] if value else []
        if isinstance(action, argparse._StoreFalseAction):
            return [] if value else [option]
        if value is None:
            return []
        return [option, str(value)]

    def parse(self, argv: list[str]) -> argparse.Namespace:
        return self.parser.parse_args(argv)


# --------------------------------------------------------------------------- jobs
def load_reference(path: Path) -> dict:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    metrics = dict(checkpoint.get("metrics") or {})
    args = dict(metrics.get("args") or {})
    if not args:
        raise SystemExit(f"{path} has no training arguments (metrics['args'])")
    return dict(path=path, args=args, env_config=dict(metrics.get("env_config") or {}), episode=metrics.get("episode"))


def same(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    if isinstance(a, str) and isinstance(b, str) and ("/" in a or "/" in b):
        return Path(a).resolve() == Path(b).resolve()
    return a == b


def build_job(args, method: str, seed: int, ref: dict, trainers: dict[str, Trainer]) -> dict:
    trainer = trainers[TRAINER[method]]
    ref_args = ref["args"]
    run_dir = args.run_root / "training" / method / f"seed_{seed}"
    before, after = method_flags(method)
    env_flags, expected_env = [], {}
    for field, dest in sorted(trainer.env_args.items()):
        if field in METHOD_ENV_KEYS or field == "random_seed" or dest in expected_env:
            continue
        if dest not in ref_args or not trainer.has_dest(dest):
            continue
        value = ref_args[dest]
        env_flags += trainer.flag_for(dest, value)
        expected_env[dest] = value
    run_flags = []
    for dest in RUN_ARGS:
        value = ref_args.get(dest)
        if dest == "episodes" and args.episodes:
            value = args.episodes
        if dest == "checkpoint_every" and args.smoke:
            value = 1
        if value is not None and trainer.has_dest(dest):
            run_flags += trainer.flag_for(dest, value)
    run_flags += ["--seed", str(seed), "--run-dir", str(run_dir), "--device", "cuda"]
    target = args.episodes or ref_args.get("episodes")
    ref_episodes = ref_args.get("episodes")
    exploration = None
    if (args.scale_exploration and target and ref_episodes and int(target) < int(ref_episodes)
            and trainer.has_dest("epsilon_decay_steps") and trainer.actions["epsilon_decay_steps"].default):
        # Shorter run: keep the epsilon schedule at the same fraction of training as in the full schedule.
        default = int(trainer.actions["epsilon_decay_steps"].default)
        exploration = max(1, round(default * int(target) / int(ref_episodes)))
        run_flags += ["--epsilon-decay-steps", str(exploration)]
    resume = args.resume and (run_dir / "checkpoints" / "latest.pt").exists()
    argv = before + env_flags + run_flags + after + (["--resume"] if resume else [])
    try:
        parsed = trainer.parse(argv)
    except (argparse.ArgumentError, SystemExit) as exc:
        raise SystemExit(f"{method} seed {seed}: {TRAINER[method]} rejects the command: {exc}\n  {shlex.join(argv)}")
    for dest, value in expected_env.items():
        got = getattr(parsed, dest)
        got = str(got) if isinstance(got, Path) else got
        if not same(got, value):
            raise SystemExit(f"{method} seed {seed}: {dest} parses to {got!r}, expected {value!r}")
    if not getattr(parsed, WINDOW_FIELD, False):
        raise SystemExit(f"{method} seed {seed}: {WINDOW_FIELD} is not enabled in the command")
    episodes = getattr(parsed, "episodes", None)
    return dict(key=f"{method}_seed{seed}", method=method, seed=seed, trainer=TRAINER[method], run_dir=run_dir,
                argv=argv, episodes=episodes, expected_env=expected_env, resume=resume, epsilon_decay_steps=exploration,
                log=args.run_root / "logs" / f"train_{method}_seed{seed}.log")


def verify(job: dict, ref_env: dict | None) -> dict:
    path = job["run_dir"] / "checkpoints" / "latest.pt"
    if not path.exists():
        return dict(ok=False, problems=["no checkpoint"])
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    metrics = dict(checkpoint.get("metrics") or {})
    env = dict(metrics.get("env_config") or {})
    problems = []
    if job["episodes"] and int(metrics.get("episode") or 0) < int(job["episodes"]):
        problems.append(f"episode {metrics.get('episode')} < {job['episodes']}")
    if not env.get(WINDOW_FIELD):
        problems.append(f"{WINDOW_FIELD} is not true in the checkpoint")
    diffs = []
    if ref_env:
        for key in sorted(set(env) | set(ref_env)):
            if key in METHOD_ENV_KEYS or key == "random_seed":
                continue
            a, b = ref_env.get(key, "<absent>"), env.get(key, "<absent>")
            if not same(a, b):
                diffs.append(f"{key}: OASIS-H {a!r} vs {b!r}")
    warnings = ["training environment differs from OASIS-H: " + "; ".join(diffs)] if diffs else []
    return dict(ok=not problems, problems=problems, warnings=warnings, episode=metrics.get("episode"),
                algorithm=checkpoint.get("algorithm_id") or metrics.get("algorithm_id"))


def run_job(args, job: dict, gpu: str, repo: Path) -> dict:
    job["log"].parent.mkdir(parents=True, exist_ok=True)
    job["run_dir"].mkdir(parents=True, exist_ok=True)
    command = [args.python, "-u", str(repo / "scripts" / job["trainer"]), *job["argv"]]
    (job["run_dir"] / "launcher_command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(name, str(args.threads))
    started = time.time()
    log(f"start {job['key']} on GPU {gpu}{' (resume)' if job['resume'] else ''} -> {job['log']}")
    with job["log"].open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ CUDA_VISIBLE_DEVICES={gpu} {shlex.join(command)}\n")
        handle.flush()
        code = subprocess.run(command, cwd=repo, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    hours = (time.time() - started) / 3600
    log(f"done  {job['key']} exit={code} after {hours:.2f} h")
    return dict(exit_code=code, hours=hours, gpu=gpu)


def main() -> int:
    here = Path(__file__).resolve()
    repo_default = here.parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=repo_default)
    parser.add_argument("--reference-root", type=Path, default=Path("runs/visibility_window_v1/training/full"),
                        help="window-input OASIS-H training folder (seed_<s>/checkpoints/latest.pt)")
    parser.add_argument("--methods", default=DEFAULT_METHODS)
    parser.add_argument("--seeds", default="701,702")
    parser.add_argument("--run-root", type=Path, default=None,
                        help="default runs/visibility_window_v1 (smoke: runs/visibility_window_v1_smoke)")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=None, help="default: the OASIS-H value")
    parser.add_argument("--smoke", action="store_true", help="1 episode per job in a separate folder")
    parser.add_argument("--scale-exploration", action=argparse.BooleanOptionalAction, default=True,
                        help="with fewer episodes, shorten QMIX/DQN epsilon decay in proportion")
    parser.add_argument("--threads-per-job", type=int, default=0, help="CPU threads per job (0 = cores / parallel jobs)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    repo = args.repo.resolve()
    os.chdir(repo)
    if args.smoke:
        args.episodes = 1
    args.run_root = (args.run_root or Path("runs/visibility_window_v1_smoke" if args.smoke else "runs/visibility_window_v1"))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    n_slots = len([g for g in args.gpus.split(",") if g.strip()]) * args.jobs_per_gpu
    args.threads = args.threads_per_job or max(1, (os.cpu_count() or 2) // max(1, n_slots))
    log(f"repo {repo}; CPU cores {os.cpu_count()}; GPUs {args.gpus} x {args.jobs_per_gpu} jobs; {args.threads} CPU threads per job")

    trainers: dict[str, Trainer] = {}
    for method in methods:
        name = TRAINER[method]
        if name not in trainers:
            path = repo / "scripts" / name
            trainers[name] = Trainer(path, repo)
            if not trainers[name].has_dest(WINDOW_FIELD) or WINDOW_FIELD not in trainers[name].env_args:
                raise SystemExit(f"{name} does not pass --visibility-window-input to EnvConfig yet. Run first:\n"
                                 "  python scripts/patch_window_input_trainers.py --apply")
            if trainers[name].unverified:
                log(f"note: {name}: could not evaluate argparse definitions of {trainers[name].unverified}")

    refs = {}
    for seed in seeds:
        path = args.reference_root / f"seed_{seed}" / "checkpoints" / "latest.pt"
        if path.exists():
            refs[seed] = load_reference(path)
    if not refs:
        raise SystemExit(f"No OASIS-H checkpoint under {args.reference_root}/seed_<s>/checkpoints/latest.pt")
    any_ref = next(iter(refs.values()))
    if not any_ref["args"].get(WINDOW_FIELD):
        raise SystemExit(f"{any_ref['path']} was not trained with {WINDOW_FIELD}; wrong reference?")
    for seed, ref in refs.items():
        log(f"OASIS-H reference seed {seed}: episode {ref['episode']}, {ref['path']}")

    jobs = []
    for method in methods:
        for seed in seeds:
            ref = refs.get(seed) or any_ref
            jobs.append(build_job(args, method, seed, ref, trainers))
    plan = [dict(key=j["key"], command=shlex.join([args.python, "-u", f"scripts/{j['trainer']}", *j["argv"]]),
                 episodes=j["episodes"], epsilon_decay_steps=j["epsilon_decay_steps"], log=str(j["log"])) for j in jobs]
    for j in jobs:
        if j["epsilon_decay_steps"]:
            log(f"{j['key']}: {j['episodes']} episodes, epsilon decay shortened to {j['epsilon_decay_steps']} env steps")
    args.run_root.mkdir(parents=True, exist_ok=True)
    (args.run_root / "window_baselines_train_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.dry_run:
        for item in plan:
            print(f"\n# {item['key']}\n{item['command']}")
        print(f"\n{len(plan)} jobs; all commands accepted by the trainers' argparse definitions.")
        return 0

    todo = []
    for job in jobs:
        check = verify(job, (refs.get(job["seed"]) or any_ref)["env_config"]) if not args.smoke else dict(ok=False)
        if args.resume and check.get("ok"):
            log(f"skip {job['key']} (finished and verified)")
        else:
            todo.append(job)

    slots: "queue.Queue[str]" = queue.Queue()
    for _ in range(args.jobs_per_gpu):
        for gpu in [g.strip() for g in args.gpus.split(",") if g.strip()]:
            slots.put(gpu)
    results = {}

    def task(job):
        gpu = slots.get()
        try:
            outcome = run_job(args, job, gpu, repo)
        finally:
            slots.put(gpu)
        check = verify(job, (refs.get(job["seed"]) or any_ref)["env_config"]) if outcome["exit_code"] == 0 else \
            dict(ok=False, problems=[f"exit code {outcome['exit_code']} (see {job['log']})"])
        if args.smoke:  # one episode: only the episode count is expected to differ
            check["problems"] = [p for p in check.get("problems", []) if not p.startswith("episode ")]
            check["ok"] = not check["problems"]
        log(f"{job['key']}: {'OK' if check['ok'] else 'PROBLEM: ' + ' | '.join(check['problems'])}")
        for warning in check.get("warnings", []):
            log(f"{job['key']}: warning: {warning}")
        return {**outcome, **check}

    with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
        futures = {pool.submit(task, job): job for job in todo}
        for future in as_completed(futures):
            job = futures[future]
            try:
                results[job["key"]] = future.result()
            except Exception as exc:
                results[job["key"]] = dict(ok=False, problems=[repr(exc)])
                log(f"{job['key']}: launcher error {exc!r}")

    report = args.run_root / "window_baselines_train_report.csv"
    with report.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["job", "ok", "exit_code", "hours", "gpu", "episode", "problems", "warnings"])
        for job in jobs:
            r = results.get(job["key"], dict(ok=True, problems=["skipped (already verified)"]))
            writer.writerow([job["key"], r.get("ok"), r.get("exit_code"), f"{r.get('hours', 0):.2f}", r.get("gpu"),
                             r.get("episode"), " | ".join(r.get("problems", [])), " | ".join(r.get("warnings", []))])
    failed = [k for k, r in results.items() if not r.get("ok")]
    ok_methods = [m for m in methods if all(results.get(f"{m}_seed{s}", dict(ok=True)).get("ok") for s in seeds)]
    (args.run_root / "window_baselines_train_ok.txt").write_text(",".join(ok_methods) + "\n", encoding="utf-8")
    log(f"methods ready for evaluation (all seeds OK): {','.join(ok_methods) or 'none'}")
    log(f"report: {report}; {len(results) - len(failed)} ok, {len(failed)} with problems")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
