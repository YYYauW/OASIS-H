#!/usr/bin/env python3
"""Run scripts/evaluate_marl.py with the environment of a reference evaluation.

The evaluator builds its environment from ``checkpoint["metrics"]["env_config"]``
plus a few command-line overrides.  This wrapper runs the unmodified evaluator
in the same process and replaces that ``env_config`` with a prescribed one
(the OASIS-H 12-h reference configuration with the checkpoint's own
architecture keys), so every baseline sees exactly the same simulator.

Usage (normally called by run_twelve_hour_baselines.py):

    python scripts/eval_with_reference_env.py \
        --reference-env-json job/env_config.json [--probe-out job/probe.json] \
        [--meta-out job/runtime.json] [--evaluator scripts/evaluate_marl.py] \
        -- --checkpoint ... --output ... (normal evaluate_marl.py arguments)

Safety checks
* The first ``env.reset()`` aborts the run if the checkpoint load was not
  intercepted, so a run can never silently use the checkpoint's own settings.
* ``--probe-out`` stops after the first environment step and records the
  environment class, its full config and the summary keys.  This exercises
  environment construction, policy construction and one forward pass in
  about a minute, instead of discovering a problem after a 12-h episode.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib
import json
import os
import pkgutil
import runpy
import sys
import time
import traceback
from pathlib import Path
from typing import Any

INVARIANT_KEYS = ("servable_point_tasks", "visibility_windows", "scenario")


class ProbeDone(BaseException):
    """Raised after the first step in probe mode (BaseException: never swallowed)."""


class InjectionMissing(RuntimeError):
    pass


STATE: dict[str, Any] = {
    "checkpoint": None,
    "env_config": None,
    "injected": False,
    "probe_out": None,
    "meta_out": None,
    "reset_depth": 0,
    "step_depth": 0,
    "probe": {},
    "meta_written": False,
    "wrapped": set(),
    "repo_root": None,
}


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    try:
        import numpy as np  # noqa: WPS433

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:  # pragma: no cover - numpy is always present on the server
        pass
    return repr(value)


def _write_json(path: str | None, data: dict) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(target)


def _same_file(a: Any, b: Any) -> bool:
    try:
        return Path(os.fspath(a)).resolve() == Path(os.fspath(b)).resolve()
    except TypeError:
        return False


def _config_dict(config: Any) -> dict:
    if dataclasses.is_dataclass(config):
        return dataclasses.asdict(config)
    return dict(vars(config))


# --------------------------------------------------------------------------- env hooks
def _record_reset(env: Any) -> None:
    if not STATE["injected"]:
        raise InjectionMissing(
            "The environment was created before the checkpoint load was intercepted; "
            "the evaluator does not load the checkpoint with torch.load(--checkpoint). "
            "Refusing to run with the checkpoint's own env_config."
        )
    cls = type(env)
    info = {
        "env_class": f"{cls.__module__}.{cls.__qualname__}",
        "env_config": _config_dict(env.config) if hasattr(env, "config") else None,
        "num_agents": len(getattr(env, "agents", []) or []),
    }
    if STATE["probe_out"]:
        summary = env.summary() if callable(getattr(env, "summary", None)) else {}
        info["summary_keys"] = sorted(summary)
        info["invariants_at_reset"] = {k: summary[k] for k in INVARIANT_KEYS if k in summary}
        info["stage"] = "reset"
        STATE["probe"] = info
        _write_json(STATE["probe_out"], info)
    if STATE["meta_out"] and not STATE["meta_written"]:
        _write_json(STATE["meta_out"], {**info, "started_at": time.time()})
        STATE["meta_written"] = True


def _wrap_reset(original):
    @functools.wraps(original)
    def reset(self, *args, **kwargs):
        STATE["reset_depth"] += 1
        try:
            result = original(self, *args, **kwargs)
        finally:
            STATE["reset_depth"] -= 1
        if STATE["reset_depth"] == 0:
            _record_reset(self)
        return result

    reset.__wrapped_by_reference_env__ = True
    return reset


def _wrap_step(original):
    @functools.wraps(original)
    def step(self, *args, **kwargs):
        STATE["step_depth"] += 1
        try:
            result = original(self, *args, **kwargs)
        finally:
            STATE["step_depth"] -= 1
        if STATE["step_depth"] == 0 and STATE["probe_out"]:
            info = dict(STATE["probe"])
            summary = self.summary() if callable(getattr(self, "summary", None)) else {}
            info["invariants_after_step"] = {k: summary[k] for k in INVARIANT_KEYS if k in summary}
            info["stage"] = "step"
            _write_json(STATE["probe_out"], info)
            raise ProbeDone()
        return result

    step.__wrapped_by_reference_env__ = True
    return step


def _is_env_class(cls: type) -> bool:
    if not (callable(getattr(cls, "reset", None)) and callable(getattr(cls, "step", None))):
        return False
    return any(base.__name__.endswith("Env") for base in cls.__mro__)


def _install_hooks() -> int:
    """Wrap reset/step of every environment class defined inside the repository."""
    root = STATE["repo_root"]
    count = 0
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        try:
            inside = Path(file).resolve().is_relative_to(root)
        except (OSError, ValueError):
            continue
        if not inside:
            continue
        for value in list(vars(module).values()):
            if not isinstance(value, type) or value.__module__ != module.__name__:
                continue
            if value in STATE["wrapped"] or not _is_env_class(value):
                continue
            if "reset" in value.__dict__:
                value.reset = _wrap_reset(value.__dict__["reset"])
            if STATE["probe_out"] and "step" in value.__dict__:
                value.step = _wrap_step(value.__dict__["step"])
            STATE["wrapped"].add(value)
            count += 1
    return count


def _preimport_package(src: Path) -> None:
    """Import the simulator package so its env classes can be hooked before main()."""
    for finder, name, is_pkg in pkgutil.iter_modules([str(src)]):
        if not is_pkg:
            continue
        try:
            package = importlib.import_module(name)
        except Exception as exc:  # pragma: no cover - reported, not fatal
            print(f"[reference-env] could not import {name}: {exc}", flush=True)
            continue
        for info in pkgutil.walk_packages(package.__path__, prefix=f"{name}."):
            try:
                importlib.import_module(info.name)
            except Exception as exc:  # optional accelerators may be missing
                print(f"[reference-env] skipped {info.name}: {exc}", flush=True)


# --------------------------------------------------------------------------- torch.load patch
def _patch_torch_load() -> None:
    import torch

    original = torch.load

    @functools.wraps(original)
    def load(f, *args, **kwargs):
        result = original(f, *args, **kwargs)
        if (
            not STATE["injected"]
            and isinstance(result, dict)
            and _same_file(f, STATE["checkpoint"])
        ):
            metrics = dict(result.get("metrics") or {})
            trained = dict(metrics.get("env_config") or {})
            metrics["env_config"] = dict(STATE["env_config"])
            metrics["trained_env_config_before_reference_injection"] = trained
            result["metrics"] = metrics
            STATE["injected"] = True
            hooked = _install_hooks()
            print(
                f"[reference-env] injected reference env_config into {STATE['checkpoint']} "
                f"({len(STATE['env_config'])} keys; {len(STATE['wrapped'])} env classes hooked, +{hooked} now)",
                flush=True,
            )
        return result

    torch.load = load


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv:
        print("usage: eval_with_reference_env.py [wrapper options] -- <evaluate_marl.py args>", file=sys.stderr)
        return 2
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-env-json", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, default=Path(__file__).with_name("evaluate_marl.py"))
    parser.add_argument("--probe-out", type=Path, default=None)
    parser.add_argument("--meta-out", type=Path, default=None)
    args = parser.parse_args(argv[:split])
    evaluator_args = argv[split + 1:]

    payload = json.loads(args.reference_env_json.read_text(encoding="utf-8"))
    env_config = payload["env_config"] if "env_config" in payload else payload
    if "--checkpoint" not in evaluator_args:
        print("evaluate_marl arguments must contain --checkpoint", file=sys.stderr)
        return 2
    checkpoint = evaluator_args[evaluator_args.index("--checkpoint") + 1]

    evaluator = args.evaluator.resolve()
    repo_root = evaluator.parents[1]
    STATE.update(
        checkpoint=checkpoint,
        env_config=env_config,
        probe_out=str(args.probe_out) if args.probe_out else None,
        meta_out=str(args.meta_out) if args.meta_out else None,
        repo_root=repo_root.resolve(),
    )
    for path in (repo_root / "src", evaluator.parent):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    _preimport_package(repo_root / "src")
    _patch_torch_load()
    before = _install_hooks()
    if before == 0:
        print("[reference-env] warning: no env classes found before main(); will retry after checkpoint load", flush=True)

    sys.argv = [str(evaluator), *evaluator_args]
    started = time.time()
    try:
        runpy.run_path(str(evaluator), run_name="__main__")
    except ProbeDone:
        print(f"[reference-env] probe complete: {args.probe_out}", flush=True)
        return 0
    except InjectionMissing as exc:
        print(f"[reference-env] ERROR: {exc}", file=sys.stderr, flush=True)
        return 3
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if code != 0:
            return code
    except BaseException:
        traceback.print_exc()
        return 1
    if args.probe_out:
        print("[reference-env] ERROR: probe mode finished without stopping at the first step "
              "(environment class was not hooked)", file=sys.stderr)
        return 4
    if not STATE["injected"]:
        print("[reference-env] ERROR: checkpoint load was never intercepted", file=sys.stderr)
        return 3
    if args.meta_out:
        meta = json.loads(Path(args.meta_out).read_text(encoding="utf-8")) if Path(args.meta_out).exists() else {}
        meta.update(finished_at=time.time(), process_wall_seconds=time.time() - started)
        _write_json(str(args.meta_out), meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
