"""Evaluation-only eligibility controls without editing the tasking environment.

The factory deliberately takes the environment class and NumPy module from its
caller. It never imports trainers, loads checkpoints, or changes model weights.
Original physical feasibility and reserve/commit logic remain the base class's.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import math
import textwrap
from collections import defaultdict
from collections.abc import Mapping


def _hash_rank(*parts):
    return hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()


def _compile_candidate_filter(base_cls):
    """Add one eligibility term before top-K, failing closed on source drift.

    Filtering an already bounded candidate list would let disabled cooperative
    tasks crowd out valid single-observer tasks. The base method has no predicate
    hook, so preserve its AST and append exactly one Boolean-array operand to its
    unique expected pre-ranking eligibility expression.
    """
    method = base_cls._candidate_cache
    try:
        source = textwrap.dedent(inspect.getsource(method))
    except (OSError, TypeError) as exc:
        raise RuntimeError("Cannot inspect base _candidate_cache for safe probe hook") from exc
    tree = ast.parse(source)
    expected = ast.parse(
        "np.flatnonzero(compatible & unobserved & spatially_reachable)", mode="eval"
    ).body
    expected_dump = ast.dump(expected, include_attributes=False)
    matches = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "eligible"
            and ast.dump(node.value, include_attributes=False) == expected_dump
        ):
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            "Unsupported _candidate_cache source: expected exactly one original "
            "eligible=np.flatnonzero(compatible & unobserved & spatially_reachable)"
        )
    node = matches[0]
    call = node.value
    call.args[0] = ast.BinOp(
        left=call.args[0],
        op=ast.BitAnd(),
        right=ast.Call(
            func=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="_joint_allowed_ids", ctx=ast.Load()),
            args=[ast.Name(id="sat_idx", ctx=ast.Load()), ast.Name(id="active_ids", ctx=ast.Load())],
            keywords=[],
        ),
    )
    ast.fix_missing_locations(tree)
    namespace = dict(method.__globals__)
    exec(compile(tree, inspect.getsourcefile(method) or "<candidate_probe>", "exec"), namespace)
    return namespace[method.__name__]


def create_probe_env_class(base_cls, np):
    """Return an evaluation subclass with point-demand and satellite controls.

    Constructor: ``(config, *, support_ratio=1.0, assignment_seed=0,
    task_labels=None)``. Labels map task IDs to (mode, required_observers).
    They are applied *after* original catalog construction, so label treatments
    consume identical initialization RNG draws. Partial maps are accepted;
    unknown IDs, area tasks, and invalid mode/count pairs are rejected.

    ``supported_ids`` is a frozenset. ``support_counts`` contains the total,
    supported count, realized ratio, and counts by (plane, payload). A stable
    weighted-deficit interleaving followed by a prefix gives exact round(N*c)
    counts and nested sets, approximately balancing every plane/payload stratum.
    This is deliberately not independent Hamilton/largest-remainder apportionment,
    which need not be nested. No environment RNG is used for assignment.
    """
    candidate_filter = _compile_candidate_filter(base_cls)

    class JointProbeEnv(base_cls):
        def __init__(self, config, *, support_ratio=1.0, assignment_seed=0, task_labels=None):
            ratio = float(support_ratio)
            if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
                raise ValueError("support_ratio must be finite and between 0 and 1")
            self.support_ratio = ratio
            self.assignment_seed = int(assignment_seed)
            self.task_labels = None
            if task_labels is not None:
                if not isinstance(task_labels, Mapping):
                    raise TypeError("task_labels must map task IDs to (mode, required_observers)")
                labels = {}
                for raw_id, label in task_labels.items():
                    task_id = int(raw_id)
                    if task_id < 0 or task_id in labels:
                        raise ValueError("task_labels contains a negative or duplicate task ID")
                    mode, observers = label
                    observers = int(observers)
                    if mode not in {"single", "sequential", "simultaneous"}:
                        raise ValueError(f"Unsupported point cooperation mode: {mode}")
                    if (mode == "single" and observers != 1) or (mode != "single" and observers < 2):
                        raise ValueError("Single tasks require 1 observer; joint tasks require at least 2")
                    labels[task_id] = (mode, observers)
                self.task_labels = labels
            self.supported_ids = frozenset()
            self.support_counts = {}
            self.capability_violation_count = 0
            self.capability_rejected_plan_queries = 0
            self.capability_filtered_candidate_pairs = 0
            self.joint_observation_contributions = 0
            self.joint_started_task_ids = set()
            self.joint_observation_contributions_by_mode = {}
            self.discarded_joint_contributions = 0
            super().__init__(config)

        def reset(self, *args, **kwargs):
            self.capability_violation_count = 0
            self.capability_rejected_plan_queries = 0
            self.capability_filtered_candidate_pairs = 0
            self.joint_observation_contributions = 0
            self.joint_started_task_ids = set()
            self.joint_observation_contributions_by_mode = {}
            self.discarded_joint_contributions = 0
            return super().reset(*args, **kwargs)

        def _build_satellites(self):
            satellites = super()._build_satellites()
            groups = defaultdict(list)
            for sat in satellites:
                groups[(int(sat.plane_id), str(sat.payload_mode))].append(int(sat.sat_id))
            total = len(satellites)
            if len({int(s.sat_id) for s in satellites}) != total:
                raise RuntimeError("Satellite IDs must be unique for capability assignment")
            keys = sorted(groups)
            for key in keys:
                groups[key].sort(key=lambda sat_id: _hash_rank(self.assignment_seed, *key, sat_id))
            selected = {key: 0 for key in keys}
            sequence = []
            for position in range(1, total + 1):
                available = [key for key in keys if selected[key] < len(groups[key])]
                chosen = min(
                    available,
                    key=lambda key: (
                        -(position * len(groups[key]) - total * selected[key]),
                        _hash_rank(self.assignment_seed, "stratum", *key),
                    ),
                )
                sequence.append(groups[chosen][selected[chosen]])
                selected[chosen] += 1
            count = int(round(total * self.support_ratio))
            self.supported_ids = frozenset(sequence[:count])
            self.support_counts = {
                "total": total,
                "supported": count,
                "requested_ratio": self.support_ratio,
                "realized_ratio": count / total if total else 0.0,
                "assignment_seed": self.assignment_seed,
                "assignment_method": "sha256_within_strata_weighted_deficit_interleaving_prefix",
                "by_stratum": [
                    {"plane": key[0], "payload": key[1], "total": len(groups[key]),
                     "supported": sum(sat_id in self.supported_ids for sat_id in groups[key])}
                    for key in keys
                ],
            }
            return satellites

        def _build_tasks(self):
            tasks = super()._build_tasks()
            if self.task_labels is not None:
                if any(task.is_area for task in tasks):
                    raise ValueError("Task-label probe supports point catalogs only, not area tasks")
                known = {int(task.task_id) for task in tasks}
                unknown = set(self.task_labels) - known
                if unknown:
                    raise ValueError(f"task_labels contains {len(unknown)} IDs outside this scenario")
                for task in tasks:
                    label = self.task_labels.get(int(task.task_id))
                    if label is not None:
                        task.cooperation_mode, task.required_observers = label
            return tasks

        def _joint_allowed(self, sat_id, task):
            return int(task.required_observers) <= 1 or int(sat_id) in self.supported_ids

        def _joint_allowed_ids(self, sat_idx, active_ids):
            sat_id = self._satellites[sat_idx].sat_id
            if sat_id in self.supported_ids:
                return np.ones(len(active_ids), dtype=bool)
            allowed = np.fromiter(
                (int(self._tasks[int(task_id)].required_observers) <= 1 for task_id in active_ids),
                dtype=bool,
                count=len(active_ids),
            )
            # Query count, not unique blocked physical opportunities. The gate is
            # combined with original visibility/payload conditions in the AST.
            self.capability_filtered_candidate_pairs += int(np.count_nonzero(~allowed))
            return allowed

        def _plan_task(self, sat, task):
            feasible, reason, plan = super()._plan_task(sat, task)
            if not self._joint_allowed(sat.sat_id, task):
                self.capability_rejected_plan_queries += 1
                # Preserve the original Plan dictionary. _task_features uses
                # plan.get even for masked candidates, so never return None.
                return False, "joint_capability_disabled", plan
            return feasible, reason, plan

        def _candidate_cache(self):
            # At c=1 use the unmodified method, preserving exact ordering and
            # providing a strict bridge to existing evaluation results.
            if len(self.supported_ids) == len(self._satellites):
                return super()._candidate_cache()
            self._assert_reservation_capabilities()
            return candidate_filter(self)

        def _assert_reservation_capabilities(self):
            for task_id, reservation in self._reservations.items():
                task = self._tasks[task_id]
                for sat_id in reservation.member_bids:
                    if not self._joint_allowed(sat_id, task):
                        self.capability_violation_count += 1
                        raise AssertionError("Unsupported satellite found in a joint-task reservation")

        def _reserve_claims(self, task, contenders, infos):
            for agent, *_ in contenders:
                if not self._joint_allowed(self._agent_index(agent), task):
                    self.capability_violation_count += 1
                    raise AssertionError("Unsupported satellite bypassed joint proposal eligibility")
            return super()._reserve_claims(task, contenders, infos)

        def _current_reservation_claims(self, task):
            self._assert_reservation_capabilities()
            # Base method replans every leased member through overridden
            # _plan_task, including members that selected idle this step.
            return super()._current_reservation_claims(task)

        def _commit_observation(self, task, claim, rewards, infos):
            if not self._joint_allowed(self._agent_index(claim[0]), task):
                self.capability_violation_count += 1
                raise AssertionError("Unsupported satellite bypassed joint commit eligibility")
            completed_now = super()._commit_observation(task, claim, rewards, infos)
            # False means a valid partial contribution, not a failed commit.
            # Count at this hook; infos can be overwritten later in step().
            if int(task.required_observers) > 1:
                self.joint_observation_contributions += 1
                self.joint_started_task_ids.add(int(task.task_id))
                mode = str(task.cooperation_mode)
                self.joint_observation_contributions_by_mode[mode] = (
                    self.joint_observation_contributions_by_mode.get(mode, 0) + 1
                )
            return completed_now

        def _expire_collaboration_progress(self, *args, **kwargs):
            before = sum(len(task.observed_by) for task in self._tasks if int(task.required_observers) > 1)
            result = super()._expire_collaboration_progress(*args, **kwargs)
            after = sum(len(task.observed_by) for task in self._tasks if int(task.required_observers) > 1)
            self.discarded_joint_contributions += max(0, before - after)
            return result

    JointProbeEnv.__name__ = "JointProbeEnv"
    JointProbeEnv.__qualname__ = "JointProbeEnv"
    return JointProbeEnv
