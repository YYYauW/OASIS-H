"""No trained checkpoint is loaded by these regression tests."""
from __future__ import annotations

import copy
import sys
import unittest
import types
import tempfile
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sat_marl_env import EnvConfig, SatTaskingEnv
from run_joint_probe import make_labels, initial_fingerprints, build_probe_policy, run_episode, digest
from joint_probe_env import create_probe_env_class

ProbeEnv = create_probe_env_class(SatTaskingEnv, np)


class JointProbeTests(unittest.TestCase):
    def config(self):
        return EnvConfig(num_satellites=8, num_planes=2, num_tasks=48, max_steps=20,
                         candidate_k=4, neighbor_k=6, planning_lookahead_steps=3)

    def assert_obs(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for agent in first:
            for key in first[agent]:
                np.testing.assert_array_equal(first[agent][key], second[agent][key])

    @staticmethod
    def choose(obs):
        actions = {}
        for agent, value in obs.items():
            valid = np.flatnonzero(value["action_mask"])
            actions[agent] = int(valid[-1])
        return actions

    def test_label_nested_exact_and_balanced_all_paper_prefixes(self):
        previous = set()
        for ratio in (0, .25, .5, .75, 1):
            labels = make_labels(49152, ratio, 91)
            selected = {key for key, (_, need) in labels.items() if need > 1}
            self.assertTrue(previous.issubset(selected))
            for count in (6144, 12288, 24576, 49152):
                active = [value for key, value in labels.items() if key < count and value[1] > 1]
                self.assertEqual(len(active), int(count * ratio))
                modes = Counter(mode for mode, _ in active)
                self.assertEqual(modes["sequential"], modes["simultaneous"] * 2)
                requirements = Counter(need for _, need in active)
                self.assertTrue(len(set(requirements.values())) <= 1)
                self.assertEqual({k: v for k, v in labels.items() if k < count}, make_labels(count, ratio, 91))
            previous = selected

    def test_original_is_identity_case(self):
        self.assertIsNone(make_labels(100, "original", 91))
        base = SatTaskingEnv(self.config())
        wrapped = ProbeEnv(self.config(), support_ratio=1, assignment_seed=93)
        a, _ = base.reset(seed=31)
        b, _ = wrapped.reset(seed=31)
        self.assertEqual(base._rng.bit_generator.state, wrapped._rng.bit_generator.state)
        for _ in range(8):
            self.assert_obs(a, b)
            actions = self.choose(a)
            a, ra, ta, xa, ia = base.step(actions)
            b, rb, tb, xb, ib = wrapped.step(actions)
            self.assertEqual((ra, ta, xa, ia), (rb, tb, xb, ib))
        self.assertEqual(base.summary(), wrapped.summary())

    def test_capability_nested_and_does_not_change_initial_physics(self):
        last = set()
        reference = None
        for ratio in (0, .25, .5, .75, 1):
            env = ProbeEnv(self.config(), support_ratio=ratio, assignment_seed=93)
            env.reset(seed=31)
            self.assertEqual(len(env.supported_ids), round(8 * ratio))
            self.assertTrue(last.issubset(env.supported_ids))
            current = initial_fingerprints(env)
            if reference:
                self.assertEqual(reference["physical"], current["physical"])
                self.assertEqual(reference["rng_at_reset"], current["rng_at_reset"])
            reference = current
            last = set(env.supported_ids)

    def test_label_treatment_changes_only_two_fields_and_no_rng(self):
        reference = None
        for ratio in (0, .5, 1):
            env = ProbeEnv(self.config(), support_ratio=1, task_labels=make_labels(48, ratio, 91))
            env.reset(seed=31)
            fp = initial_fingerprints(env)
            if reference:
                self.assertEqual(reference["physical"], fp["physical"])
                self.assertEqual(reference["rng_at_reset"], fp["rng_at_reset"])
            reference = fp

    def test_no_joint_requests_capability_has_no_effect(self):
        labels = make_labels(48, 0, 91)
        first = ProbeEnv(self.config(), support_ratio=0, task_labels=labels)
        second = ProbeEnv(self.config(), support_ratio=1, task_labels=labels)
        a, _ = first.reset(seed=31)
        b, _ = second.reset(seed=31)
        for _ in range(10):
            self.assert_obs(a, b)
            action = self.choose(a)
            a, ra, ta, xa, ia = first.step(action)
            b, rb, tb, xb, ib = second.step(action)
            self.assertEqual((ra, ta, xa, ia), (rb, tb, xb, ib))
        self.assertEqual(first.summary(), second.summary())

    def test_no_capability_all_joint_has_no_observation_actions(self):
        env = ProbeEnv(self.config(), support_ratio=0, task_labels=make_labels(48, 1, 91))
        obs, _ = env.reset(seed=31)
        for _ in range(6):
            for value in obs.values():
                self.assertFalse(value["action_mask"][2:].any())
            obs, *_ = env.step(self.choose(obs))
        self.assertEqual(env.summary()["completed_tasks"], 0)
        self.assertEqual(env.joint_observation_contributions, 0)
        self.assertEqual(env.capability_violation_count, 0)

    def test_plan_and_commit_guards(self):
        env = ProbeEnv(self.config(), support_ratio=0, task_labels=make_labels(48, 1, 91))
        env.reset(seed=31)
        feasible, reason, plan = env._plan_task(env.satellites[0], env.tasks[0])
        self.assertFalse(feasible)
        self.assertEqual(reason, "joint_capability_disabled")
        self.assertIsInstance(plan, dict)
        with self.assertRaises(AssertionError):
            env._commit_observation(env.tasks[0], (env.agents[0], 0, 0, plan), {}, {})

    def test_invalid_labels_rejected(self):
        with self.assertRaises(ValueError):
            ProbeEnv(self.config(), task_labels={0: ("single", 2)})
        with self.assertRaises(ValueError):
            ProbeEnv(self.config(), support_ratio=float("nan"))
        env = ProbeEnv(self.config(), task_labels={999: ("sequential", 2)})
        with self.assertRaises(ValueError):
            env.reset(seed=31)

    def test_neighbor_probe_masks_only_explicit_input_and_restores_module(self):
        module = types.ModuleType("evaluate_marl")
        vector = np.arange(30, dtype=float).reshape(1, -1) + 1
        def flatten(obs):
            return ["sat_0"], vector.copy(), np.array([99]), np.array([[True]])
        module.flatten_hierarchical_coalition_all = flatten
        saved = sys.modules.get("evaluate_marl")
        sys.modules["evaluate_marl"] = module
        try:
            def builder(checkpoint, metrics, obs, device):
                captured = module.flatten_hierarchical_coalition_all
                return "test", captured
            obs = {"sat_0": {"self": np.zeros(3), "neighbors": np.zeros((2, 4)), "neighbor_action_mean": np.zeros(2)}}
            _, masked = build_probe_policy({}, {}, obs, None, builder, "neighbors_off")
            self.assertIs(module.flatten_hierarchical_coalition_all, flatten)
            result = masked(obs)[1]
            np.testing.assert_array_equal(result[:, :3], vector[:, :3])
            np.testing.assert_array_equal(result[:, 3:13], 0)
            np.testing.assert_array_equal(result[:, 13:], vector[:, 13:])
            self.assertTrue(vector.all())
        finally:
            if saved is None:
                sys.modules.pop("evaluate_marl", None)
            else:
                sys.modules["evaluate_marl"] = saved

    def test_real_env_driver_and_summary_with_deterministic_test_policy(self):
        # Integration plumbing test, NOT an experiment with the trained network.
        from summarize_joint_probe import summarize
        def make_config(metrics, args):
            config = self.config()
            config.max_steps = 4
            return config
        def build(checkpoint, metrics, obs, device):
            return "oasis_hierarchical_coalition_graph", self.choose
        rt = (np, types.SimpleNamespace(__version__="test-double"), build, make_config,
              SatTaskingEnv, ProbeEnv, "test-double")
        jobs = []
        for q in (0, 1):
            for c in (0, 1):
                for probe in ("full", "factor_off"):
                    jobs.append(dict(id=f"q{q}c{c}_{probe}", satellites=8, tasks=48, planes=2,
                                     demand_ratio=q, support_ratio=c, training_seed=701, probe=probe))
        manifest = dict(jobs=jobs, episodes=1, eval_seed=111, assignment_seed=333, max_steps=4,
                        checkpoints={"701": {"sha256": "test-checkpoint"}},
                        caches={"8": {"path": "not-used-by-test-config"}}, catalog={"path": "not-used-by-test-config"})
        manifest["manifest_digest"] = digest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for job in jobs:
                run_episode(job, 0, manifest, {"metrics": {"args": {}}}, rt,
                            root / "jobs" / job["id"] / "episode_000.json")
            result = summarize(root)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["valid_complete_episodes"], 8)
            self.assertTrue((root / "paired_deltas.csv").exists())


if __name__ == "__main__":
    unittest.main()
