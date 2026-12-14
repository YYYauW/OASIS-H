from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path

import prepare_transmission_701x5 as base
import run_transmission_load as serial
import transmission_accelerated_common as common

ROOT = common.ROOT
SCIENTIFIC_FILE = "src/sat_marl_env/event_transmission.py"
EXECUTION_FILE = "src/sat_marl_env/accelerated_transmission.py"
ORIGINAL_COMPATIBLE = base.compatible

def require(condition, message):
    if not condition:
        raise ValueError(message)

def normalized(mapping):
    return {str(name).replace("\\", "/"): value for name, value in mapping.items()}

def only_allowed_difference(previous, current, allowed, label):
    previous, current = normalized(previous), normalized(current)
    require(set(previous) == set(current), f"{label}: file set changed")
    changed = sorted(name for name in previous if previous[name] != current[name])
    require(changed == [allowed], f"{label}: expected only {allowed}, found {changed}")
    return previous, current

def compatible_contactfix(source_identity, identity):
    old = common.canonical_identity(source_identity)
    new = common.canonical_identity(identity)
    old_sources, new_sources = only_allowed_difference(
        old["source_sha256"], new["source_sha256"], SCIENTIFIC_FILE, "scientific source")
    normalized_old = copy.deepcopy(old)
    normalized_old["source_sha256"][SCIENTIFIC_FILE] = new_sources[SCIENTIFIC_FILE]
    return ORIGINAL_COMPATIBLE(normalized_old, new)

def inspect_source_contactfix(root, identity):
    root = Path(root).expanduser().resolve()
    manifest_path = root / "manifest.json"
    manifest = common.read_json(manifest_path)
    jobs = compatible_contactfix(manifest["identity"], identity)
    require(manifest.get("runner") == common.PARALLEL_VERSION,
            "Only the previous accelerated-v2 run may be imported")
    execution = manifest.get("execution_source_sha256")
    require(isinstance(execution, dict), "Source execution identity is missing")
    only_allowed_difference(
        execution, common.execution_hashes(), EXECUTION_FILE, "accelerated execution source")
    assets = normalized(common.read_json(root / "scenario_sha256.json"))
    common.verify_assets(root, assets)
    require(all(name in assets for name in base.required_assets(identity["config"])),
            "Source is missing a required scenario asset")
    return dict(
        root=root,
        manifest=manifest,
        manifest_sha256=common.sha(manifest_path),
        identity_sha256=common.identity_digest(manifest["identity"]),
        jobs=jobs,
        runner=manifest["runner"],
        execution=execution,
        assets=assets,
        used_files={},
    )

def verify_patch():
    event = (ROOT / SCIENTIFIC_FILE).read_text(encoding="utf-8")
    accelerated = (ROOT / EXECUTION_FILE).read_text(encoding="utf-8")
    require("def _contact_end_at(self, sat_id, station_id, now):" in event,
            "Contact-boundary helper is absent")
    require("contact_end = self._contact_end_at(sat_id, station_id, now)" in event,
            "Contact-boundary execution guard is absent")
    require("_contact_end_at(sat.sat_id, g, now)" in event,
            "Reference visibility cache is not filtered by solved contacts")
    require("_contact_end_at(sat.sat_id, g, now)" in accelerated,
            "Accelerated visibility cache is not filtered by solved contacts")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=base.CONFIG)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reuse-run", type=Path, action="append", default=[])
    parser.add_argument("--model-root", type=Path, default=ROOT / "runs/thousand_paper_suite/training")
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    config = common.read_json(args.config)
    require(config == common.read_json(base.CONFIG),
            "Only the agreed 24-hour / seed701 / five-scenario configuration is supported")
    plan = serial.make_plan(config, "checkpoint", args.model_root.resolve())
    identity = common.make_identity(config, plan, "checkpoint", args.device, False)
    verify_patch()

    base.compatible = compatible_contactfix
    base.inspect_source = inspect_source_contactfix
    report = base.prepare(args.run_root, identity, args.reuse_run, apply=args.apply)

    if not args.apply:
        return

    root = args.run_root.expanduser().resolve()
    migration_path = root / "migration.json"
    manifest_path = root / "manifest.json"
    migration = common.read_json(migration_path)

    source_deltas = []
    for source in migration["sources"]:
        old_source, new_source = only_allowed_difference(
            source["identity"]["source_sha256"], identity["source_sha256"],
            SCIENTIFIC_FILE, "stored migration scientific source")
        old_execution, new_execution = only_allowed_difference(
            source["execution_source_sha256"], common.execution_hashes(),
            EXECUTION_FILE, "stored migration execution source")
        source_deltas.append(dict(
            root=source["root"],
            scientific_changed=[name for name in old_source if old_source[name] != new_source[name]],
            execution_changed=[name for name in old_execution if old_execution[name] != new_execution[name]],
        ))

    migration["contact_window_boundary_fix_v1"] = dict(
        reason="Reject EOS sessions absent from the solved elevation-valid half-open contact interval.",
        scientific_source_file=SCIENTIFIC_FILE,
        execution_source_file=EXECUTION_FILE,
        preparer_sha256=common.sha(Path(__file__).resolve()),
        source_deltas=source_deltas,
        imported_rows_are_retained_with_per_episode_provenance=True,
    )
    common.atomic_json(migration_path, migration)

    manifest = common.read_json(manifest_path)
    manifest["migration_sha256"] = common.sha(migration_path)
    common.atomic_json(manifest_path, manifest)

    print(json.dumps(dict(
        prepared_run=str(root),
        imported_episode_checkpoints=migration["imported_completed_episodes"],
        remaining_episodes=200 - migration["imported_completed_episodes"],
        migration_file=str(migration_path),
    ), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
