from __future__ import annotations
import argparse
import json
from pathlib import Path

import check_transmission_701x5 as audit
import prepare_transmission_701x5 as base
from prepare_contactfix_701x5 import (
    EXECUTION_FILE,
    SCIENTIFIC_FILE,
    compatible_contactfix,
)
import transmission_accelerated_common as common

ROOT = common.ROOT

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()

    base.compatible = compatible_contactfix
    try:
        result = audit.validate(args.run_root, args.project_root)
        root = args.run_root.expanduser().resolve()
        migration = common.read_json(root / "migration.json")
        fix = migration.get("contact_window_boundary_fix_v1")
        require(isinstance(fix, dict), "Missing contact-boundary migration record")
        require(fix["scientific_source_file"] == SCIENTIFIC_FILE, "Wrong scientific-source exception")
        require(fix["execution_source_file"] == EXECUTION_FILE, "Wrong execution-source exception")
        preparer = args.project_root.resolve() / "scripts" / "prepare_contactfix_701x5.py"
        require(common.sha(preparer) == fix["preparer_sha256"], "Contact-fix preparer changed after migration")

        imported = len(migration.get("episode_files", {}))
        result["contact_boundary_fix"] = dict(
            imported_prepatch_episode_checkpoints=imported,
            postpatch_episode_checkpoints=200 - imported,
            provenance_file="migration.json",
        )
    except (KeyError, ValueError, OSError, TypeError, OverflowError) as error:
        parser.exit(1, f"NOT COMPLETE / CHECK FAILED: {error}\n")

    print("PASS: 40 jobs / 200 episodes; physical constraints, metrics, and contact-fix provenance verified.")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
