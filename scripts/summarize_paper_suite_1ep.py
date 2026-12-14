#!/usr/bin/env python
"""Table of the 1-episode paper suite: python scripts/summarize_paper_suite_1ep.py [dir]"""
import json, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/visibility_window_v1/evaluation/paper_suite_1ep")
ORDER = ["base", "global_uniform", "region_clustered", "event_burst", "coop_00", "coop_10",
         "coop_30", "coop_50", "density_025", "density_050", "density_100"]
rows = {}
for path in root.glob("*__*/n*.json"):
    if path.name.endswith(".progress.json"):
        continue
    model_seed, test = path.parent.name.split("__")
    model, seed = model_seed.rsplit("_seed", 1)
    d = json.loads(path.read_text())
    e = d["benchmark"]["episodes_detail"][0]
    fs = d["final_summary"]
    rows[(test, int(path.stem[1:]), model, int(seed))] = {
        "tasks": fs["config"]["num_tasks"], "done": e["completed_tasks"],
        "prio": e["total_priority_completed"], "coop": e["cooperative_completed_tasks"],
        "conf": e["total_conflicts"], "gconf": e["total_ground_conflicts"],
        "down_gb": e["downlinked_data_mb"] / 1000, "pend_gb": fs["pending_data_mb"] / 1000,
        "secs": d["benchmark"]["runtime"]["evaluation_wall_seconds"],
    }
print(f"{'test':17s} {'sats':>5s} {'model':12s} {'seed':>4s} {'tasks':>6s} {'done':>6s} {'priority':>9s} {'coop':>5s} "
      f"{'conflicts':>9s} {'gs-conf':>7s} {'downGB':>7s} {'pendGB':>7s} {'episode s':>9s}")
for key in sorted(rows, key=lambda k: (ORDER.index(k[0]), k[1], k[3], k[2])):
    r = rows[key]
    print(f"{key[0]:17s} {key[1]:5d} {key[2]:12s} {key[3]:4d} {r['tasks']:6d} {r['done']:6d} {r['prio']:9.0f} {r['coop']:5d} "
          f"{r['conf']:9d} {r['gconf']:7d} {r['down_gb']:7.2f} {r['pend_gb']:7.2f} {r['secs']:9.1f}")
print(f"\n{len(rows)}/56 tests finished")
