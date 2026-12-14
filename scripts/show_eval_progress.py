#!/usr/bin/env python
"""Show live progress of an evaluation folder: python scripts/show_eval_progress.py <dir>"""
import json, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/visibility_window_v1/evaluation/local_test_gap60s")
rows = sorted(root.glob("*/n*.json.progress.json"), key=lambda p: (p.parent.name, int(p.name.split(".")[0][1:])))
print(f"{'model':26s} {'scale':>6s} {'progress':28s} {'episodes':>9s} {'elapsed':>8s} {'ETA':>8s} {'mean done':>10s}  status")
for path in rows:
    p = json.loads(path.read_text())
    out = path.with_name(path.name.replace(".progress.json", ""))
    finished = out.exists() and '"status": "complete"' in out.read_text()[:400]
    frac = 1.0 if finished else p["fraction"]
    bar = "#" * int(frac * 20) + "." * (20 - int(frac * 20))
    fmt = lambda s: "-" if s is None else f"{s / 60:.0f}m"
    print(f"{path.parent.name:26s} {out.stem:>6s} [{bar}] {frac * 100:4.0f}% "
          f"{p['episodes_done']:>4d}/{p['episodes_total']:<4d} {fmt(p['elapsed_seconds']):>8s} "
          f"{'-' if finished else fmt(p['eta_seconds']):>8s} {str(p['mean_completed_tasks']):>10s}  "
          f"{'done' if finished else 'running'}")
if not rows:
    print("no runs started yet in", root)
