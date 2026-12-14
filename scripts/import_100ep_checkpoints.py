#!/usr/bin/env python3
"""Copy legacy snapshots only after the old trainers have stopped."""
from pathlib import Path
import shutil
import json
import torch
from run_window_ablation_100ep import LEGACY_ROOT, DEFAULT_RUN_ROOT, training_checkpoint, validate_checkpoint, digest

for method in ('no_duration_correction', 'no_opportunity_balance'):
    old = LEGACY_ROOT / 'training' / method / 'seed_701' / 'checkpoints'
    candidates = ([old / 'best_reward_0100.pt'] if method == 'no_duration_correction'
                  else [old / 'best_reward_0100.pt', old / 'latest.pt'])
    source = next((p for p in candidates if p.exists()), None)
    if source is None:
        raise FileNotFoundError(f'No snapshot found for {method}')
    state = torch.load(source, map_location='cpu', weights_only=False)['metrics']
    ep = int(state['episode'])
    if not 0 < ep <= 100 or (method == 'no_duration_correction' and ep != 100):
        raise ValueError(f'Wrong source episode {ep}: {source}')
    dest = training_checkpoint(DEFAULT_RUN_ROOT, method, 701)
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite existing checkpoint {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_hash = digest(source)
    shutil.copy2(source, dest)
    if src_hash != digest(source) or src_hash != digest(dest):
        dest.unlink()
        raise RuntimeError(f'Source changed during copy: {source}')
    validate_checkpoint(dest, method, 701)
    dest.with_suffix('.import.json').write_text(json.dumps({'source': str(source), 'source_sha256': src_hash, 'episode': ep}, indent=2))
    print(f'{method}: copied exact checkpoint at episode {ep} from {source} to {dest}')
