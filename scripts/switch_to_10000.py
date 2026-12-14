#!/home/yw/miniconda3/envs/satmarl/bin/python
"""Preserve the current training checkpoint and start the 10,000-task queue."""
from pathlib import Path
import os, signal, time
import torch

old_scheduler, old_trainer = 1373008, 1373118
root = Path('/home/yw/Documents/Codex/2026-12-07/daor')
run = root / 'work/window_ablation_runs'
checkpoint = run / 'training/no_duration_correction/seed_701/checkpoints/latest.pt'

def command(pid):
    try: return Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError: return ''

def is_alive(pid):
    try:
        status = Path(f'/proc/{pid}/status').read_text()
        return 'State:\tZ' not in status
    except FileNotFoundError: return False

if 'run_window_ablation_2h.py' not in command(old_scheduler):
    raise RuntimeError('Old scheduler is not the expected process')
if 'train_oasis.py' not in command(old_trainer):
    raise RuntimeError('Old trainer is not the expected process')
print('Waiting for checkpoint at episode 20 before switching...', flush=True)
while True:
    if not is_alive(old_trainer):
        print('Previous trainer has exited; resuming from its latest checkpoint.', flush=True)
        break
    try:
        c = torch.load(checkpoint, map_location='cpu', weights_only=False)
        episode = int(c['metrics']['episode'])
        if episode >= 20:
            print(f'Checkpoint episode {episode} verified.', flush=True)
            break
    except (OSError, KeyError, RuntimeError, EOFError, ValueError):
        pass
    time.sleep(10)
if 'run_window_ablation_2h.py' not in command(old_scheduler):
    raise RuntimeError('Scheduler identity changed; stopping to avoid duplicate jobs')
os.kill(old_scheduler, signal.SIGKILL)
if is_alive(old_trainer):
    if 'train_oasis.py' not in command(old_trainer):
        raise RuntimeError('Trainer identity changed; stopping')
    os.kill(old_trainer, signal.SIGTERM)
    for _ in range(60):
        if not is_alive(old_trainer): break
        time.sleep(1)
    else: raise RuntimeError('Trainer did not stop; refusing to start duplicate training')
print('Old queue stopped; starting 512-satellite, 10,000-task queue.', flush=True)
python = '/home/yw/miniconda3/envs/satmarl/bin/python'
script = str(root / 'work/window_ablation_project/scripts/run_window_ablation_2h.py')
os.chdir(root)
os.execv(python, [python, '-u', script, '--phase', 'all', '--device', 'cuda',
                   '--gpus', '0,1', '--jobs', '2', '--threads-per-job', '2'])
