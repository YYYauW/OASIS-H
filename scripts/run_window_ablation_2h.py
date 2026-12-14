#!/usr/bin/env python3
"""Resume-capable 512-satellite, 2-hour window-input ablation runner.

Outputs and new checkpoints stay under --run-root. Existing window-input full
checkpoints are read-only. All evaluation jobs share the same held-out seeds.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
from queue import Queue
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path('/home/yw/miniconda3/envs/satmarl/bin/python')
EXISTING = Path('/home/yw/SatMARL_viswin/runs/visibility_window_v1/training/full')
SCENARIOS = Path('/home/yw/SatMARL/runs/thousand_paper_shared/scenario')
SCENARIO = SCENARIOS / 'kepler_n512.npz'
CATALOG = Path('/home/yw/SatMARL/runs/thousand_paper_suite/catalogs')
METHOD_FLAGS = {
    'no_duration_correction': ['--no-opportunity-gae'],
    'no_opportunity_balance': ['--no-opportunity-balancing', '--no-semantic-opportunity-balancing'],
    'no_factor_messages': ['--no-graph-factor-messages'],
    'no_factorized_critic': ['--no-factorized-critic'],
    'no_learned_bids': ['--no-learned-resource-bids'],
    'no_weak_mean_field': ['--no-weak-mean-field'],
}
METHODS = ['full', *METHOD_FLAGS]
SEEDS = (701,)
TRAIN_EPISODES = 300
EVAL_EPISODES = 1
EVAL_SEED = 3701
SCALES = {512: (16, 10000)}
EVALUATION_DIR = 'evaluation_n512_tasks10000_seed701_1episode'
SUMMARY_DIR = 'summary_n512_tasks10000_seed701_1episode'
DEFAULT_RUN_ROOT = ROOT.parent / 'window_ablation_runs'


def training_checkpoint(root: Path, method: str, seed: int) -> Path:
    if method == 'full':
        return EXISTING / f'seed_{seed}' / 'checkpoints/latest.pt'
    return root / 'training' / method / f'seed_{seed}' / 'checkpoints/latest.pt'


def checkpoint(root: Path, method: str, seed: int) -> Path:
    path = training_checkpoint(root, method, seed)
    if method == 'full':
        return path
    import torch
    latest = torch.load(path, map_location='cpu', weights_only=False)
    state = latest['metrics']['early_stopping']
    best_episode = state.get('best_episode')
    if not isinstance(best_episode, int) or best_episode < 100:
        raise ValueError(f'No best reward checkpoint recorded in {path}')
    best = path.parent / f'best_reward_{best_episode:04d}.pt'
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def train_command(root: Path, method: str, seed: int, device: str) -> list[str]:
    run_dir = root / 'training' / method / f'seed_{seed}'
    args = [str(PYTHON), '-u', str(ROOT / 'scripts/train_oasis.py'),
        '--architecture', 'hierarchical_coalition_graph', '--coalition-reservations',
        '--weak-mean-field', '--factorized-critic', '--graph-factor-messages',
        '--learned-resource-bids', '--opportunity-gae', '--opportunity-balancing',
        '--reservation-ttl-steps', '2',
        '--satellites', '512', '--tasks', '24576', '--planes', '16',
        '--max-steps', '240', '--step-duration-seconds', '30',
        '--candidate-k', '24', '--neighbor-k', '6', '--planning-lookahead-steps', '30',
        '--point-observation-seconds', '5', '--fov-deg', '45', '--max-off-nadir-deg', '45',
        '--min-task-window', '8', '--max-task-window', '32',
        '--cooperative-observers-min', '2', '--cooperative-observers-max', '5',
        '--task-layout', 'catalog', '--ephemeris-cache', str(SCENARIO),
        '--task-catalog', str(CATALOG / 'thousand_train_requests.csv'),
        '--episodes', str(TRAIN_EPISODES), '--seed', str(seed), '--scenario-seed-cycle', '0',
        '--hidden-dim', '128', '--checkpoint-every', '10', '--run-dir', str(run_dir),
        '--early-stop-patience', '3', '--early-stop-min-episodes', '100',
        '--early-stop-interval', '20', '--early-stop-window', '20', '--early-stop-min-delta', '0',
        '--device', device, '--visibility-window-input', '--semantic-opportunity-balancing',
        '--no-adaptive-curriculum', '--min-decision-samples', '4096',
        '--max-buffered-episodes', '2', '--minibatch-size', '2048',
        '--progress-every-steps', '10', '--tensorboard', '--resume']
    return args + METHOD_FLAGS[method]


def eval_command(root: Path, method: str, seed: int, scale: int, device: str, *, plan: bool = False) -> list[str]:
    output = root / EVALUATION_DIR / method / f'seed_{seed}' / f'n{scale}' / f'n{scale}.json'
    planes, tasks = SCALES[scale]
    eval_seed = EVAL_SEED
    return [str(PYTHON), '-u', str(ROOT / 'scripts/evaluate_marl.py'),
        '--checkpoint', str(training_checkpoint(root, method, seed).parent / 'best_reward_SELECTED.pt'
                            if plan and method != 'full' else checkpoint(root, method, seed)), '--output', str(output),
        '--satellites', str(scale), '--tasks', str(tasks), '--planes', str(planes),
        '--max-steps', '240', '--candidate-k', '24', '--neighbor-k', '6',
        '--ephemeris-cache', str(SCENARIOS / f'kepler_n{scale}.npz'), '--task-catalog', str(CATALOG / 'thousand_test_requests.csv'),
        '--eval-task-layout', 'catalog', '--seed', str(eval_seed),
        '--eval-episodes', str(EVAL_EPISODES), '--no-capture-frames', '--device', device]


def validate_checkpoint(path: Path, method: str, seed: int) -> bool:
    if not path.exists():
        return False
    import torch
    cp = torch.load(path, map_location='cpu', weights_only=False)
    m = cp['metrics']
    a = m['args']
    required = {'seed': seed, 'visibility_window_input': True, 'max_steps': 240,
                'step_duration_seconds': 30.0, 'satellites': 512, 'tasks': 24576,
                'episodes': 300, 'architecture': 'hierarchical_coalition_graph'}
    expected_variant = {'no_duration_correction': ('opportunity_gae',),
        'no_opportunity_balance': ('opportunity_balancing', 'semantic_opportunity_balancing'),
        'no_factor_messages': ('graph_factor_messages',),
        'no_factorized_critic': ('factorized_critic',),
        'no_learned_bids': ('learned_resource_bids',),
        'no_weak_mean_field': ('weak_mean_field',)}
    required.update({k: True for k in ('coalition_reservations', 'opportunity_gae',
        'opportunity_balancing', 'semantic_opportunity_balancing', 'graph_factor_messages',
        'factorized_critic', 'learned_resource_bids', 'weak_mean_field')})
    for key in expected_variant.get(method, ()):
        required[key] = False
    bad = {k: (a.get(k), v) for k, v in required.items() if a.get(k) != v}
    if bad:
        raise ValueError(f'Incompatible checkpoint {path}: {bad}')
    if method == 'full':
        return int(m.get('episode', 0)) >= TRAIN_EPISODES
    state = m.get('early_stopping') or {}
    episode = int(m.get('episode', 0))
    if not ((m.get('status') == 'early_stopped' and state.get('reason') == 'no_improvement')
            or (m.get('status') == 'complete' and episode >= TRAIN_EPISODES
                and state.get('reason') == 'max_episodes')):
        return False
    if state.get('stopped_episode') != episode or not isinstance(state.get('best_episode'), int):
        raise ValueError(f'Invalid early stopping state in {path}')
    best_path = path.parent / f"best_reward_{state['best_episode']:04d}.pt"
    if not best_path.is_file():
        raise FileNotFoundError(best_path)
    best = torch.load(best_path, map_location='cpu', weights_only=False)
    if best.get('metrics', {}).get('episode') != state['best_episode']:
        raise ValueError(f'Best checkpoint episode mismatch in {best_path}')
    return True


def eval_complete(path: Path, scale: int) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
        b = data['benchmark']
        return (scale in SCALES and data['status'] == 'complete'
                and data['env_config']['num_satellites'] == scale
                and data['env_config']['num_tasks'] == SCALES[scale][1]
                and data['env_config']['num_planes'] == SCALES[scale][0]
                and data['env_config']['step_duration_seconds'] == 30
                and data['env_config']['max_steps'] == 240
                and len(data['tasks']) == SCALES[scale][1]
                and b['episodes'] == EVAL_EPISODES
                and b['seed_start'] == EVAL_SEED and len(b['episodes_detail']) == EVAL_EPISODES
                and [r.get('seed') for r in b['episodes_detail']] == list(range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES))
                and all(r.get('episode_steps') == 240 and all(k in r for k in (
                    'delivery_servable_tasks', 'observation_success_tasks',
                    'observation_and_downlink_success_tasks')) for r in b['episodes_detail']))
    except (KeyError, TypeError, ValueError):
        return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['plan', 'train', 'evaluate-ready', 'all'], default='plan')
    p.add_argument('--run-root', type=Path, default=DEFAULT_RUN_ROOT)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--threads-per-job', type=int, default=2)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--gpus', default='0,1', help='Physical CUDA device ids, one job per id')
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    a = p.parse_args()
    root = a.run_root.resolve()
    methods = a.methods.split(',')
    seeds = tuple(int(seed) for seed in a.seeds.split(','))
    if not set(methods) <= set(METHODS) or not set(seeds) <= set(SEEDS):
        p.error('Unknown method or seed')
    if a.jobs < 1 or a.threads_per_job < 1:
        p.error('jobs and threads-per-job must be positive')
    gpu_ids = a.gpus.split(',') if a.device == 'cuda' else []
    if a.device == 'cuda' and (not all(x.isdigit() for x in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids)):
        p.error('gpus must be distinct comma-separated physical device ids')
    for path in [PYTHON, *(SCENARIOS / f'kepler_n{n}.npz' for n in SCALES), CATALOG / 'thousand_train_requests.csv', CATALOG / 'thousand_test_requests.csv']:
        if not path.exists():
            raise FileNotFoundError(path)
    for seed in SEEDS:
        if not validate_checkpoint(training_checkpoint(root, 'full', seed), 'full', seed):
            raise ValueError(f'Window full seed {seed} has not completed training')
    if a.phase == 'plan':
        for method in methods:
            for seed in seeds:
                if method != 'full':
                    print('TRAIN', method, seed, shlex.join(train_command(root, method, seed, a.device)))
                for scale in SCALES:
                    print('EVAL ', method, seed, scale, shlex.join(eval_command(root, method, seed, scale, a.device, plan=True)))
        return
    root.mkdir(parents=True, exist_ok=True)
    (root / 'logs').mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads_per_job), MKL_NUM_THREADS=str(a.threads_per_job), OPENBLAS_NUM_THREADS=str(a.threads_per_job))
    gpu_queue = Queue()
    for gpu in gpu_ids:
        gpu_queue.put(gpu)
    def execute(job):
        phase, method, seed, scale, cmd = job
        log_path = root / 'logs' / f'{phase}_{method}_{seed}_{scale}.log'
        gpu = gpu_queue.get() if a.device == 'cuda' else None
        job_env = dict(env, CUDA_VISIBLE_DEVICES=gpu or '')
        print(f'START {phase} {method} seed={seed} scale={scale} gpu={gpu} log={log_path}', flush=True)
        try:
            with log_path.open('a', buffering=1) as log:
                log.write(f'\nCUDA_VISIBLE_DEVICES={gpu}\nCOMMAND: ' + shlex.join(cmd) + '\n')
                rc = subprocess.run(cmd, cwd=ROOT, env=job_env, stdout=log, stderr=subprocess.STDOUT).returncode
        finally:
            if gpu is not None:
                gpu_queue.put(gpu)
        print(f'END {phase} {method} seed={seed} exit={rc}', flush=True)
        return rc
    def run(jobs):
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            results = [f.result() for f in as_completed([pool.submit(execute, j) for j in jobs])]
        if any(results):
            raise SystemExit(f'{sum(bool(v) for v in results)} job(s) failed; check logs and rerun')
    def evaluation_jobs(method, seed):
        jobs = []
        for scale in SCALES:
            output = root / EVALUATION_DIR / method / f'seed_{seed}' / f'n{scale}' / f'n{scale}.json'
            if not eval_complete(output, scale):
                jobs.append(('evaluate', method, seed, scale, eval_command(root, method, seed, scale, a.device)))
        return jobs
    def summarize():
        cmd = [str(PYTHON), str(ROOT / 'scripts/summarize_delivery_ablation.py'),
            '--input-dir', str(root), '--output-dir', str(root / SUMMARY_DIR),
            '--methods', *methods, '--seeds', *map(str, seeds)]
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    if a.phase == 'all':
        full_512, train_jobs, other_jobs = [], [], []
        for method in methods:
            for seed in seeds:
                if validate_checkpoint(training_checkpoint(root, method, seed), method, seed):
                    for job in evaluation_jobs(method, seed):
                        (full_512 if method == 'full' and job[3] == 512 else other_jobs).append(job)
                else:
                    train_jobs.append(('train', method, seed, 512, train_command(root, method, seed, a.device)))
        # Start full n512 and training together, then give newly trained variants
        # evaluation priority; all jobs share the same per-GPU semaphore.
        ready = []
        if full_512: ready.append(full_512.pop(0))
        if train_jobs: ready.append(train_jobs.pop(0))
        ready.extend(full_512 + train_jobs + other_jobs)
        failures = []
        concurrency = min(a.jobs, len(gpu_ids)) if a.device == 'cuda' else a.jobs
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            active = {}
            while ready or active:
                while ready and len(active) < concurrency:
                    job = ready.pop(0)
                    active[pool.submit(execute, job)] = job
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    job = active.pop(future)
                    phase, method, seed, scale, _ = job
                    rc = future.result()
                    if rc:
                        failures.append(job[:4])
                    elif phase == 'train':
                        if not validate_checkpoint(training_checkpoint(root, method, seed), method, seed):
                            failures.append(job[:4])
                        else:
                            ready[0:0] = evaluation_jobs(method, seed)
                    else:
                        path = root / EVALUATION_DIR / method / f'seed_{seed}' / f'n{scale}' / f'n{scale}.json'
                        if not eval_complete(path, scale):
                            failures.append(job[:4])
                        summarize()
        summarize()
        if failures:
            raise SystemExit(f'Failed jobs: {failures}; inspect logs and rerun')
    if a.phase == 'train':
        jobs = []
        for method in (m for m in methods if m != 'full'):
            for seed in seeds:
                if not validate_checkpoint(training_checkpoint(root, method, seed), method, seed):
                    jobs.append(('train', method, seed, 512, train_command(root, method, seed, a.device)))
        run(jobs)
    if a.phase == 'evaluate-ready':
        jobs = []
        for method in methods:
            for seed in seeds:
                if validate_checkpoint(training_checkpoint(root, method, seed), method, seed):
                    for scale in SCALES:
                        output = root / EVALUATION_DIR / method / f'seed_{seed}' / f'n{scale}' / f'n{scale}.json'
                        if not eval_complete(output, scale):
                            jobs.append(('evaluate', method, seed, scale, eval_command(root, method, seed, scale, a.device)))
                else:
                    print(f'SKIP untrained {method} seed={seed}', flush=True)
        run(jobs)
        summarize()

if __name__ == '__main__':
    main()
