#!/usr/bin/env python3
"""Evaluate the seven existing 100-episode window-input checkpoints; never train."""
from __future__ import annotations
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from run_window_ablation_100ep import (ROOT, PYTHON, SCENARIOS, CATALOG, METHODS,
    training_checkpoint, validate_checkpoint, digest, eval_complete, EVALUATION_DIR)

TRAIN_ROOT = ROOT.parent / 'window_ablation_runs_100ep'
DEFAULT_OUTPUT = ROOT.parent / 'window_ablation_multiscale'
PLANES = {128: 8, 256: 8, 1024: 32}
SEED, EVAL_SEED = 701, 3701
CATALOG_FILE = CATALOG / 'thousand_test_requests.csv'


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def output_path(root, method, scale):
    return root / 'evaluation' / method / f'seed_{SEED}' / f'n{scale}' / f'n{scale}.json'


def command(root, method, scale, tasks):
    return [str(PYTHON), '-u', str(ROOT / 'scripts/evaluate_marl.py'),
        '--checkpoint', str(training_checkpoint(TRAIN_ROOT, method, SEED)),
        '--output', str(output_path(root, method, scale)), '--satellites', str(scale),
        '--tasks', str(tasks), '--planes', str(PLANES[scale]), '--max-steps', '240',
        '--candidate-k', '24', '--neighbor-k', '6', '--ephemeris-cache', str(SCENARIOS / f'kepler_n{scale}.npz'),
        '--task-catalog', str(CATALOG_FILE), '--eval-task-layout', 'catalog', '--seed', str(EVAL_SEED),
        '--eval-episodes', '1', '--no-capture-frames', '--device', 'cuda']


def inspect_result(path, method, scale, tasks, expected_hashes, provenance=True):
    data = json.loads(path.read_text())
    c = data['env_config']; b = data['benchmark']; details = b['episodes_detail']
    cp = training_checkpoint(TRAIN_ROOT, method, SEED)
    checks = [data['status'] == 'complete', data['checkpoint'] == str(cp), data['checkpoint_episode'] == 100,
        c['num_satellites'] == scale, c['num_planes'] == PLANES[scale], c['num_tasks'] == tasks,
        c['max_steps'] == 240, c['step_duration_seconds'] == 30, c['visibility_window_input'] is True,
        c['ephemeris_cache_path'] == str(SCENARIOS / f'kepler_n{scale}.npz'),
        c['task_catalog_path'] == str(CATALOG_FILE), c['task_layout'] == 'catalog', len(data['tasks']) == tasks,
        b['episodes'] == 1, b['seed_start'] == EVAL_SEED, len(details) == 1,
        details[0]['seed'] == EVAL_SEED, details[0]['episode_steps'] == 240,
        (path.parent / 'schedule.csv').is_file()]
    r = details[0]
    counts = [r[k] for k in ('delivery_servable_tasks', 'observation_success_tasks', 'observation_and_downlink_success_tasks')]
    checks += [all(isinstance(x, int) and x >= 0 for x in counts), counts[2] <= counts[1] <= counts[0] <= tasks]
    if not all(checks):
        raise ValueError('evaluation metadata or count validation failed')
    if provenance:
        p = json.loads(path.with_suffix('.provenance.json').read_text())
        if (p['output_sha256'] != digest(path) or p['checkpoint_sha256'] != digest(cp)
            or p['scenario_sha256'] != expected_hashes[scale] or p['catalog_sha256'] != expected_hashes['catalog']):
            raise ValueError('evaluation provenance mismatch')
    return r


def summarize(root, methods, scales, tasks, hashes):
    fields = ['scale','scenario_tasks','method','training_seed','evaluation_seed','episodes','episode_steps',
              'servable_tasks','observed_tasks','delivered_tasks','delivered_over_servable_pct',
              'delivered_over_observed_pct','status','result']
    rows = []
    summary_scales = sorted([*scales, *([512] if tasks == 10000 else [])])
    for scale in summary_scales:
        for method in methods:
            path = (TRAIN_ROOT / EVALUATION_DIR / method / f'seed_{SEED}' / 'n512' / 'n512.json'
                    if scale == 512 else output_path(root, method, scale))
            row = dict(scale=scale, scenario_tasks=tasks, method=method, training_seed=SEED,
                       evaluation_seed=EVAL_SEED, episodes=1, episode_steps=240, status='pending', result=str(path))
            try:
                if scale == 512:
                    if not eval_complete(path, 512, method, SEED, TRAIN_ROOT):
                        raise ValueError('existing 512 evaluation failed provenance validation')
                    data = json.loads(path.read_text())
                    cfg = data['env_config']
                    if (cfg['task_catalog_path'] != str(CATALOG_FILE) or cfg['task_layout'] != 'catalog'
                        or cfg['ephemeris_cache_path'] != str(SCENARIOS / 'kepler_n512.npz')):
                        raise ValueError('existing 512 scenario differs')
                    r = data['benchmark']['episodes_detail'][0]
                else:
                    r = inspect_result(path, method, scale, tasks, hashes)
                s, o, d = (r[k] for k in ('delivery_servable_tasks','observation_success_tasks','observation_and_downlink_success_tasks'))
                if not (0 <= d <= o <= s <= tasks):
                    raise ValueError('invalid delivery counts')
                row.update(servable_tasks=s, observed_tasks=o, delivered_tasks=d,
                           delivered_over_servable_pct=100*d/s if s else '',
                           delivered_over_observed_pct=100*d/o if o else '', status='complete')
            except (OSError, KeyError, TypeError, ValueError) as e:
                if path.exists(): row['status'] = 'invalid: ' + str(e)
            rows.append(row)
    out = root / 'delivery_summary.csv'; tmp = out.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=int, default=10000)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--threads-per-job', type=int, default=2)
    parser.add_argument('--scales', default='128,256,1024')
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    methods = args.methods.split(','); scales = list(map(int, args.scales.split(','))); gpus = args.gpus.split(',')
    if (args.tasks < 1 or args.threads_per_job < 1 or not scales or len(set(scales)) != len(scales)
        or not set(scales) <= set(PLANES) or not methods or len(set(methods)) != len(methods)
        or not set(methods) <= set(METHODS) or not all(x.isdigit() for x in gpus) or len(set(gpus)) != len(gpus)):
        parser.error('invalid tasks, threads, scales, methods or GPU ids')
    root = args.output_root.resolve() / f'tasks{args.tasks}_seed701_eval3701_1episode'
    for method in methods:
        if not validate_checkpoint(training_checkpoint(TRAIN_ROOT, method, SEED), method, SEED):
            raise ValueError(f'missing or incomplete 100-episode checkpoint: {method}')
    import numpy as np
    hashes = {'catalog': digest(CATALOG_FILE)}
    with CATALOG_FILE.open(newline='') as f:
        catalog_rows = sum(1 for _ in csv.DictReader(f))
    if args.tasks > catalog_rows: raise ValueError(f'catalog has only {catalog_rows} rows')
    for scale in scales:
        path = SCENARIOS / f'kepler_n{scale}.npz'; hashes[scale] = digest(path)
        with np.load(path) as d:
            meta = json.loads(str(d['metadata_json']))
            if (meta['satellites'] != scale or meta['planes'] != PLANES[scale] or meta['max_steps'] != 240
                or meta['step_duration_seconds'] != 30 or d['position_eci_km'].shape[0] < 270
                or d['position_eci_km'].shape[1] != scale or len(set(d['plane_ids'])) != PLANES[scale]):
                raise ValueError(f'invalid scenario: {path}')
    if args.plan:
        for scale in scales:
            for method in methods: print(shlex.join(command(root, method, scale, args.tasks)))
        return
    root.mkdir(parents=True, exist_ok=True); (root / 'logs').mkdir(exist_ok=True)
    lock = (root / '.runner.lock').open('w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: raise SystemExit(f'Another runner is using {root}')
    atomic_json(root / 'run_config.json', dict(tasks=args.tasks, methods=methods, scales=scales,
        planes=PLANES, training_episodes=100, training_seed=SEED, evaluation_seed=EVAL_SEED,
        eval_episodes=1, max_steps=240, step_duration_seconds=30, catalog_sha256=hashes['catalog'],
        scenario_sha256={str(s): hashes[s] for s in scales}))
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads_per_job), MKL_NUM_THREADS=str(args.threads_per_job),
               OPENBLAS_NUM_THREADS=str(args.threads_per_job))
    def run(method, scale, gpu):
        output = output_path(root, method, scale); output.parent.mkdir(parents=True, exist_ok=True)
        cmd = command(root, method, scale, args.tasks); log = root / 'logs' / f'eval_{method}_n{scale}.log'
        jobenv = dict(env, CUDA_VISIBLE_DEVICES=gpu)
        print(f'START method={method} scale={scale} gpu={gpu} log={log}', flush=True)
        with log.open('a', buffering=1) as f:
            f.write(f'\nCUDA_VISIBLE_DEVICES={gpu}\nCOMMAND: {shlex.join(cmd)}\n')
            rc = subprocess.run(cmd, cwd=ROOT, env=jobenv, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc: raise RuntimeError(f'exit {rc}; log {log}')
        inspect_result(output, method, scale, args.tasks, hashes, provenance=False)
        cp = training_checkpoint(TRAIN_ROOT, method, SEED)
        atomic_json(output.with_suffix('.provenance.json'), dict(checkpoint=str(cp), checkpoint_episode=100,
            checkpoint_sha256=digest(cp), catalog_sha256=hashes['catalog'], scenario_sha256=hashes[scale], output_sha256=digest(output)))
        inspect_result(output, method, scale, args.tasks, hashes)
        print(f'COMPLETE method={method} scale={scale}', flush=True)
    pending = []
    for scale in scales:
        for method in methods:
            try: inspect_result(output_path(root, method, scale), method, scale, args.tasks, hashes)
            except (OSError, KeyError, TypeError, ValueError): pending.append((method, scale))
    summarize(root, methods, scales, args.tasks, hashes)
    failures = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        active = {}; available = list(gpus)
        while pending or active:
            while pending and available:
                method, scale = pending.pop(0); gpu = available.pop(0)
                active[pool.submit(run, method, scale, gpu)] = (method, scale, gpu)
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                method, scale, gpu = active.pop(future); available.append(gpu)
                try: future.result()
                except Exception as e:
                    failures.append((method, scale)); print(f'FAILED {method} n{scale}: {e}', flush=True)
                summarize(root, methods, scales, args.tasks, hashes)
    if failures: raise SystemExit(f'Failed jobs: {failures}; rerun to retry')
    print(f'All complete. Summary: {root / "delivery_summary.csv"}', flush=True)

if __name__ == '__main__': main()
