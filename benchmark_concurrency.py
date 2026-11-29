#!/usr/bin/env python3
"""Compare jobs per GPU on identical, short WikiText-2 training workloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from run_sweep import command, job


CONFIGS = (
    ('gru', 1024), ('transformer', 1024), ('stateleaky', 1024),
    ('gru', 2048), ('transformer', 2048), ('secondorder', 2048),
)
ORDERS = ((3, 2, 4), (4, 3, 2))


def workload():
    # Interleave model types and keep the same queue order for every trial.
    return [job(model, 'small', context, seed)
            for seed in (0, 1) for model, context in CONFIGS]


def run_trial(gpu, workers, phase, args, output):
    trial = output / f'gpu{gpu}_phase{phase}_workers{workers}'
    trial.mkdir()
    jobs = workload()
    runner_args = argparse.Namespace(
        out=str(trial), data='wikitext', cache_dir=str(args.cache_dir), data_dir=None,
        max_tokens=args.max_tokens, tokens_per_batch=32768, extra=['--eval_every', '100'],
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)

    def run_one(config):
        name = config['name']
        log = trial / f'{name}.log'
        with log.open('w') as stream:
            result = subprocess.run(command(config, runner_args), env=env, stdout=stream,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} exited {result.returncode}; see {log}')
        row = json.loads((trial / f'{name}.json').read_text())
        expected_steps = args.max_tokens // runner_args.tokens_per_batch
        if (row['steps_run'] != expected_steps or row['tokens_per_step'] != 32768
                or not math.isfinite(row['test_ppl'])):
            raise RuntimeError(f'Unexpected training result for {name}; see {log}')
        return row

    print(f'GPU {gpu}, phase {phase}: starting {len(jobs)} runs with {workers} workers', flush=True)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_one, jobs))
    elapsed = time.monotonic() - start
    tokens = sum(row['steps_run'] * row['tokens_per_step'] for row in rows)
    summary = dict(gpu=gpu, phase=phase, jobs_per_gpu=workers, runs=len(rows),
                   wall_s=elapsed, training_tokens=tokens, tokens_per_s=tokens / elapsed,
                   gru_median_step_ms=statistics.median(row['step_ms'] for row in rows
                                                        if row['model'] == 'gru'))
    (trial / 'trial.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'GPU {gpu}, {workers} workers: {elapsed:.1f}s, {tokens / elapsed:,.0f} tokens/s', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default='0,1', help='Two distinct CUDA device indices')
    parser.add_argument('--out', type=Path, default=Path('concurrency_benchmark'))
    parser.add_argument('--cache_dir', type=Path, default=Path('data_cache'))
    parser.add_argument('--max_tokens', type=int, default=4_000_000,
                        help='Short training budget per run (default: 4 million)')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    gpus = args.gpus.split(',')
    if len(gpus) != 2 or len(set(gpus)) != 2 or not all(g.isdigit() for g in gpus):
        parser.error('--gpus must contain two distinct device indices')
    # At least six steps for steady-state timing; at most four evaluations so
    # the training script's default early-stopping rule cannot cut a trial short.
    if not 6 <= args.max_tokens // 32768 <= 400:
        parser.error('--max_tokens must allow 6 to 400 complete steps')
    trials = list(zip(gpus, ORDERS))
    if args.dry_run:
        for gpu, order in trials:
            print(f'GPU {gpu}: workers {order}; {len(workload())} runs per trial')
        print('Workload:', ', '.join(config['name'] for config in workload()))
        return
    if not (args.cache_dir / 'wikitext2_bpe8192.pt').is_file():
        parser.error('WikiText-2 token cache is missing; prepare it with the project sweep first')
    if args.out.exists():
        parser.error(f'output directory already exists: {args.out}')
    args.out.mkdir(parents=True)

    def run_gpu(trial):
        gpu, order = trial
        return [run_trial(gpu, workers, phase, args, args.out)
                for phase, workers in enumerate(order, start=1)]

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [row for gpu_rows in pool.map(run_gpu, trials) for row in gpu_rows]
    baseline = {row['gpu']: row['wall_s'] for row in rows if row['jobs_per_gpu'] == 3}
    for row in rows:
        row['speedup_vs_3'] = baseline[row['gpu']] / row['wall_s']
    with (args.out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for workers in sorted(ORDERS[0]):
        speedups = [row['speedup_vs_3'] for row in rows if row['jobs_per_gpu'] == workers]
        print(f'{workers} workers: geometric mean speedup {statistics.geometric_mean(speedups):.3f}x '
              f'vs 3 ({", ".join(f"{value:.3f}x" for value in speedups)} by GPU)', flush=True)


if __name__ == '__main__':
    main()