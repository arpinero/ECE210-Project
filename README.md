# Spiking LM on WikiText-2 (ECE 210)

Setup
    pip install -r requirements.txt
    python spiking_lm.py --selftest            # kernel/recurrence equivalence, causality, parameter matching

Smoke run (about a minute), then the full grid on both GPUs
    python run_sweep.py --preset smoke --gpus 0,1
    python run_sweep.py --preset all --gpus 0,1 --jobs_per_gpu 3
    python analyze.py --results results --out figures

Offline data: download WikiText-2 raw and pass --data_dir <folder with wiki.{train,valid,test}.raw>.
Single run: python spiking_lm.py --model secondorder --so_mode dual --size small --seq_len 512 --seed 0
Runs are resumable: finished results/*.json files are skipped. Extra flags to run_sweep.py are forwarded to spiking_lm.py.

## Two-GPU benchmark and run log

`collect_project_data.sh` uses `.venv/bin/python` and expects PyTorch 2.10.0
with a CUDA build that supports the two local GPUs, plus the other project
dependencies. It runs the self-test, the five smoke jobs, then the full sweep
and analysis. Launch it with `nohup bash collect_project_data.sh > project_run.log 2>&1 &`
from the repository root, but only when no sweep is already running.

From the repository root, run `tail -n 20 project_run.log` for a snapshot, or
`tail -n 20 -f project_run.log` to follow progress (Ctrl+C stops only `tail`).
Per-run logs are in `logs/`; completed runs write JSON to `results/`. The
full-sweep analysis writes `figures/summary.csv` and the figures after the jobs
finish. These generated files and the local datasets are ignored by Git.

`reports/wikitext2-smoke.csv` is the verified five-model smoke snapshot from
the NVIDIA GB300 run (tiny models, context 128, seed 0, 61 training steps).
It verifies the pipeline; it is not the full benchmark.

The completed 109-run sweep is archived in Git as an explicit exception to
the generated-output ignore rules. See [the findings and recommended next
experiments](reports/wikitext2-full-analysis.md), [the aggregate tables](tables.md),
and [the full results CSV](figures/summary.csv). Use separate output directories
for new experiments to preserve the archived snapshot.

## GPU concurrency benchmark

With both GPUs idle and the WikiText-2 token cache already prepared, run
`env -u LD_LIBRARY_PATH OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -u benchmark_concurrency.py`.
Each GPU trials 2, 3, and 4 workers in a different order. Every trial uses
the same 12 runs (two seeds across six GRU, Transformer, and spiking
configurations at contexts 1,024 and 2,048). Batch size stays at 32,768
tokens; the default budget is shortened to about 4 million training tokens
per run for this throughput test. Its scores are not full-sweep results.
Compare batch wall time and speedup versus 3 workers on the same GPU in
`concurrency_benchmark/summary.csv`. Use `--out` with a fresh directory to
repeat the benchmark.
