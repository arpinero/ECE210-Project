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
