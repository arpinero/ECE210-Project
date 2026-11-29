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
