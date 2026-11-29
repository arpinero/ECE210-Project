#!/usr/bin/env python3
"""
Run the full experiment grid across all visible GPUs (resumable).

Models are small, so a single GPU is underused by one run. This launcher keeps
`--jobs_per_gpu` independent runs alive on each GPU instead of using DDP.

  python run_sweep.py --preset all --gpus 0,1 --jobs_per_gpu 3
  python run_sweep.py --preset scale --dry_run
  python run_sweep.py --preset smoke --data synthetic --gpus 0

Presets
  scale    : 5 models x {tiny, small, medium} at T=512
  context  : 5 models x small x T in {128,256,512,1024,2048}
  ablate   : secondorder {single, cascade, dual} and complex omega init {zero, uniform, log}, small, T in {512,1024}
  all      : union of the above (duplicates removed)
  smoke    : tiny, 1 seed, short budget, to verify the pipeline
Small configurations use --seeds_small seeds (default 3); everything else uses --seeds_other (default 1).
"""
import argparse
import itertools
import os
import queue
import subprocess
import sys
import threading
import time

MODELS = ["transformer", "gru", "stateleaky", "complex", "secondorder"]
CONTEXTS = [128, 256, 512, 1024, 2048]


def job(model, size, T, seed, **kw):
    var = kw.get("so_mode") if model == "secondorder" else kw.get("omega_init") if model == "complex" else None
    if model == "secondorder":
        kw.setdefault("so_mode", "dual")
        var = kw["so_mode"]
    if model == "complex":
        kw.setdefault("omega_init", "log")
        var = kw["omega_init"]
    name = f"{model}{'-' + var if var else ''}_{size}_T{T}_s{seed}"
    return dict(name=name, model=model, size=size, seq_len=T, seed=seed, **kw)


def build_jobs(preset, seeds_small, seeds_other):
    seeds = lambda size: range(seeds_small if size == "small" else seeds_other)
    jobs = []
    if preset == "smoke":
        return [job(m, "tiny", 128, 0) for m in MODELS]
    if preset in ("scale", "all"):
        for size, m in itertools.product(["tiny", "small", "medium"], MODELS):
            jobs += [job(m, size, 512, s) for s in seeds(size)]
    if preset in ("context", "all"):
        for T, m in itertools.product(CONTEXTS, MODELS):
            jobs += [job(m, "small", T, s) for s in seeds("small")]
    if preset in ("ablate", "all"):
        for T in (512, 1024):
            for s in seeds("small"):
                jobs += [job("secondorder", "small", T, s, so_mode=v) for v in ("single", "cascade", "dual")]
                jobs += [job("complex", "small", T, s, omega_init=v) for v in ("zero", "uniform", "log")]
    seen, out = set(), []
    for j in jobs:
        if j["name"] not in seen:
            seen.add(j["name"])
            out.append(j)
    # Large jobs first so the queue drains evenly.
    order = {"medium": 0, "small": 1, "tiny": 2}
    out.sort(key=lambda j: (order[j["size"]], -j["seq_len"]))
    return out


def command(j, args):
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "spiking_lm.py"),
           "--model", j["model"], "--size", j["size"], "--seq_len", str(j["seq_len"]), "--seed", str(j["seed"]),
           "--name", j["name"], "--out", args.out, "--data", args.data, "--cache_dir", args.cache_dir,
           "--max_tokens", str(args.max_tokens), "--tokens_per_batch", str(args.tokens_per_batch)]
    if args.data_dir:
        cmd += ["--data_dir", args.data_dir]
    if "so_mode" in j:
        cmd += ["--so_mode", j["so_mode"]]
    if "omega_init" in j:
        cmd += ["--omega_init", j["omega_init"]]
    return cmd + args.extra


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="all", choices=["scale", "context", "ablate", "all", "smoke"])
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--jobs_per_gpu", type=int, default=3)
    p.add_argument("--seeds_small", type=int, default=3)
    p.add_argument("--seeds_other", type=int, default=1)
    p.add_argument("--out", default="results")
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--data", default="wikitext")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--cache_dir", default="data_cache")
    p.add_argument("--max_tokens", type=int, default=40_000_000)
    p.add_argument("--tokens_per_batch", type=int, default=32768)
    p.add_argument("--dry_run", action="store_true")
    args, extra = p.parse_known_args()
    args.extra = extra  # forwarded verbatim to spiking_lm.py (e.g. --lr 5e-4)
    if args.preset == "smoke":
        args.max_tokens = min(args.max_tokens, 2_000_000)

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    jobs = [j for j in build_jobs(args.preset, args.seeds_small, args.seeds_other)
            if not os.path.exists(os.path.join(args.out, j["name"] + ".json"))]
    print(f"{len(jobs)} jobs to run (finished runs in '{args.out}' are skipped)")
    if args.dry_run:
        for j in jobs:
            print(" ".join(command(j, args)))
        return

    # Tokenize once up front so parallel workers do not race on the cache.
    if args.data == "wikitext":
        prep_args = ["--cache_dir", args.cache_dir] + (["--data_dir", args.data_dir] if args.data_dir else [])
        subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, %r); import spiking_lm as s; s.load_data(s.get_args(%r))"
                        % (os.path.dirname(os.path.abspath(__file__)), prep_args)], check=True)

    q = queue.Queue()
    for j in jobs:
        q.put(j)
    failures, lock = [], threading.Lock()

    def worker(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            t0 = time.time()
            with open(os.path.join(args.log_dir, j["name"] + ".log"), "w") as log:
                rc = subprocess.call(command(j, args), env=env, stdout=log, stderr=subprocess.STDOUT)
            with lock:
                print(f"[gpu {gpu}] {j['name']} {'ok' if rc == 0 else 'FAILED'} ({time.time() - t0:.0f}s), "
                      f"{q.qsize()} queued", flush=True)
                if rc:
                    failures.append(j["name"])

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus.split(",") for _ in range(args.jobs_per_gpu)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print("Finished.", "Failures: " + ", ".join(failures) if failures else "All jobs succeeded.")


if __name__ == "__main__":
    main()
