#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# Prefer the virtual environment's CUDA libraries over the system Torch build.
unset LD_LIBRARY_PATH
PYTHON="$PWD/.venv/bin/python"

if [[ -s torch-install.pid ]]; then
    read -r installer_pid < torch-install.pid
    while [[ $(ps -p "$installer_pid" -o args=) == *'pip --python .venv install'* ]]; do
        sleep 5
    done
fi

"$PYTHON" - <<'PY'
import torch

assert torch.__version__.startswith('2.10.0'), torch.__version__
assert torch.cuda.device_count() >= 2, torch.cuda.device_count()
for index in range(2):
    device = f'cuda:{index}'
    print(torch.__version__, torch.cuda.get_device_name(index), torch.ones(2, device=device).sum().item())
PY

"$PYTHON" -u spiking_lm.py --selftest --out selftest
"$PYTHON" -u run_sweep.py --preset smoke --gpus 0,1 --out smoke_results --log_dir smoke_logs
"$PYTHON" - <<'PY'
from pathlib import Path
from run_sweep import build_jobs

missing = [job['name'] for job in build_jobs('smoke', 3, 1)
           if not Path('smoke_results', job['name'] + '.json').is_file()]
if missing:
    raise SystemExit(f'Smoke check failed; results missing for: {", ".join(missing)}')
PY
"$PYTHON" -u analyze.py --results smoke_results --out smoke_figures > smoke_tables.md

"$PYTHON" -u run_sweep.py --preset all --gpus 0,1 --jobs_per_gpu 3
shopt -s nullglob
results=(results/*.json)
if (( ${#results[@]} > 0 )); then
    "$PYTHON" -u analyze.py --results results --out figures > tables.md
fi
"$PYTHON" - <<'PY'
import json
import math
from pathlib import Path
from run_sweep import build_jobs

jobs = build_jobs('all', 3, 1)
missing = []
for job in jobs:
    path = Path('results', job['name'] + '.json')
    if not path.is_file():
        missing.append(job['name'])
        continue
    result = json.loads(path.read_text())
    if not all(math.isfinite(result[key]) for key in ('val_ppl', 'test_ppl')):
        raise SystemExit(f'Non-finite perplexity in {path}')
print(f'Full sweep results: {len(jobs) - len(missing)}/{len(jobs)}')
if missing:
    raise SystemExit(f'Missing: {", ".join(missing)}')
PY