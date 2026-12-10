#!/usr/bin/env bash
#SBATCH --job-name=gym-full-mlp-sapg
#SBATCH --partition=fang
#SBATCH --account=fang
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=90-00:00:00
#SBATCH --output=/home/ps2338/simtoolreal/logs/gym-full-mlp-sapg-%j.log
set -euo pipefail
repo=/home/ps2338/simtoolreal-gym-full-mlp
runtime=/home/ps2338/.conda/envs/dexanytwist
python_bin="$repo/.venv/bin/python"
out="/home/ps2338/simtoolreal/outputs/isaacgym_full_mlp_sapg_20261211/job-${SLURM_JOB_ID}"
mkdir -p "$out/tmp" "$out/torch_extensions"
cd "$repo"
export PATH="$runtime/bin:$PATH"
export LD_LIBRARY_PATH="$runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$runtime/include${CPATH:+:$CPATH}"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export PYTHONPATH="$repo:$repo/rl_games${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$out/tmp" TORCH_EXTENSIONS_DIR="$out/torch_extensions"
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4
git rev-parse HEAD > "$out/git_commit.txt"
nvidia-smi > "$out/gpu.txt"
"$python_bin" -m pip freeze > "$out/python_packages.txt"

"$python_bin" -u scripts/train_full_mlp_sapg.py --smoke --out "$out/smoke" > "$out/smoke.log" 2>&1
"$python_bin" scripts/check_full_mlp_sapg.py --out "$out/validation" \
  --checkpoint-root "$out/smoke" > "$out/validation.log" 2>&1
test -f "$out/validation/validation.json"

started=$(date +%s)
"$python_bin" -u scripts/train_full_mlp_sapg.py --out "$out/train"
finished=$(date +%s)
echo "$((finished-started))" > "$out/training_elapsed_seconds.txt"
"$python_bin" - "$out/train" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
proof=json.loads((r/'launch.json').read_text())
expected=proof['epochs']
paths=list(r.rglob('*ep_'+str(expected)+'*.pth'))
assert paths, 'Final official-budget checkpoint missing'
(r/'completed.json').write_text(json.dumps(dict(status='completed',epochs=expected,
    final_checkpoint=str(max(paths,key=lambda p:p.stat().st_mtime))),indent=2)+'\n')
PY
