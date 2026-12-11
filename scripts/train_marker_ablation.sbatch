#!/usr/bin/env bash
#SBATCH --job-name=marker-ablation
#SBATCH --partition=fang
#SBATCH --account=fang
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/ps2338/simtoolreal/logs/marker-ablation-%j.log
set -euo pipefail

repo=/home/ps2338/simtoolreal-marker-ablations
runtime=/home/ps2338/.conda/envs/dexanytwist
python_bin=/home/ps2338/simtoolreal-gym-marker/.venv/bin/python
variant="${1:?simbav2, twohot, twohot_10, or twohot_mixed_reset}"
[[ "$variant" == simbav2 || "$variant" == twohot || "$variant" == twohot_10 || "$variant" == twohot_mixed_reset ]] || exit 2
out="/home/ps2338/simtoolreal/outputs/isaacgym_marker_ablations_20261211/${variant}-${SLURM_JOB_ID}"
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

common=(headless=true
  force_render=false capture_video=false wandb_activate=false seed=42
  hydra.job.chdir=true hydra.output_subdir=.hydra)

# Verify the real GPU training path before consuming the full experiment budget.
"$python_bin" -u -m marker_ablations.train --variant "$variant" "${common[@]}" task.env.numEnvs=96 \
  train.params.config.max_epochs=2 train.params.config.save_frequency=1 \
  train.params.config.expl_coef_block_size=16 train.params.config.minibatch_size=1536 \
  train.params.config.central_value_config.minibatch_size=1536 \
  "hydra.run.dir=$out/smoke" "+train.params.config.train_dir=$out/smoke/models" \
  > "$out/smoke.log" 2>&1
"$python_bin" scripts/check_isaacgym_marker.py --out "$out/contracts" \
  --checkpoint-root "$out/smoke" > "$out/contracts.log" 2>&1
test -f "$out/contracts/validation.json"
"$python_bin" -m unittest marker_ablations.test_ablations -v > "$out/unit-tests.log" 2>&1
"$python_bin" -m marker_ablations.verify --variant "$variant" --run "$out/smoke" > "$out/verify.log" 2>&1

train_started=$(date +%s)
"$python_bin" -u -m marker_ablations.train --variant "$variant" "${common[@]}" task.env.numEnvs=24576 \
  train.params.config.max_epochs=5000 "hydra.run.dir=$out/train" \
  "+train.params.config.train_dir=$out/train/models"
train_finished=$(date +%s)
echo "$((train_finished-train_started))" > "$out/training_elapsed_seconds.txt"
"$python_bin" - "$out/train" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
paths=list(root.rglob('*ep_5000*.pth'))
assert paths, 'Final epoch-5000 checkpoint missing'
(root/'completed.json').write_text(json.dumps(dict(status='completed',epochs=5000,
    final_checkpoint=str(max(paths,key=lambda p:p.stat().st_mtime))),indent=2)+'\n')
PY
