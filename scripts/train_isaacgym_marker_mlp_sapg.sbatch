#!/usr/bin/env bash
#SBATCH --job-name=gym-marker-mlp-sapg
#SBATCH --partition=fang
#SBATCH --account=fang
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/ps2338/simtoolreal/logs/gym-marker-mlp-sapg-%j.log
set -euo pipefail

repo=/home/ps2338/simtoolreal-gym-marker-mlp
runtime=/home/ps2338/.conda/envs/dexanytwist
python_bin=/home/ps2338/simtoolreal-gym-marker/.venv/bin/python
out="/home/ps2338/simtoolreal/outputs/isaacgym_marker_mlp_sapg_20261210/job-${SLURM_JOB_ID}"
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

common=(task=SimToolRealMarker train=SimToolRealMarkerSAPG '~train.params.network.rnn'
  train.params.config.name=0_gym_marker_mlp_sapg headless=true
  force_render=false capture_video=false wandb_activate=false seed=42
  hydra.job.chdir=true hydra.output_subdir=.hydra)

# Verify the real GPU training path before consuming the full experiment budget.
"$python_bin" -u isaacgymenvs/train.py "${common[@]}" task.env.numEnvs=96 \
  train.params.config.max_epochs=2 train.params.config.save_frequency=1 \
  train.params.config.expl_coef_block_size=16 train.params.config.minibatch_size=1536 \
  train.params.config.central_value_config.minibatch_size=1536 \
  "hydra.run.dir=$out/smoke" "+train.params.config.train_dir=$out/smoke/models" \
  > "$out/smoke.log" 2>&1
"$python_bin" scripts/check_isaacgym_marker.py --out "$out/contracts" \
  --checkpoint-root "$out/smoke" > "$out/contracts.log" 2>&1
test -f "$out/contracts/validation.json"
"$python_bin" scripts/check_marker_mlp_parity.py --out "$out/model-parity.json" \
  --checkpoint-root "$out/smoke" > "$out/model-parity.log" 2>&1

train_started=$(date +%s)
"$python_bin" -u isaacgymenvs/train.py "${common[@]}" task.env.numEnvs=24576 \
  train.params.config.max_epochs=40000 "hydra.run.dir=$out/train" \
  "+train.params.config.train_dir=$out/train/models"
train_finished=$(date +%s)
echo "$((train_finished-train_started))" > "$out/training_elapsed_seconds.txt"
"$python_bin" - "$out/train" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
paths=list(root.rglob('*ep_40000*.pth'))
assert paths, 'Final epoch-40000 checkpoint missing'
(root/'completed.json').write_text(json.dumps(dict(status='completed',epochs=40000,
    final_checkpoint=str(max(paths,key=lambda p:p.stat().st_mtime))),indent=2)+'\n')
PY
