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
variant="${1:?variant required}"
case "$variant" in
  simbav2|twohot|twohot_10|twohot_mixed_reset|mlp_envs8192|mlp_relaxed_ppo|mlp_reset_dropped|mlp_horizon_gamma|mlp_fasttd3|mlp_fasttd3_v3|mlp_fasttd3_mixed_reset|mlp_fasttd3_gamma995|mlp_fasttd3_utd|mlp_cpo|mlp_relaxed_horizon|mlp_relaxed_horizon_wm|mlp_relaxed_horizon_bptt|mlp_relaxed_horizon_bptt_h1|mlp_relaxed_horizon_bptt_h2|mlp_relaxed_horizon_bptt_h4|twohot_mixed_reset_relaxed|twohot_mixed_reset_horizon|twohot_mixed_reset_relaxed_horizon|twohot_mixed_reset_relaxed_horizon_cpo|mlp_flashsac) ;;
  *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac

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

case "$variant" in
  mlp_envs8192)
    smoke_args=(task.env.numEnvs=96 train.params.config.max_epochs=2 train.params.config.save_frequency=1
      train.params.config.expl_coef_block_size=24 train.params.config.minibatch_size=384
      train.params.config.central_value_config.minibatch_size=384)
    full_args=(task.env.numEnvs=8192 train.params.config.max_epochs=5000)
    contract_ckpt=()
    ;;
  mlp_fasttd3)
    smoke_args=(task.env.numEnvs=96 train.params.config.max_epochs=2 train.params.config.save_frequency=1
      +fasttd3.batch_size=1024 +fasttd3.buffer_size=8192 +fasttd3.learning_starts=512 +fasttd3.num_updates=4 +fasttd3.actor_warmup_epochs=1)
    full_args=(task.env.numEnvs=4096 train.params.config.max_epochs=5000)
    contract_ckpt=()
    ;;
  mlp_fasttd3_v3|mlp_fasttd3_mixed_reset|mlp_fasttd3_gamma995|mlp_fasttd3_utd)
    smoke_args=(task.env.numEnvs=96 train.params.config.max_epochs=2 train.params.config.save_frequency=1
      ++fasttd3.batch_size=1024 ++fasttd3.buffer_size=8192 ++fasttd3.learning_starts=512 ++fasttd3.num_updates=8 ++fasttd3.actor_warmup_epochs=1)
    full_args=(task.env.numEnvs=4096 train.params.config.max_epochs=5000)
    contract_ckpt=()
    ;;
  mlp_flashsac)
    smoke_args=(task.env.numEnvs=96 train.params.config.max_epochs=2 train.params.config.save_frequency=1
      +flashsac.batch_size=1024 +flashsac.buffer_size=8192 +flashsac.learning_starts=512 +flashsac.num_updates=4 +flashsac.actor_warmup_epochs=1)
    full_args=(task.env.numEnvs=4096 train.params.config.max_epochs=5000)
    contract_ckpt=()
    ;;
  mlp_relaxed_horizon_bptt|mlp_relaxed_horizon_bptt_h1|mlp_relaxed_horizon_bptt_h2|mlp_relaxed_horizon_bptt_h4)
    smoke_args=(task.env.numEnvs=96 train.params.config.max_epochs=2 train.params.config.save_frequency=1
      train.params.config.expl_coef_block_size=16 train.params.config.minibatch_size=1536
      train.params.config.central_value_config.minibatch_size=1536
      ++train.params.config.wm_bptt_warmup_epochs=1 ++train.params.config.wm_bptt_max_wm_val_loss=1e9
      ++train.params.config.wm_bptt_batch_size=64)
    full_args=(task.env.numEnvs=24576 train.params.config.max_epochs=5000)
    contract_ckpt=(--checkpoint-root "$out/smoke")
    ;;
  *)
    smoke_args=(task.env.numEnvs=96 train.params.config.max_epochs=2 train.params.config.save_frequency=1
      train.params.config.expl_coef_block_size=16 train.params.config.minibatch_size=1536
      train.params.config.central_value_config.minibatch_size=1536)
    full_args=(task.env.numEnvs=24576 train.params.config.max_epochs=5000)
    contract_ckpt=(--checkpoint-root "$out/smoke")
    ;;
esac

# Verify the real GPU training path before consuming the full experiment budget.
"$python_bin" -u -m marker_ablations.train --variant "$variant" "${common[@]}" "${smoke_args[@]}" \
  "hydra.run.dir=$out/smoke" "+train.params.config.train_dir=$out/smoke/models" \
  > "$out/smoke.log" 2>&1
"$python_bin" scripts/check_isaacgym_marker.py --out "$out/contracts" \
  "${contract_ckpt[@]}" > "$out/contracts.log" 2>&1
test -f "$out/contracts/validation.json"
"$python_bin" -m unittest marker_ablations.test_ablations -v > "$out/unit-tests.log" 2>&1
"$python_bin" -m marker_ablations.verify --variant "$variant" --run "$out/smoke" > "$out/verify.log" 2>&1

train_started=$(date +%s)
"$python_bin" -u -m marker_ablations.train --variant "$variant" "${common[@]}" "${full_args[@]}" \
  "hydra.run.dir=$out/train" "+train.params.config.train_dir=$out/train/models"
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
