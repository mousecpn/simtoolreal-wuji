# Full-object SimToolReal SAPG with a feedforward actor

2026-12-11. Official baseline: `origin/main`, commit `313d5aea1f507c6cfe097b672b62945d7b0bbff5` of tylerlum/simtoolreal. This branch starts directly from that commit. Earlier marker experiments and their extended rl_games files are not used as its source baseline.

`scripts/train_full_mlp_sapg.py` captures the command produced by the unmodified `isaacgymenvs/launch_training.py` with default LaunchTrainingArgs. It resolves that configuration and proves that removing `train.params.network.rnn` changes no other task or learning parameter. Official task, reward/reset/action/observation code, configs, generator and vendored rl_games remain unmodified.

The actor is a feedforward ELU MLP [1024,1024,512,512], with the original learned condition embedding and conditional Gaussian action head. There is no actor LSTM or recurrent LayerNorm. The central critic remains its original MLP. Actor input: 140 observations plus 32 learned condition dimensions; actions: 29; critic input: 162 privileged observations plus condition embedding.

## Official production settings

| Setting | Value |
|---|---|
| Backend / algorithm | Original Isaac Gym Preview 4 / native SAPG |
| Environments / blocks / block size | 24,576 / 6 / 4,096 |
| Seed | 0, official launcher default |
| Training limit | 1,000,000 epochs, official config maximum |
| Rollout / sequence length | 16 / 16 (MLP path has no recurrent state) |
| Minibatch / mini-epochs | 98,304 / 2 |
| Learning rate | 1e-4, native adaptive schedule |
| Precision | Original FP16 AMP + gradient scaler |
| Exploration scale | 0.002 |
| Tools | hammer, screwdriver, marker, spatula, eraser, brush |
| Geometry pool | 100 samples per shape distribution; 1,200 geometries total |
| DR | Original delays/noise; force 20, torque 2; observed object scale [0.9,1.1] |
| Goals | Original random reset/goal distribution; consecutive near-goal requirement; original tolerance curriculum |
| Checkpoint schedule | Original save_frequency=3000 and unmodified native save logic |

Pool counts: hammer 200, screwdriver 200, marker 100, spatula 200, eraser 100, brush 400. Multiple shape distributions produce more than 100 assets in some categories.

Config equality is checked before operational overrides: unique experiment/output names, W&B disabled instead of writing to the launcher's default third-party account, and unused cameras/video disabled. TensorBoard and resolved configs are saved locally. These overrides affect logging/rendering, not dynamics or learning parameters.

## Validation on 100.94.225.98

Completed two actual SAPG updates on the official source baseline. Smoke reduces environment/batch/group counts, duration and geometry samples per distribution, while keeping all six categories and official DR active. It physically loads 12 geometries spanning the six categories. Actor/critic tensors are finite, actor optimizer state is populated, recurrent model keys are absent, and MLP first-layer/conditional-sigma shapes match expectations.

A separate check generates the complete 1,200-geometry production pool with the original generator and records per-asset SHA-256. Native fingertip reward geometry and goal sampler are verified. The inherited full-reset order samples goals before updating object reset height; validation preserves that order and tests the native sampler separately against the current height, without adding a new training constraint.

Final evidence: `/home/pinhao/simtoolreal/outputs/isaacgym_full_mlp_sapg_20261211/official_smoke_v1/`. Smoke confirms execution and updates, not convergence. Full 24,576-env production physics runs on the A6000; it is not claimed validated on the 12 GB debug GPU.

## Runtime and cluster

Independent checkouts: `/home/pinhao/simtoolreal-gym-full-mlp` and `/home/ps2338/simtoolreal-gym-full-mlp`. New Python 3.8 overlays retain the existing Torch 1.12.1+cu113/Isaac Gym base. Isolated extra dependencies: PyTorch3D 0.7.2 official py38/cu113/pyt1121 wheel, yourdfpy 0.0.56, tyro 0.8.14. Earlier experiment environments are unchanged.

Submit `scripts/train_isaacgym_full_mlp_sapg.sbatch`: one A6000, 16 CPUs, 128 GB, fang. The partition reports unlimited maximum wall time. A 90-day job limit accommodates the official million-epoch budget instead of truncating after seven days. GPU smoke and config/asset/physical checks run before from-scratch production.

Outputs: `/home/ps2338/simtoolreal/outputs/isaacgym_full_mlp_sapg_20261211/job-<id>/`. Log: `/home/ps2338/simtoolreal/logs/gym-full-mlp-sapg-<id>.log`. Git revision, package list, GPU info, reference/resolved configs, exact command, TensorBoard and native checkpoints are retained. Final completion requires the epoch-1,000,000 checkpoint.
