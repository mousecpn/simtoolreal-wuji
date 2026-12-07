# Original Isaac Gym marker SAPG experiment

This experiment uses `isaacgymenvs/tasks/simtoolreal/env.py` directly. It does not use the Isaac Lab port or the SuperMimic adapter. Original environment, observation/action, reward, reset, termination, asset-generation and rl_games source files are unchanged from base commit `855181f8`.

The new task config inherits `SimToolRealLSTMAsymmetric` and selects one deterministic procedural `marker` asset. Its sampled handle is approximately 130 mm long and 24 mm in diameter, with the original generator's small head. Geometry is identical across parallel environments; original random object poses, joint reset perturbations, table-height reset distribution and target sampling remain active. No fixed-start override is applied.

No DR is requested: observation/action delays, sensor noise and external impulses are disabled. Reset/goal diversity is retained as part of the original task. The original success-tolerance curriculum is preserved. Original fingertip offsets and the first-goal minimum lift height are executed by the original task methods.

Training uses native vendored SAPG (`use_others_experience=lf`, learned condition embeddings, conditional sigma, entropy exploration coefficient scale 0.002), overlaying the original LSTM asymmetric PPO config. The MLP/LSTM topology, ELU, action processing, reward, PPO/critic settings and adaptive learning rate remain inherited. Production: 24,576 environments, six groups of 4,096, horizon/sequence length 16, minibatch 98,304, two mini-epochs, seed 42 and 40,000 training epochs. Checkpoints are saved every 2,000 epochs and at completion.

## Validation on 100.94.225.98

- Isaac Gym Preview 4, Python 3.8, PyTorch 1.12.1+cu113.
- Original task instantiated and completed two real SAPG updates with 96 envs, six groups, full native networks and a 1,536-sample minibatch.
- Final epoch-2 actor/critic tensors are finite; actor optimizer has updated parameter states. No completed episode is expected within this short training smoke, so its episode score is `-inf`; this is not evidence of convergence or a learning result.
- Independent physical task-contract check passed: fingertip distance exactly matches the original offset geometry; first goals respect the original lift-height floor; reset XY positions have nonzero variance; exactly one marker asset is loaded.
- Actor observation 140, critic observation 162, action 29. Reset and target parameters exactly match the inherited original task.
- Evidence root: `/home/pinhao/simtoolreal/outputs/isaacgym_marker_sapg_20261208/` (`smoke_v1`, `contracts_v1`).

## Isolated runtime and execution

Checkouts are `/home/pinhao/simtoolreal-gym-marker` and `/home/ps2338/simtoolreal-gym-marker`. Each uses a `.venv` with system-site access to its pre-existing Python 3.8 / Torch runtime; only additional dependencies are installed into this new overlay. Existing environments and dirty checkouts are preserved. PyTorch3D 0.7.2 uses the official `py38_cu113_pyt1121` wheel; yourdfpy is pinned to 0.0.56. Full package inventory is recorded per Slurm job.

On the debug host, source `/home/pinhao/hora_setup_20261109/env_3060.sh`, then use the new checkout's `.venv/bin/python` and put the checkout plus its `rl_games` directory on `PYTHONPATH`.

On Unicorn, submit `scripts/train_isaacgym_marker_sapg.sbatch` from the new checkout. The script uses its isolated Python overlay over `/home/ps2338/.conda/envs/dexanytwist`, requests one A6000 on fang, runs actual GPU smoke training and the geometry/checkpoint contract check, then starts production. It fails before production if preflight validation fails.

Outputs: `/home/ps2338/simtoolreal/outputs/isaacgym_marker_sapg_20261208/job-<id>/`. Logs: `/home/ps2338/simtoolreal/logs/gym-marker-sapg-<id>.log`. Resolved Hydra config, Git commit, GPU model, package list, checkpoint files and native TensorBoard summaries are retained. The original task already logs reward components, lift bonus and successes; total reward alone must not be interpreted as pickup success.
