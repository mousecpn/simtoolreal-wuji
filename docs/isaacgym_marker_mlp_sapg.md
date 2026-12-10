# Marker SAPG: feedforward actor ablation

2026-12-10. Based on the original Isaac Gym marker SAPG experiment, commit `b2832bde`, LSTM job 680623.

The launch command uses the exact same `task=SimToolRealMarker` and `train=SimToolRealMarkerSAPG` configurations, with Hydra deletion `~train.params.network.rnn` and a separate experiment name. No existing config, task, network builder, algorithm, action/reward/reset code, or prior job script is edited.

The actor changes from observation + condition embedding → LSTM(1024) + recurrent LayerNorm → MLP [1024,1024,512,512] to observation + condition embedding → MLP [1024,1024,512,512]. ELU, linear Gaussian mean head, six conditional sigma heads, learned 32-D condition embeddings and input normalization remain. The feedforward first layer now accepts 172 inputs directly. The central critic remains the original MLP with 162 observations + 32 condition dimensions.

Parameter counts (including native auxiliary local value head): actor 2,029,964 versus 7,811,468 for the LSTM model; critic 2,037,441 in both. Removing recurrence necessarily changes actor capacity and RNG consumption during model construction; seed 42 is preserved, but identical weight values across the two architectures are not promised.

Production settings remain: one identical generated marker geometry, original randomized reset/goal distribution and tolerance curriculum, no DR, 24,576 environments, six groups of 4,096, 40,000 epochs, seed 42, 16-step rollout, minibatch 98,304, two mini-epochs, native adaptive learning rate, AMP, and checkpoint every 2,000 epochs. The inherited sequence length remains 16 in config; the native feedforward path does not carry recurrent state. Training starts from scratch.

## Validation

On `pinhao@100.94.225.98`, completed two actual native SAPG updates with 96 environments / six groups and a 1,536-sample smoke minibatch. Actor and critic checkpoint tensors are finite and the actor optimizer contains updated states. The checkpoint strictly loads into a native feedforward network, reports `is_rnn=False`, contains no LSTM or recurrent LayerNorm parameters, and has the expected 1024×172 first-layer matrix.

`scripts/check_marker_mlp_parity.py` resolves both production configs and asserts full equality after removing only the original actor RNN section and changing the experiment name (and its derived logging name). Task config, critic config and all other training hyperparameters are identical. The original task contract checks separately verify fingertip reward geometry, first-goal lift height, randomized resets and the single marker asset. Smoke training verifies execution and updates, not convergence.

Debug evidence: `/home/pinhao/simtoolreal/outputs/isaacgym_marker_mlp_sapg_20261210/` (`smoke_v1`, `contracts_v1`).

## Cluster

New checkout: `/home/ps2338/simtoolreal-gym-marker-mlp`. Reuses the original experiment's Python overlay at `/home/ps2338/simtoolreal-gym-marker/.venv/bin/python`, with explicit new-checkout and vendored rl_games `PYTHONPATH`. Dependencies, GPU/CPU/memory request and seven-day limit match the LSTM job.

Submit `scripts/train_isaacgym_marker_mlp_sapg.sbatch`. Each job runs two-epoch GPU smoke training, original task-contract validation and MLP/config parity validation before production. Outputs: `/home/ps2338/simtoolreal/outputs/isaacgym_marker_mlp_sapg_20261210/job-<id>/`. Log: `/home/ps2338/simtoolreal/logs/gym-marker-mlp-sapg-<id>.log`.

The LSTM job and its output are retained. Compare target completion, pickup/holding behavior, total environment samples and wall time; reward alone is insufficient.
