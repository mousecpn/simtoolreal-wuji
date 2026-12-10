# Two independent native marker SAPG ablations

Date: 2026-12-11 (Asia/Shanghai). Base: MLP actor experiment `6a28b447`; original Isaac Gym task and vendored PPO/SAPG code are not edited. Both experiments start from scratch on the identical fixed marker geometry, original randomized reset and target distribution, no DR, seed 42, 24,576 environments and six exploration blocks of 4,096. Budget: **5,000 epochs each** (~1.966B real environment transitions). Rollout 16, minibatch 98,304, two actor and critic epochs, native adaptive actor learning rate, central Adam 1e-4, reward scale .01, normalization, action distribution and goal-tolerance curriculum remain inherited. Checkpoint interval: 1,000 epochs.

## Experiment 1: SimbaV2 architecture

The actor and central-critic backbones use a PyTorch port of the official SimbaV2 hyperspherical embedder, HyperMLP and HyperLERP blocks. It includes the appended constant c_shift=3, feature L2 normalization, bias-free HyperDense layers, learned per-channel scalers and residual interpolation. HyperDense output weight rows are projected to unit norm at initialization and after each corresponding optimizer update. Normalization uses FP32 under actor AMP.

Official default sizes are retained: actor width 128 / one block; critic width 512 / two blocks; expansion 4; scaler init/scale sqrt(2/width), alpha init 1/(blocks+1), alpha scale 1/sqrt(width). The predictor uses HyperDense → Scaler → HyperDense + bias. This is an architecture adaptation to SAPG: the native six-condition Gaussian sigma, learned 32-D condition embeddings, linear action mean and hard action clipping remain; no SAC squashed distribution, SAC objective, double-Q, reward normalization or distributional critic is imported. Critic uses native scalar value loss and value RMS. Both actor and central critic remain feedforward.

Actor parameters 191,244; central critic 4,563,137. These use the official dimensions and **are not matched to the MLP baseline's parameter count** (2,029,964 / 2,037,441). Thus any comparison combines architecture and capacity allocation, not an isolated equal-capacity test. The separate two-hot experiment below does not use these layers.

## Experiment 2: MLP + symlog/two-hot central critic

The native MLP actor and its auxiliary scalar value head remain unchanged (2,029,964 parameters). Central critic retains the original four-layer [1024,1024,512,512] ELU trunk and condition embedding, replacing its scalar output with 255 logits (2,167,743 total parameters).

Target encoding: `symlog(x) = sign(x) * log(1 + abs(x))`. Represent each GAE return on its two adjacent evenly spaced support values in [-20,20] and minimize two-hot cross-entropy. Initial logits are zero. Decoding: `symexp(sum(softmax(logits) * support))`, with `symexp(x) = sign(x) * (exp(abs(x)) - 1)`. GAE and time-limit bootstrapping receive the decoded scalar in the original **scaled-return units** (environment reward × .01, plus the native SAPG intrinsic reward contribution). This is V(s), not a new Q-learning algorithm.

The central target is captured **before** native value RMS normalization/clipping. Actor advantage and its auxiliary scalar value-loss targets still use the original native normalization path. The categorical central critic uses cross-entropy instead of native clipped scalar MSE; scalar value clipping is inapplicable to that distributional head. Input RMS and native PPO/SAPG actor loss remain unchanged. Saturation beyond the symlog support is monitored as `twohot/target_saturation_fraction`.

## Isolation and entry point

New code is in `marker_ablations/`, plus one new Slurm script and this documentation. `python -m marker_ablations.train --variant simbav2|twohot` registers opt-in network/model builders and a Runner subclass. The native agent constructor lacks a central-value factory hook, so its central class is temporarily substituted during construction and restored in a `finally` block. This is confined to this process and does not edit or change native entry points or other jobs. All rollout, SAPG experience sharing, GAE, actor PPO/entropy objective, action processing and task code are inherited.

The same existing Python overlay and dependency versions are reused on each host; no dependency installation or existing experiment mutation is needed. Debug checkout: `/home/pinhao/simtoolreal-marker-ablations`; Unicorn checkout: `/home/ps2338/simtoolreal-marker-ablations`. Neither experiment resumes the stopped MLP job.

## Validation

On `pinhao@100.94.225.98` (RTX 3060), seven numerical tests passed: signed symlog roundtrip; two-hot mass/interpolation/boundary behavior; decoding and useful gradients; hyperspherical features and post-step weight projection; native conditions/sigma; raw-return preservation across native normalization; and distributional scalar-value units/checkpoint roundtrip.

Both variants completed two real SAPG epochs on 96 physical environments with full networks, six exploration groups and smoke minibatch 1,536. Checkpoints strictly reload, optimizer states exist, model parameters and inference outputs are finite, task configs and all other training hyperparameters match the MLP baseline. SimbaV2 central losses: 1.18968 → 0.16317; post-update weight row norm maximum error 1.19e-7. Two-hot central losses: 5.54044 → 5.53358; target saturation fraction 0. These verify implementation, not policy convergence.

The Slurm script repeats smoke training, original task geometry/reset checks, numerical tests and variant checkpoint/config validation before production. Job resources match the MLP baseline: one A6000, 16 CPUs, 128 GB RAM, seven-day limit. Logs and package/Git/GPU metadata are saved.

Debug evidence: `/home/pinhao/simtoolreal/outputs/isaacgym_marker_ablations_20261211/{simbav2,twohot}_smoke_v1/`.
Cluster outputs: `/home/ps2338/simtoolreal/outputs/isaacgym_marker_ablations_20261211/<variant>-<job>/`.
Cluster log: `/home/ps2338/simtoolreal/logs/marker-ablation-<job>.log`.

Evaluate reward together with pickup, goal-completion and tolerance curves; a single training seed and different evolving curricula do not establish algorithm superiority.
