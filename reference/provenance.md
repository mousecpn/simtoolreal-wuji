# SimbaV2 source provenance

Official repository: https://github.com/DAVIAN-Robotics/SimbaV2

Pinned commit: `86899c277cdc697b2b02d827243de1ea93f20a1d`.

Paper: Lee et al., *Hyperspherical Normalization for Scalable Deep Reinforcement Learning*, ICML 2025, https://arxiv.org/abs/2502.15280.

The adjacent `simbaV2_layer.py`, `simbaV2_network.py`, `simbaV2_update.py`, `simbaV2_agent.py` and `simbaV2.yaml` are reference copies from `scale_rl/agents/simbaV2/` and `configs/agent/`. They are not imported or executed. Original license: Apache-2.0, reproduced in `SimbaV2_LICENSE`.

`marker_ablations/simbav2.py` ports the layer equations and post-optimizer normalization into PyTorch and adapts output heads to native SAPG. The categorical SAC critic and tanh policy from the official repository are deliberately outside this architecture experiment; the separate symlog/two-hot experiment is implemented independently.
