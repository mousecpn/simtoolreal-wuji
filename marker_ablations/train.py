"""Run original Isaac Gym marker SAPG or off-policy baselines with one selected ablation."""
import argparse
from pathlib import Path
import sys
import json

TWOHOT_VARIANTS = {
    "twohot",
    "twohot_10",
    "twohot_mixed_reset",
    "twohot_mixed_reset_relaxed",
    "twohot_mixed_reset_horizon",
    "twohot_mixed_reset_relaxed_horizon",
    "twohot_mixed_reset_relaxed_horizon_cpo",
}
MIXED_RESET_VARIANTS = {
    "twohot_mixed_reset",
    "twohot_mixed_reset_relaxed",
    "twohot_mixed_reset_horizon",
    "twohot_mixed_reset_relaxed_horizon",
    "twohot_mixed_reset_relaxed_horizon_cpo",
    "mlp_fasttd3_v3",
    "mlp_fasttd3_mixed_reset",
}
RELAXED_PPO_VARIANTS = {
    "mlp_relaxed_ppo",
    "mlp_relaxed_horizon",
    "mlp_relaxed_horizon_wm",
    "mlp_relaxed_horizon_bptt",
    "mlp_relaxed_horizon_bptt_h1",
    "mlp_relaxed_horizon_bptt_h2",
    "mlp_relaxed_horizon_bptt_h4",
    "twohot_mixed_reset_relaxed",
    "twohot_mixed_reset_relaxed_horizon",
    "twohot_mixed_reset_relaxed_horizon_cpo",
}
HORIZON_GAMMA_VARIANTS = {
    "mlp_horizon_gamma",
    "mlp_relaxed_horizon",
    "mlp_relaxed_horizon_wm",
    "mlp_relaxed_horizon_bptt",
    "mlp_relaxed_horizon_bptt_h1",
    "mlp_relaxed_horizon_bptt_h2",
    "mlp_relaxed_horizon_bptt_h4",
    "twohot_mixed_reset_horizon",
    "twohot_mixed_reset_relaxed_horizon",
    "twohot_mixed_reset_relaxed_horizon_cpo",
}
CPO_VARIANTS = {
    "mlp_cpo",
    "twohot_mixed_reset_relaxed_horizon_cpo",
}
BPTT_VARIANTS = {
    "mlp_relaxed_horizon_bptt",
    "mlp_relaxed_horizon_bptt_h1",
    "mlp_relaxed_horizon_bptt_h2",
    "mlp_relaxed_horizon_bptt_h4",
}
WORLD_MODEL_VARIANTS = {
    "mlp_relaxed_horizon_wm",
    "mlp_relaxed_horizon_bptt",
    "mlp_relaxed_horizon_bptt_h1",
    "mlp_relaxed_horizon_bptt_h2",
    "mlp_relaxed_horizon_bptt_h4",
}
FASTTD3_VARIANTS = {
    "mlp_fasttd3",
    "mlp_fasttd3_v3",
    "mlp_fasttd3_mixed_reset",
    "mlp_fasttd3_gamma995",
    "mlp_fasttd3_utd",
}

VARIANTS = [
    "simbav2",
    "twohot",
    "twohot_10",
    "twohot_mixed_reset",
    "mlp_envs8192",
    "mlp_relaxed_ppo",
    "mlp_reset_dropped",
    "mlp_horizon_gamma",
    "mlp_fasttd3",
    "mlp_fasttd3_v3",
    "mlp_fasttd3_mixed_reset",
    "mlp_fasttd3_gamma995",
    "mlp_fasttd3_utd",
    "mlp_cpo",
    "mlp_relaxed_horizon",
    "mlp_relaxed_horizon_wm",
    "mlp_relaxed_horizon_bptt",
    "mlp_relaxed_horizon_bptt_h1",
    "mlp_relaxed_horizon_bptt_h2",
    "mlp_relaxed_horizon_bptt_h4",
    "twohot_mixed_reset_relaxed",
    "twohot_mixed_reset_horizon",
    "twohot_mixed_reset_relaxed_horizon",
    "twohot_mixed_reset_relaxed_horizon_cpo",
    "mlp_flashsac",
]


def setup(variant: str) -> None:
    from rl_games.algos_torch import model_builder
    from .simbav2 import SimbaBuilder
    from .twohot import TwoHotBuilder, TwoHotModel, TwoHotModel10
    from .agents import AblationAgent
    from rl_games import torch_runner

    model_builder.register_network("marker_simbav2", SimbaBuilder)
    model_builder.register_network("marker_twohot", TwoHotBuilder)
    model_builder.register_model("marker_twohot_value", TwoHotModel)
    model_builder.register_model("marker_twohot_value_10", TwoHotModel10)
    if variant in MIXED_RESET_VARIANTS:
        import isaacgymenvs.tasks
        from .mixed_reset import SimToolRealMixedReset

        isaacgymenvs.tasks.isaacgym_task_map["SimToolReal"] = SimToolRealMixedReset
    elif variant in WORLD_MODEL_VARIANTS:
        import isaacgymenvs.tasks
        from .world_model import SimToolRealWorldModelEnv

        isaacgymenvs.tasks.isaacgym_task_map["SimToolReal"] = SimToolRealWorldModelEnv
    if variant in ({"simbav2"} | CPO_VARIANTS | TWOHOT_VARIANTS | WORLD_MODEL_VARIANTS):
        native_runner = torch_runner.Runner
        if variant in CPO_VARIANTS:
            from .cpo import CPOAgent

            agent_cls = CPOAgent
        elif variant in WORLD_MODEL_VARIANTS:
            from .world_model import get_world_model_agent_cls

            agent_cls = get_world_model_agent_cls()
        else:
            agent_cls = AblationAgent

        class VariantRunner(native_runner):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.algo_factory.register_builder("a2c_continuous", lambda **kw: agent_cls(**kw))

        torch_runner.Runner = VariantRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args, hydra_args = parser.parse_known_args()
    # Required by the original Preview 4 runtime.
    import isaacgym
    import isaacgymenvs
    from hydra import main as hydra_main
    from hydra.core.hydra_config import HydraConfig

    setup(args.variant)
    common = [
        "task=SimToolRealMarker",
        "train=SimToolRealMarkerSAPG",
        "~train.params.network.rnn",
        "train.params.config.name=0_marker_" + args.variant,
        "+train.params.config.marker_variant=" + args.variant,
        "train.params.config.max_epochs=5000",
        "train.params.config.save_frequency=1000",
    ]
    if args.variant == "simbav2":
        common += [
            "train.params.network.name=marker_simbav2",
            "train.params.config.central_value_config.network.name=marker_simbav2",
        ]
    elif args.variant == "twohot_10":
        common += [
            "train.params.config.central_value_config.network.name=marker_twohot",
            "+train.params.config.central_value_config.model.name=marker_twohot_value_10",
        ]
    elif args.variant in TWOHOT_VARIANTS:
        common += [
            "train.params.config.central_value_config.network.name=marker_twohot",
            "+train.params.config.central_value_config.model.name=marker_twohot_value",
        ]
    elif args.variant == "mlp_envs8192":
        common += [
            "task.env.numEnvs=8192",
            "train.params.config.expl_coef_block_size=2048",
            "train.params.config.minibatch_size=32768",
            "train.params.config.central_value_config.minibatch_size=32768",
        ]
    elif args.variant == "mlp_reset_dropped":
        common += ["task.env.resetWhenDropped=True"]
    elif args.variant == "mlp_flashsac" or args.variant in FASTTD3_VARIANTS:
        common += ["task.env.numEnvs=4096"]
        if args.variant in ("mlp_fasttd3_v3", "mlp_fasttd3_gamma995"):
            common += ["++fasttd3.gamma=0.995"]
        if args.variant in ("mlp_fasttd3_v3", "mlp_fasttd3_utd"):
            common += ["++fasttd3.batch_size=16384", "++fasttd3.num_updates=32"]
    elif args.variant in BPTT_VARIANTS:
        bptt_h = 1 if args.variant.endswith("_h1") else (2 if args.variant.endswith("_h2") else 4)
        common += [
            "+train.params.config.wm_bptt_enabled=True",
            f"+train.params.config.wm_bptt_horizon={bptt_h}",
            "+train.params.config.wm_bptt_batch_size=1024",
            "+train.params.config.wm_bptt_steps_per_epoch=2",
            "+train.params.config.wm_bptt_lr=1e-4",
            "+train.params.config.wm_bptt_kl_coef=0.5",
            "+train.params.config.wm_bptt_grad_clip=0.5",
            "+train.params.config.wm_bptt_warmup_epochs=100",
            "+train.params.config.wm_bptt_max_wm_val_loss=3.0",
        ]

    if args.variant in CPO_VARIANTS:
        common += [
            "+train.params.config.cpo_lambda_awac=0.2",
            "+train.params.config.cpo_lambda_ppo=0.0",
            "+train.params.config.cpo_awac_max=100.0",
            "+train.params.config.cpo_awac_alpha=1.0",
            "+train.params.config.cpo_awac_beta=0.001",
            "+train.params.config.cpo_awac_gamma=1.0",
            "+train.params.config.cpo_enable_w=False",
        ]

    if args.variant in RELAXED_PPO_VARIANTS:
        common += [
            "train.params.config.central_value_config.learning_rate=3e-4",
            "train.params.config.mini_epochs=4",
            "train.params.config.central_value_config.mini_epochs=4",
            "train.params.config.minibatch_size=49152",
            "train.params.config.central_value_config.minibatch_size=49152",
            "train.params.config.e_clip=0.2",
            "train.params.config.kl_threshold=0.025",
        ]
    if args.variant in HORIZON_GAMMA_VARIANTS:
        common += [
            "train.params.config.horizon_length=32",
            "train.params.config.seq_length=32",
            "train.params.config.gamma=0.995",
        ]

    sys.argv = [sys.argv[0]] + common + hydra_args
    config_dir = Path(__file__).resolve().parents[1] / "isaacgymenvs/cfg"

    @hydra_main(version_base="1.1", config_path=str(config_dir), config_name="config")
    def launch(cfg):
        assert not cfg.pbt.enabled and not cfg.multi_gpu
        assert cfg.train.params.config.marker_variant == args.variant
        assert "rnn" not in cfg.train.params.network
        out = Path(HydraConfig.get().runtime.output_dir)
        if args.variant == "mlp_fasttd3":
            algo_name = "FastTD3 v2 (symlog two-hot [-10,10], tau=0.05, warmup=30, pre_tanh_reg=1e-3, n_step=3)"
            critic_name = "twin symlog two-hot distributional Q [-10,10] (101 bins)"
        elif args.variant == "mlp_fasttd3_v3":
            algo_name = "FastTD3 v3 (mixed_reset, gamma=0.995, batch_size=16384, num_updates=32, symlog two-hot [-10,10], tau=0.05, warmup=30, pre_tanh_reg=1e-3, n_step=3)"
            critic_name = "twin symlog two-hot distributional Q [-10,10] (101 bins)"
        elif args.variant == "mlp_fasttd3_mixed_reset":
            algo_name = "FastTD3 v2 + mixed_reset (gamma=0.99, batch_size=32768, num_updates=16, symlog two-hot [-10,10], tau=0.05, warmup=30, pre_tanh_reg=1e-3, n_step=3)"
            critic_name = "twin symlog two-hot distributional Q [-10,10] (101 bins)"
        elif args.variant == "mlp_fasttd3_gamma995":
            algo_name = "FastTD3 v2 + gamma=0.995 (batch_size=32768, num_updates=16, symlog two-hot [-10,10], tau=0.05, warmup=30, pre_tanh_reg=1e-3, n_step=3)"
            critic_name = "twin symlog two-hot distributional Q [-10,10] (101 bins)"
        elif args.variant == "mlp_fasttd3_utd":
            algo_name = "FastTD3 v2 + higher UTD (gamma=0.99, batch_size=16384, num_updates=32, symlog two-hot [-10,10], tau=0.05, warmup=30, pre_tanh_reg=1e-3, n_step=3)"
            critic_name = "twin symlog two-hot distributional Q [-10,10] (101 bins)"
        elif args.variant == "mlp_flashsac":
            algo_name = "FlashSAC (InvertedRes+BN+RMSNorm, CBVP, unified target_std=0.18, symlog two-hot [-10,10], tau=0.05, n_step=3)"
            critic_name = "twin InvertedRes+BN+RMSNorm symlog two-hot distributional Q [-10,10] (101 bins)"
        else:
            algo_name = "CPO (Coupled Policy Optimization)" if args.variant in CPO_VARIANTS else "SAPG (native rl_games)"
            if args.variant == "twohot_10":
                critic_name = "symlog two-hot cross-entropy, 255 bins [-10,10]"
            elif args.variant in TWOHOT_VARIANTS:
                critic_name = "symlog two-hot cross-entropy, 255 bins [-20,20]"
            else:
                critic_name = "scalar native loss"

        meta = dict(
            variant=args.variant,
            epochs=cfg.train.params.config.max_epochs,
            num_envs=cfg.task.env.numEnvs,
            native_task=(
                "marker_ablations.mixed_reset.SimToolRealMixedReset"
                if args.variant in MIXED_RESET_VARIANTS
                else (
                    "marker_ablations.world_model.SimToolRealWorldModelEnv"
                    if args.variant in WORLD_MODEL_VARIANTS
                    else "isaacgymenvs.tasks.simtoolreal.env.SimToolReal"
                )
            ),
            algo=algo_name,
            critic=critic_name,
            relaxed_ppo=args.variant in RELAXED_PPO_VARIANTS,
            horizon_gamma=args.variant in HORIZON_GAMMA_VARIANTS,
            official_simbav2_commit="86899c277cdc697b2b02d827243de1ea93f20a1d",
        )
        if args.variant in MIXED_RESET_VARIANTS:
            meta["mixed_reset"] = dict(prob=0.4, capacity=8192, min_buffer_size=256, min_stable_steps=15)
        elif args.variant in WORLD_MODEL_VARIANTS:
            meta["world_model"] = dict(
                passive_no_bptt=(args.variant not in BPTT_VARIANTS),
                explicit_state="q(29)+qdot(29)+p_obj(3)+R_obj(rotvec3)+v_obj(3)+w_obj(3)+done(1)",
                fk="LeftSharpaKukaFK",
                rollout_horizons=[4, 8, 16, 32],
                val_fraction="1/8",
            )
            if args.variant in BPTT_VARIANTS:
                bptt_h = 1 if args.variant.endswith("_h1") else (2 if args.variant.endswith("_h2") else 4)
                meta["world_model"]["bptt"] = dict(
                    horizon=bptt_h,
                    batch_size=1024,
                    steps_per_epoch=2,
                    lr=1e-4,
                    kl_coef=0.5,
                    grad_clip=0.5,
                    warmup_epochs=100,
                    max_wm_val_loss=3.0,
                    reward_scale=0.01,
                    smooth_surrogate_only_in_imagination=True,
                )
        if args.variant == "mlp_fasttd3_v3":
            meta["fasttd3"] = dict(gamma=0.995, batch_size=16384, num_updates=32, n_step=3, tau=0.05, warmup=30)
        elif args.variant == "mlp_fasttd3_mixed_reset":
            meta["fasttd3"] = dict(gamma=0.99, batch_size=32768, num_updates=16, n_step=3, tau=0.05, warmup=30)
        elif args.variant == "mlp_fasttd3_gamma995":
            meta["fasttd3"] = dict(gamma=0.995, batch_size=32768, num_updates=16, n_step=3, tau=0.05, warmup=30)
        elif args.variant == "mlp_fasttd3_utd":
            meta["fasttd3"] = dict(gamma=0.99, batch_size=16384, num_updates=32, n_step=3, tau=0.05, warmup=30)
        if args.variant in CPO_VARIANTS:
            meta["cpo"] = dict(
                lambda_awac=0.2,
                lambda_ppo=0.0,
                awac_max=100.0,
                awac_alpha=1.0,
                awac_beta=0.001,
                awac_gamma=1.0,
                enable_w=False,
                scheduler_kl_data="no_awac",
            )
        (out / "variant.json").write_text(json.dumps(meta, indent=2) + "\n")

        if args.variant in FASTTD3_VARIANTS:
            from .fasttd3 import run_fasttd3

            train_dir = cfg.train.params.config.get("train_dir", str(out / "runs"))
            run_fasttd3(cfg, out, train_dir)
        elif args.variant == "mlp_flashsac":
            from .flashsac import run_flashsac

            train_dir = cfg.train.params.config.get("train_dir", str(out / "runs"))
            run_flashsac(cfg, out, train_dir)
        else:
            from isaacgymenvs.train import launch_rlg_hydra

            launch_rlg_hydra(cfg)

    launch()


if __name__ == "__main__":
    main()
