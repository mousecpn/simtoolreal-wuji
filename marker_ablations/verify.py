"""Validate a real ablation training checkpoint and compare effective configs."""
import argparse
import json
import copy
import hashlib
from pathlib import Path

from .train import (
    VARIANTS,
    TWOHOT_VARIANTS,
    MIXED_RESET_VARIANTS,
    RELAXED_PPO_VARIANTS,
    HORIZON_GAMMA_VARIANTS,
    FASTTD3_VARIANTS,
    WORLD_MODEL_VARIANTS,
    BPTT_VARIANTS,
    CPO_VARIANTS,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    run = args.run.resolve()

    import isaacgym
    import isaacgymenvs
    import torch
    from hydra import initialize_config_dir, compose
    from omegaconf import OmegaConf
    from rl_games.algos_torch import model_builder
    from .simbav2 import SimbaBuilder, HyperDense
    from .twohot import TwoHotBuilder, TwoHotModel, TwoHotModel10
    from .fasttd3 import FastTD3Actor, FastTD3Critic
    from .flashsac import FlashSACActor, FlashSACCritic
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(4)
    model_builder.register_network("marker_simbav2", SimbaBuilder)
    model_builder.register_network("marker_twohot", TwoHotBuilder)
    model_builder.register_model("marker_twohot_value", TwoHotModel)
    model_builder.register_model("marker_twohot_value_10", TwoHotModel10)

    actual = OmegaConf.to_container(OmegaConf.load(run / ".hydra/config.yaml"), resolve=True)
    with initialize_config_dir(config_dir=str(root / "isaacgymenvs/cfg"), version_base="1.1"):
        baseline = OmegaConf.to_container(
            compose(
                config_name="config",
                overrides=["task=SimToolRealMarker", "train=SimToolRealMarkerSAPG", "~train.params.network.rnn"],
            ),
            resolve=True,
        )

    expected_env = dict(baseline["task"]["env"], numEnvs=actual["task"]["env"]["numEnvs"])
    if args.variant == "mlp_reset_dropped":
        assert actual["task"]["env"]["resetWhenDropped"] is True
        expected_env["resetWhenDropped"] = True
    assert actual["task"] == dict(baseline["task"], env=expected_env), "Unexpected change in task config"

    ac = copy.deepcopy(actual["train"]["params"])
    bc = copy.deepcopy(baseline["train"]["params"])
    ac["config"].pop("marker_variant")
    ac["config"].pop("train_dir", None)
    for field in ["name", "max_epochs", "save_frequency", "expl_coef_block_size", "minibatch_size", "num_actors"]:
        ac["config"][field] = bc["config"][field]
    ac["config"]["central_value_config"]["minibatch_size"] = bc["config"]["central_value_config"]["minibatch_size"]

    if args.variant == "simbav2":
        assert ac["network"]["name"] == "marker_simbav2"
        assert ac["config"]["central_value_config"]["network"]["name"] == "marker_simbav2"
        ac["network"]["name"] = bc["network"]["name"]
        ac["config"]["central_value_config"]["network"]["name"] = bc["config"]["central_value_config"]["network"]["name"]
    elif args.variant in TWOHOT_VARIANTS:
        assert ac["network"] == bc["network"], "Two-hot changed the actor network"
        assert ac["config"]["central_value_config"]["network"]["name"] == "marker_twohot"
        expected_model = "marker_twohot_value_10" if args.variant == "twohot_10" else "marker_twohot_value"
        assert ac["config"]["central_value_config"].pop("model") == dict(name=expected_model)
        ac["config"]["central_value_config"]["network"]["name"] = bc["config"]["central_value_config"]["network"]["name"]
    elif args.variant == "mlp_envs8192":
        num_blocks = actual["task"]["env"]["numEnvs"] // actual["train"]["params"]["config"]["expl_coef_block_size"]
        assert num_blocks == 4, f"Expected 4 SAPG blocks for mlp_envs8192, got {num_blocks}"
    elif args.variant in BPTT_VARIANTS:
        expected_h = 1 if args.variant.endswith("_h1") else (2 if args.variant.endswith("_h2") else 4)
        assert ac["config"].pop("wm_bptt_enabled") is True
        assert int(ac["config"].pop("wm_bptt_horizon")) == expected_h
        assert int(ac["config"].pop("wm_bptt_steps_per_epoch")) == 2
        assert abs(float(ac["config"].pop("wm_bptt_lr")) - 1e-4) < 1e-12
        assert abs(float(ac["config"].pop("wm_bptt_kl_coef")) - 0.5) < 1e-12
        assert abs(float(ac["config"].pop("wm_bptt_grad_clip")) - 0.5) < 1e-12
        for k in ("wm_bptt_batch_size", "wm_bptt_warmup_epochs", "wm_bptt_max_wm_val_loss"):
            assert k in ac["config"], f"Missing {k}"
            ac["config"].pop(k)

    if args.variant in CPO_VARIANTS:
        expected_cpo = dict(
            cpo_lambda_awac=0.2,
            cpo_lambda_ppo=0.0,
            cpo_awac_max=100.0,
            cpo_awac_alpha=1.0,
            cpo_awac_beta=0.001,
            cpo_awac_gamma=1.0,
            cpo_enable_w=False,
        )
        for k, v in expected_cpo.items():
            got = ac["config"].pop(k)
            if isinstance(v, bool):
                assert got is v, f"Expected {k}={v}, got {got}"
            else:
                assert abs(float(got) - v) < 1e-12, f"Expected {k}={v}, got {got}"

    if args.variant in RELAXED_PPO_VARIANTS:
        assert ac["config"]["mini_epochs"] == 4
        assert ac["config"]["central_value_config"]["mini_epochs"] == 4
        assert abs(float(ac["config"]["central_value_config"]["learning_rate"]) - 3e-4) < 1e-12
        assert abs(float(ac["config"]["e_clip"]) - 0.2) < 1e-12
        assert abs(float(ac["config"]["kl_threshold"]) - 0.025) < 1e-12
        ac["config"]["mini_epochs"] = bc["config"]["mini_epochs"]
        ac["config"]["central_value_config"]["mini_epochs"] = bc["config"]["central_value_config"]["mini_epochs"]
        ac["config"]["central_value_config"]["learning_rate"] = bc["config"]["central_value_config"]["learning_rate"]
        ac["config"]["e_clip"] = bc["config"]["e_clip"]
        ac["config"]["kl_threshold"] = bc["config"]["kl_threshold"]

    if args.variant in HORIZON_GAMMA_VARIANTS:
        assert ac["config"]["horizon_length"] == 32
        assert ac["config"]["seq_length"] == 32
        assert abs(float(ac["config"]["gamma"]) - 0.995) < 1e-12
        ac["config"]["horizon_length"] = bc["config"]["horizon_length"]
        ac["config"]["seq_length"] = bc["config"]["seq_length"]
        ac["config"]["gamma"] = bc["config"]["gamma"]

    assert ac == bc, "Unexpected change in training hyperparameters"

    paths = list(run.rglob("*ep_2*.pth"))
    assert paths, "No epoch-2 checkpoint"
    path = max(paths, key=lambda p_: p_.stat().st_mtime)
    c = torch.load(path, map_location="cpu")
    summaries = list(run.glob("models/*/summaries"))
    assert summaries, "TensorBoard summaries missing"
    e = EventAccumulator(str(summaries[0]), size_guidance={"scalars": 0})
    e.Reload()

    if args.variant in FASTTD3_VARIANTS:
        assert c["epoch"] >= 2 and c["actor_optimizer"]["state"] and c["critic_optimizer"]["state"]
        actor = FastTD3Actor(140, 29)
        critic = FastTD3Critic(162, 29, num_atoms=101, v_min=-10.0, v_max=10.0)
        actor.load_state_dict(c["actor"], strict=True)
        critic.load_state_dict(c["critic"], strict=True)
        for model in [actor, critic]:
            assert all(torch.isfinite(v).all() for v in model.state_dict().values() if torch.is_tensor(v))
        actor.eval()
        critic.eval()
        with torch.no_grad():
            acts = actor(torch.randn(6, 140))
            q1, q2 = critic.q_values(torch.randn(6, 162), acts)
            l1, l2 = critic(torch.randn(6, 162), acts)
        assert acts.shape == (6, 29) and bool((acts.abs() <= 1.0 + 1e-6).all())
        assert q1.shape == (6, 1) and q2.shape == (6, 1)
        assert l1.shape == (6, 101) and l2.shape == (6, 101)
        assert torch.isfinite(acts).all() and torch.isfinite(q1).all() and torch.isfinite(q2).all()

        required_tags = [
            "info/epochs",
            "rewards/step",
            "mean_successes/frame",
            "scalars/success_tolerance/frame",
            "losses/qf_loss",
            "losses/actor_loss",
            "fasttd3/q_mean",
            "fasttd3/target_saturation_fraction",
            "fasttd3/action_sat_frac",
            "fasttd3/pre_tanh_abs_mean",
        ]
        scalars_map = {}
        for tag in required_tags:
            vals = e.Scalars(tag)
            assert vals and all(torch.isfinite(torch.tensor(x.value)) for x in vals), f"Invalid tag {tag}"
            scalars_map[tag] = [x.value for x in vals]
        assert any(v > 0.0 for v in scalars_map["losses/qf_loss"]), "FastTD3 critic did not update"
        assert scalars_map["fasttd3/action_sat_frac"][-1] < 0.5, "FastTD3 actor saturated"

        report = dict(
            status="passed",
            variant=args.variant,
            checkpoint=str(path),
            checkpoint_epoch=int(c["epoch"]),
            actor_parameters=sum(p_.numel() for p_ in actor.parameters()),
            critic_parameters=sum(p_.numel() for p_ in critic.parameters()),
            qf_losses=scalars_map["losses/qf_loss"],
            actor_losses=scalars_map["losses/actor_loss"],
            q_means=scalars_map["fasttd3/q_mean"],
            action_sat_fracs=scalars_map["fasttd3/action_sat_frac"],
            pre_tanh_abs_means=scalars_map["fasttd3/pre_tanh_abs_mean"],
            native_task_source_sha256=hashlib.sha256((root / "isaacgymenvs/tasks/simtoolreal/env.py").read_bytes()).hexdigest(),
        )
        if args.variant in ("mlp_fasttd3_v3", "mlp_fasttd3_gamma995"):
            assert abs(float(actual["fasttd3"]["gamma"]) - 0.995) < 1e-12
            report["fasttd3_gamma"] = float(actual["fasttd3"]["gamma"])
        if args.variant in MIXED_RESET_VARIANTS:
            buf_sz = e.Scalars("mixed_reset/buffer_size/frame")
            inhand_frac = e.Scalars("mixed_reset/active_inhand_fraction/frame")
            assert buf_sz and all(torch.isfinite(torch.tensor(x.value)) for x in buf_sz)
            assert inhand_frac and all(torch.isfinite(torch.tensor(x.value)) for x in inhand_frac)
            report["mixed_reset_buffer_size_last"] = buf_sz[-1].value
            report["mixed_reset_inhand_fraction_last"] = inhand_frac[-1].value
        (run / "ablation_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return

    if args.variant == "mlp_flashsac":
        assert (
            c["epoch"] >= 2
            and c["actor_optimizer"]["state"]
            and c["critic_optimizer"]["state"]
            and c["alpha_optimizer"]["state"]
            and torch.isfinite(c["log_alpha"]).all()
        )
        actor = FlashSACActor(140, 29)
        critic = FlashSACCritic(162, 29, num_atoms=101, v_min=-10.0, v_max=10.0)
        actor.load_state_dict(c["actor"], strict=True)
        critic.load_state_dict(c["critic"], strict=True)
        for model in [actor, critic]:
            assert all(torch.isfinite(v).all() for v in model.state_dict().values() if torch.is_tensor(v))
        actor.eval()
        critic.eval()
        with torch.no_grad():
            acts, logp, pre_mean = actor.sample_and_log_prob(torch.randn(6, 140), deterministic=False)
            q1, q2 = critic.q_values(torch.randn(6, 162), acts)
            l1, l2 = critic(torch.randn(6, 162), acts)
        assert acts.shape == (6, 29) and bool((acts.abs() <= 1.0 + 1e-6).all())
        assert logp.shape == (6, 1) and pre_mean.shape == (6, 29)
        assert q1.shape == (6, 1) and q2.shape == (6, 1)
        assert l1.shape == (6, 101) and l2.shape == (6, 101)
        assert torch.isfinite(acts).all() and torch.isfinite(logp).all() and torch.isfinite(q1).all() and torch.isfinite(q2).all()

        required_tags = [
            "info/epochs",
            "rewards/step",
            "mean_successes/frame",
            "scalars/success_tolerance/frame",
            "losses/qf_loss",
            "losses/actor_loss",
            "flashsac/q_mean",
            "flashsac/alpha",
            "flashsac/entropy",
            "flashsac/target_entropy",
            "flashsac/target_saturation_fraction",
            "flashsac/action_sat_frac",
            "flashsac/pre_tanh_abs_mean",
        ]
        scalars_map = {}
        for tag in required_tags:
            vals = e.Scalars(tag)
            assert vals and all(torch.isfinite(torch.tensor(x.value)) for x in vals), f"Invalid tag {tag}"
            scalars_map[tag] = [x.value for x in vals]
        assert any(v > 0.0 for v in scalars_map["losses/qf_loss"]), "FlashSAC critic did not update"
        assert all(v > 0.0 for v in scalars_map["flashsac/alpha"]), "FlashSAC alpha non-positive"
        assert scalars_map["flashsac/action_sat_frac"][-1] < 0.5, "FlashSAC actor saturated"

        report = dict(
            status="passed",
            variant=args.variant,
            checkpoint=str(path),
            checkpoint_epoch=int(c["epoch"]),
            actor_parameters=sum(p_.numel() for p_ in actor.parameters()),
            critic_parameters=sum(p_.numel() for p_ in critic.parameters()),
            qf_losses=scalars_map["losses/qf_loss"],
            actor_losses=scalars_map["losses/actor_loss"],
            q_means=scalars_map["flashsac/q_mean"],
            alphas=scalars_map["flashsac/alpha"],
            entropies=scalars_map["flashsac/entropy"],
            action_sat_fracs=scalars_map["flashsac/action_sat_frac"],
            pre_tanh_abs_means=scalars_map["flashsac/pre_tanh_abs_mean"],
            native_task_source_sha256=hashlib.sha256((root / "isaacgymenvs/tasks/simtoolreal/env.py").read_bytes()).hexdigest(),
        )
        (run / "ablation_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return

    c = c.get(0, c)
    params = actual["train"]["params"]
    num_blocks = actual["task"]["env"]["numEnvs"] // actual["train"]["params"]["config"]["expl_coef_block_size"]
    kw = dict(
        actions_num=29,
        num_seqs=1,
        value_size=1,
        normalize_input=True,
        normalize_value=True,
        type="extra_param",
        coef_ids=torch.linspace(50.0, 0.0, num_blocks),
    )
    actor = model_builder.ModelBuilder().load(params).build(dict(kw, input_shape=(141,), coef_id_idx=140))
    central = params["config"]["central_value_config"]
    critic = model_builder.ModelBuilder().load(
        dict(model=central.get("model", dict(name="central_value")), network=central["network"])
    ).build(dict(kw, input_shape=(163,), coef_id_idx=162))
    actor.load_state_dict(c["model"], strict=True)
    critic.load_state_dict({k[6:]: v for k, v in c["assymetric_vf_nets"].items() if k.startswith("model.")}, strict=True)
    assert c["epoch"] >= 2 and c["optimizer"]["state"]
    assert not actor.is_rnn() and not critic.is_rnn()
    for model in [actor, critic]:
        assert all(torch.isfinite(v).all() for v in model.state_dict().values() if torch.is_tensor(v))
    actor.eval()
    critic.eval()
    with torch.no_grad():
        actor_out = actor(dict(obs=torch.cat([torch.randn(num_blocks, 140), torch.linspace(50.0, 0.0, num_blocks)[:, None]], -1), is_train=False))
        critic_out = critic(dict(obs=torch.cat([torch.randn(num_blocks, 162), torch.linspace(50.0, 0.0, num_blocks)[:, None]], -1), is_train=False))
    assert actor_out["mus"].shape == (num_blocks, 29) and critic_out["values"].shape == (num_blocks, 1)
    assert torch.isfinite(actor_out["mus"]).all() and torch.isfinite(critic_out["values"]).all()

    maximum_norm_error = 0.0
    if args.variant == "simbav2":
        for model in [actor, critic]:
            for layer in model.modules():
                if isinstance(layer, HyperDense):
                    maximum_norm_error = max(maximum_norm_error, float((layer.weight.norm(dim=1) - 1).abs().max()))
        assert maximum_norm_error < 2e-6, "Post-update normalization was not enforced"
        assert not hasattr(critic, "codec"), "Simba architecture ablation also changed critic objective"
    elif args.variant in TWOHOT_VARIANTS:
        assert critic_out["logits"].shape == (num_blocks, 255)
        expected_low = -10.0 if args.variant == "twohot_10" else -20.0
        expected_high = 10.0 if args.variant == "twohot_10" else 20.0
        assert float(critic.codec.support[0]) == expected_low and float(critic.codec.support[-1]) == expected_high
        torch.testing.assert_close(critic_out["values"], critic.codec.decode(critic_out["logits"]))
        assert not any(isinstance(m, HyperDense) for m in actor.modules())
    else:
        assert not hasattr(critic, "codec")
        assert not any(isinstance(m, HyperDense) for m in actor.modules())

    loss = e.Scalars("losses/cval_loss")
    assert loss and all(torch.isfinite(torch.tensor(x.value)) for x in loss)
    report = dict(
        status="passed",
        variant=args.variant,
        checkpoint=str(path),
        checkpoint_epoch=int(c["epoch"]),
        actor_parameters=sum(p_.numel() for p_ in actor.parameters()),
        critic_parameters=sum(p_.numel() for p_ in critic.parameters()),
        task_and_remaining_hyperparameters_match_mlp=True,
        critic_losses=[x.value for x in loss],
        max_hyper_weight_norm_error=maximum_norm_error,
        native_task_source_sha256=hashlib.sha256((root / "isaacgymenvs/tasks/simtoolreal/env.py").read_bytes()).hexdigest(),
    )
    if args.variant in TWOHOT_VARIANTS:
        sats = e.Scalars("twohot/target_saturation_fraction")
        assert sats and max(x.value for x in sats) == 0.0
        report["max_target_saturation_fraction"] = max(x.value for x in sats)
        report["support_low"] = float(critic.codec.support[0])
        report["support_high"] = float(critic.codec.support[-1])
    if args.variant in MIXED_RESET_VARIANTS:
        buf_sz = e.Scalars("mixed_reset/buffer_size/frame")
        inhand_frac = e.Scalars("mixed_reset/active_inhand_fraction/frame")
        assert buf_sz and all(torch.isfinite(torch.tensor(x.value)) for x in buf_sz)
        assert inhand_frac and all(torch.isfinite(torch.tensor(x.value)) for x in inhand_frac)
        report["mixed_reset_buffer_size_last"] = buf_sz[-1].value
        report["mixed_reset_inhand_fraction_last"] = inhand_frac[-1].value
    if args.variant in CPO_VARIANTS:
        cpo_tags = [
            "cpo/awac_loss",
            "cpo/ppo_loss",
            "cpo/follower_ppo_loss",
            "cpo/leader_follower_kl",
        ]
        cpo_summary = {}
        for tag in cpo_tags:
            vals = e.Scalars(tag)
            assert vals and all(torch.isfinite(torch.tensor(x.value)) for x in vals), f"Invalid CPO tag {tag}"
            cpo_summary[tag] = vals[-1].value
        assert any(x.value > 0.0 for x in e.Scalars("cpo/awac_loss")), "Expected positive cpo/awac_loss"
        report["cpo_metrics_last"] = cpo_summary

    if args.variant in WORLD_MODEL_VARIANTS:
        wm_ckpts = list(run.rglob("wm_epoch_00002.pt"))
        assert wm_ckpts, "World model epoch-2 checkpoint missing"
        wmc = torch.load(wm_ckpts[0], map_location="cpu")
        assert wmc["epoch"] >= 2 and wmc["optimizer"]["state"]
        assert all(torch.isfinite(val).all() for val in wmc["model"].values() if torch.is_tensor(val))
        wm_tags = [
            "wm/fk_gt_max_err_mm",
            "wm/palm_gt_max_err_mm",
            "wm/obs_recon_gt_mae",
            "wm/states_recon_gt_mae",
            "wm/rew_recon_gt_mae",
            "wm/train_loss",
            "wm/val_1step_loss",
            "wm/err1_p_obj_mm",
            "wm/err1_r_obj_deg",
            "wm/err1_q_rad",
            "wm/err1_ft_mm",
            "wm/err1_rew_mae",
            "wm/rollout_h4_p_obj_mm",
            "wm/rollout_h8_p_obj_mm",
            "wm/rollout_h16_p_obj_mm",
            "wm/rollout_h4_cum_rew_mae",
        ]
        wm_summary = {}
        for tag in wm_tags:
            vals = e.Scalars(tag)
            assert vals and all(torch.isfinite(torch.tensor(x.value)) for x in vals), f"Invalid WM tag {tag}"
            wm_summary[tag] = vals[-1].value
        assert wm_summary["wm/fk_gt_max_err_mm"] < 0.2, f"FK error too large: {wm_summary['wm/fk_gt_max_err_mm']} mm"
        assert wm_summary["wm/palm_gt_max_err_mm"] < 0.5, f"Palm FK error too large: {wm_summary['wm/palm_gt_max_err_mm']} mm"
        assert wm_summary["wm/obs_recon_gt_mae"] < 1e-2, f"Obs recon GT error too large: {wm_summary['wm/obs_recon_gt_mae']}"
        assert wm_summary["wm/states_recon_gt_mae"] < 1e-2, f"States recon GT error too large: {wm_summary['wm/states_recon_gt_mae']}"
        assert wm_summary["wm/rew_recon_gt_mae"] < 1e-2, f"Reward recon GT error too large: {wm_summary['wm/rew_recon_gt_mae']}"
        assert any(x.value > 0.0 for x in e.Scalars("wm/train_loss")), "Expected positive wm/train_loss"
        report["world_model_checkpoint"] = str(wm_ckpts[0])
        report["world_model_metrics_last"] = wm_summary

        if args.variant in BPTT_VARIANTS:
            bptt_tags = ["bptt/active", "bptt/loss", "bptt/imag_return", "bptt/terminal_val", "bptt/kl", "bptt/grad_norm"]
            bptt_summary = {}
            for tag in bptt_tags:
                vals = e.Scalars(tag)
                assert vals and all(torch.isfinite(torch.tensor(x.value)) for x in vals), f"Invalid BPTT tag {tag}"
                bptt_summary[tag] = vals[-1].value
            assert max(x.value for x in e.Scalars("bptt/active")) == 1.0, "BPTT never became active in smoke run"
            assert bptt_summary["bptt/grad_norm"] > 0.0, f"Expected positive bptt/grad_norm, got {bptt_summary['bptt/grad_norm']}"
            report["bptt_metrics_last"] = bptt_summary
    (run / "ablation_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
