"""Isolated Coupled Policy Optimization (CPO, ICLR 2026) for marker SAPG."""
import copy
import math
import os
import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from rl_games.algos_torch import a2c_continuous, central_value, torch_ext
from rl_games.common import common_losses
from rl_games.common.custom_utils import swap_and_flatten01


def filter_cpo(val, orig_len, repeat_idxs, num_blocks, required_mask):
    """Select leader/follower/AWAC rows matching official CPO filter_leader."""
    bsize = orig_len // num_blocks
    filtered_val = []
    if len(val) > 1:
        for i, idx in enumerate(repeat_idxs):
            if idx == 0:
                sl = slice(i * orig_len, (i + 1) * orig_len)
                filtered_val.append(val[sl][required_mask[sl]])
            else:
                start = i * orig_len + (idx - 1) * bsize
                filtered_val.append(val[start : start + bsize])
        return torch.cat(filtered_val, dim=0)

    horizon_len = required_mask.numel() // (orig_len * len(repeat_idxs))
    step_mask = required_mask[0:-1:horizon_len]
    for i, idx in enumerate(repeat_idxs):
        if idx == 0:
            sl = slice(i * orig_len, (i + 1) * orig_len)
            filtered_val.append(val[:, sl][:, step_mask[sl]])
        else:
            start = i * orig_len + (idx - 1) * bsize
            filtered_val.append(val[:, start : start + bsize])
    return torch.cat(filtered_val, dim=1)


def actor_loss_cpo(
    old_action_neglog_probs_batch,
    action_neglog_probs,
    advantage,
    is_ppo,
    curr_e_clip,
    off_policy_mask,
    awac_mask,
    leader_online_mask,
    follower_online_mask,
    lambda_awac,
    lambda_ppo,
    awac_max,
    awac_alpha,
    awac_beta,
    awac_gamma,
    enable_w,
    leader_action_log_probs=None,
):
    """Compute CPO actor loss: leader PPO + off-policy PPO + AWAC forward-KL + follower PPO."""
    old_lp = old_action_neglog_probs_batch.float()
    cur_lp = action_neglog_probs.float()
    adv = advantage.float()

    ratio = torch.exp(old_lp - cur_lp)
    if is_ppo:
        surr1 = adv * ratio
        surr2 = adv * torch.clamp(ratio, 1.0 - curr_e_clip, 1.0 + curr_e_clip)
        ppo_loss = torch.max(-surr1, -surr2)
    else:
        ppo_loss = cur_lp * adv
    ppo_mask = torch.logical_or(leader_online_mask, off_policy_mask)
    ppo_loss = ppo_loss * ppo_mask.float()

    # FP32-safe AWAC forward-KL loss: -clamp(exp(A / lambda_awac), max=awac_max) * log pi_Fi(a|s)
    # Note: action_neglog_probs = -log pi(a|s), so -w * (-cur_lp) == w * cur_lp.
    log_max = math.log(float(awac_max))
    scaled_adv = adv.detach() / float(lambda_awac)
    awac_weight = torch.exp(scaled_adv.clamp(max=log_max))
    awac_mask_f = awac_mask.float()
    offline_awac_loss = (awac_weight * cur_lp) * awac_mask_f

    if lambda_ppo != 0.0 and leader_action_log_probs is not None:
        adv_eff = -(leader_action_log_probs.float() - cur_lp) * float(lambda_ppo) + adv
    else:
        adv_eff = adv
    if is_ppo:
        f_surr1 = adv_eff * ratio
        f_surr2 = adv_eff * torch.clamp(ratio, 1.0 - curr_e_clip, 1.0 + curr_e_clip)
        online_awac_loss = torch.max(-f_surr1, -f_surr2)
    else:
        online_awac_loss = cur_lp * adv_eff
    online_awac_loss = online_awac_loss * follower_online_mask.float()

    if enable_w:
        ppo_klppo_mask = torch.logical_or(
            torch.logical_or(leader_online_mask, follower_online_mask),
            off_policy_mask,
        )
        w = (ppo_klppo_mask.numel() / ppo_klppo_mask.sum().clamp(min=1)).detach()
        ppo_loss = ppo_loss * w
        online_awac_loss = online_awac_loss * w

    ppo_term = float(awac_alpha) * ppo_loss
    awac_term = float(awac_beta) * offline_awac_loss
    follower_term = float(awac_gamma) * online_awac_loss
    a_loss = ppo_term + awac_term + follower_term

    if awac_mask.any():
        awac_weight_mean = awac_weight[awac_mask].mean()
        awac_clipped_frac = (scaled_adv[awac_mask] >= log_max).float().mean()
    else:
        zero = a_loss.new_zeros(())
        awac_weight_mean = zero
        awac_clipped_frac = zero

    info = {
        "ppo": ppo_term.mean().detach(),
        "awac": awac_term.mean().detach(),
        "follower_ppo": follower_term.mean().detach(),
        "awac_weight_mean": awac_weight_mean.detach(),
        "awac_clipped_frac": awac_clipped_frac.detach(),
    }
    return a_loss, info


class CPOCentralValue(central_value.CentralValueTrain):
    """Central critic masked to leader/follower/off-policy rows (excluding AWAC rows)."""

    def update_dataset(self, batch):
        assert self.num_agents == 1 and not self.is_rnn
        assert getattr(self, "pending_critic_mask", None) is not None
        batch = dict(batch, critic_mask=self.pending_critic_mask)
        self.pending_critic_mask = None
        if hasattr(self.model, "codec"):
            assert getattr(self, "pending_raw_returns", None) is not None
            batch["raw_returns"] = self.pending_raw_returns
            self.pending_raw_returns = None
        super().update_dataset(batch)

    def calc_gradients(self, batch):
        assert not self.multi_gpu, "This isolated CPO experiment uses one GPU"
        obs_batch = self._preproc_obs(batch["obs"])
        value_preds_batch = batch["old_values"]
        returns_batch = batch["returns"]
        actions_batch = batch["actions"]
        dones_batch = batch["dones"]
        rnn_masks_batch = batch.get("rnn_masks")
        critic_mask = batch["critic_mask"].unsqueeze(1)

        batch_dict = {
            "obs": obs_batch,
            "actions": actions_batch,
            "seq_length": self.seq_length,
            "dones": dones_batch,
        }
        if hasattr(self.model, "codec"):
            res_dict = self.model(dict(obs=obs_batch, is_train=True))
            loss = self.model.codec.loss(res_dict["logits"], batch["raw_returns"])
            if loss.ndim == 1:
                loss = loss.unsqueeze(1)
        else:
            res_dict = self.model(batch_dict)
            values = res_dict["values"]
            loss = common_losses.critic_loss(
                self.model,
                value_preds_batch,
                values,
                self.e_clip,
                returns_batch,
                self.clip_value,
            )
        loss = loss * critic_mask.to(loss.dtype)
        losses, _ = torch_ext.apply_masks([loss], rnn_masks_batch)
        loss = losses[0]

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.truncate_grads:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
        self.optimizer.step()
        return loss

    def train_net(self):
        if hasattr(self.model, "codec") and self.writter is not None:
            from .twohot import symlog

            raw = self.dataset.values_dict["raw_returns"]
            mask = self.dataset.values_dict.get("critic_mask")
            if mask is not None and mask.any():
                raw = raw[mask]
            support = self.model.codec.support
            low, high = float(support[0]), float(support[-1])
            z = symlog(raw)
            rate = ((z < low) | (z > high)).float().mean()
            self.writter.add_scalar("twohot/target_saturation_fraction", float(rate), self.frame)
            self.writter.add_scalar("twohot/absolute_raw_return_max", float(raw.abs().max()), self.frame)
        return super().train_net()


class CPOAgent(a2c_continuous.A2CAgent):
    """Opt-in Coupled Policy Optimization agent inheriting native rollout & obs/value RMS."""

    def __init__(self, base_name, params):
        native_cv = central_value.CentralValueTrain
        central_value.CentralValueTrain = CPOCentralValue
        try:
            super().__init__(base_name, params)
        finally:
            central_value.CentralValueTrain = native_cv

        assert not self.is_rnn and self.has_central_value
        assert self.expl_type.startswith("mixed_expl") and self.use_others_experience == "lf"

        self.cpo_lambda_awac = float(self.config.get("cpo_lambda_awac", 0.2))
        self.cpo_lambda_ppo = float(self.config.get("cpo_lambda_ppo", 0.0))
        self.cpo_awac_max = float(self.config.get("cpo_awac_max", 100.0))
        self.cpo_awac_alpha = float(self.config.get("cpo_awac_alpha", 1.0))
        self.cpo_awac_beta = float(self.config.get("cpo_awac_beta", 0.001))
        self.cpo_awac_gamma = float(self.config.get("cpo_awac_gamma", 1.0))
        self.cpo_enable_w = bool(self.config.get("cpo_enable_w", False))
        self._cpo_epoch_metrics = []

    def augment_batch_for_mixed_expl(self, batch_dict, extras, repeat_idxs=None):
        new_batch_dict = {}
        num_blocks = self.num_actors // self.intr_coef_block_size
        block_size = self.intr_coef_block_size
        block_len = block_size * self.horizon_length
        emb_dim = self.intr_reward_coef_embd.shape[-1]

        if repeat_idxs is None:
            num_repeat = min(num_blocks, int(self.config["off_policy_ratio"]) + 1)
            repeat_idxs = [0, 0] + [
                int(x)
                for x in np.random.choice(range(1, num_blocks), num_repeat - 1, replace=False)
            ]
            if self.multi_gpu:
                dist.broadcast_object_list(repeat_idxs, 0)

        orig_len = len(batch_dict["obses"])
        total_len = orig_len * len(repeat_idxs)
        device = batch_dict["obses"].device

        follower_online_mask = torch.zeros(total_len, dtype=torch.bool, device=device)
        follower_online_mask[: orig_len - block_len] = True
        leader_online_mask = torch.zeros(total_len, dtype=torch.bool, device=device)
        leader_online_mask[orig_len - block_len : orig_len] = True
        awac_mask = torch.zeros(total_len, dtype=torch.bool, device=device)
        awac_mask[orig_len : 2 * orig_len - block_len] = True
        off_policy_mask = torch.zeros(total_len, dtype=torch.bool, device=device)
        off_policy_mask[2 * orig_len :] = True
        required_mask = (
            follower_online_mask | leader_online_mask | awac_mask | off_policy_mask
        )

        intr_coef_embd_flat = torch.cat(
            [torch.roll(self.intr_reward_coef_embd, block_size * i, dims=0) for i in repeat_idxs],
            dim=0,
        ).repeat_interleave(self.horizon_length, dim=0)

        for key, val in batch_dict.items():
            if key in ["played_frames", "step_time"]:
                new_batch_dict[key] = val
            elif key in ["obses", "states"]:
                t = torch.cat([val] * len(repeat_idxs), dim=0)
                t[:, -emb_dim:] = intr_coef_embd_flat
                t[orig_len : 2 * orig_len - block_len, :-emb_dim] = t[
                    2 * orig_len - block_len : 2 * orig_len, :-emb_dim
                ].repeat(num_blocks - 1, 1)
                new_batch_dict[key] = filter_cpo(t, orig_len, repeat_idxs, num_blocks, required_mask)
            elif key in ["values", "returns"]:
                pass
            elif key == "rnn_states":
                if val is not None:
                    rnn_list = []
                    for s in val:
                        sc = torch.cat([s] * len(repeat_idxs), dim=1)
                        n_actors = s.shape[1]
                        sc[:, n_actors : 2 * n_actors - block_size] = sc[
                            :, 2 * n_actors - block_size : 2 * n_actors
                        ].repeat(1, num_blocks - 1, 1)
                        rnn_list.append(
                            filter_cpo(sc, n_actors, repeat_idxs, num_blocks, required_mask)
                        )
                    new_batch_dict[key] = rnn_list
                else:
                    new_batch_dict[key] = None
            else:
                t = torch.cat([val] * len(repeat_idxs), dim=0)
                leader_slice = t[2 * orig_len - block_len : 2 * orig_len]
                reps = (num_blocks - 1,) + (1,) * (t.ndim - 1)
                t[orig_len : 2 * orig_len - block_len] = leader_slice.repeat(*reps)
                new_batch_dict[key] = filter_cpo(t, orig_len, repeat_idxs, num_blocks, required_mask)

        new_batch_dict["off_policy_mask"] = filter_cpo(
            off_policy_mask, orig_len, repeat_idxs, num_blocks, required_mask
        )
        new_batch_dict["awac_mask"] = filter_cpo(
            awac_mask, orig_len, repeat_idxs, num_blocks, required_mask
        )
        new_batch_dict["leader_online_mask"] = filter_cpo(
            leader_online_mask, orig_len, repeat_idxs, num_blocks, required_mask
        )
        new_batch_dict["follower_online_mask"] = filter_cpo(
            follower_online_mask, orig_len, repeat_idxs, num_blocks, required_mask
        )

        new_returns_list = [batch_dict["returns"]]
        new_values_list = [batch_dict["values"]]

        for r_k in repeat_idxs[1:]:
            mb_rewards = extras["rewards"].clone()
            mb_obs = extras["obs"].clone()
            last_obs_and_states = {"obs": extras["last_obs"]["obs"].clone()}
            if extras["last_obs"].get("states", None) is not None:
                last_obs_and_states["states"] = extras["last_obs"]["states"].clone()
            mb_states = extras["states"].clone() if extras.get("states", None) is not None else None
            mb_intr = (
                extras["mb_intr_rewards"].clone()
                if extras.get("mb_intr_rewards", None) is not None
                else None
            )
            mb_fdones = extras["dones"].clone()
            fdones = extras["last_dones"].clone()

            if r_k == 0:
                mb_rewards[:, :-block_size, :] = mb_rewards[:, -block_size:, :].repeat(
                    1, num_blocks - 1, 1
                )
                mb_obs[:, :-block_size, :-emb_dim] = mb_obs[:, -block_size:, :-emb_dim].repeat(
                    1, num_blocks - 1, 1
                )
                last_obs_and_states["obs"][:-block_size, :-emb_dim] = last_obs_and_states["obs"][
                    -block_size:, :-emb_dim
                ].repeat(num_blocks - 1, 1)
                if mb_states is not None:
                    mb_states[:, :-block_size, :-emb_dim] = mb_states[
                        :, -block_size:, :-emb_dim
                    ].repeat(1, num_blocks - 1, 1)
                if "states" in last_obs_and_states:
                    last_obs_and_states["states"][:-block_size, :-emb_dim] = last_obs_and_states[
                        "states"
                    ][-block_size:, :-emb_dim].repeat(num_blocks - 1, 1)
                if mb_intr is not None:
                    mb_intr[:, :-block_size, :] = mb_intr[:, -block_size:, :].repeat(
                        1, num_blocks - 1, 1
                    )
                done_reps = (1, num_blocks - 1) + (1,) * (mb_fdones.ndim - 2)
                mb_fdones[:, :-block_size] = mb_fdones[:, -block_size:].repeat(*done_reps)
                fdone_reps = (num_blocks - 1,) + (1,) * (fdones.ndim - 1)
                fdones[:-block_size] = fdones[-block_size:].repeat(*fdone_reps)
            else:
                rolled_embd = torch.roll(self.intr_reward_coef_embd, block_size * r_k, dims=0)
                mb_obs[:, :, -emb_dim:] = rolled_embd
                last_obs_and_states["obs"][:, -emb_dim:] = rolled_embd
                if mb_states is not None:
                    mb_states[:, :, -emb_dim:] = rolled_embd
                if "states" in last_obs_and_states:
                    last_obs_and_states["states"][:, -emb_dim:] = rolled_embd

            flattened_mb_obs = mb_obs.reshape(-1, *mb_obs.shape[2:])
            flattened_mb_states = (
                mb_states.reshape(-1, *mb_states.shape[2:]) if mb_states is not None else None
            )
            mb_values = []
            for i in range((flattened_mb_obs.shape[0] + 8191) // 8192):
                mb_values.append(
                    self.get_values(
                        {
                            "obs": flattened_mb_obs[i * 8192 : (i + 1) * 8192],
                            "states": (
                                flattened_mb_states[i * 8192 : (i + 1) * 8192]
                                if flattened_mb_states is not None
                                else None
                            ),
                        },
                        rnn_states=None,
                    )
                )
            mb_values = torch.cat(mb_values, dim=0)
            last_values = self.get_values(last_obs_and_states, None)

            mb_values = mb_values.reshape(*mb_obs.shape[:2], *mb_values.shape[1:])
            mb_values = torch.cat([mb_values, last_values.unsqueeze(0)], dim=0)

            all_fdones = torch.cat([mb_fdones, fdones.unsqueeze(0)], dim=0)
            not_done_next = 1 - all_fdones[1:]
            if not_done_next.ndim == 2:
                not_done_next = not_done_next.unsqueeze(-1)
            intr_term = (
                torch.roll(self.intr_reward_coef, block_size * r_k, dims=0)
                .unsqueeze(0)
                .unsqueeze(2)
                * mb_intr
                if mb_intr is not None
                else 0
            )
            mb_returns = mb_rewards + intr_term + self.gamma * mb_values[1:] * not_done_next
            new_returns_list.append(swap_and_flatten01(mb_returns))
            new_values_list.append(swap_and_flatten01(mb_values[:-1]))

        new_batch_dict["returns"] = filter_cpo(
            torch.cat(new_returns_list, dim=0), orig_len, repeat_idxs, num_blocks, required_mask
        )
        new_batch_dict["values"] = filter_cpo(
            torch.cat(new_values_list, dim=0), orig_len, repeat_idxs, num_blocks, required_mask
        )
        return new_batch_dict

    def prepare_dataset(self, batch_dict, train_value_mean_std=True):
        if hasattr(self.central_value_net.model, "codec"):
            self.central_value_net.pending_raw_returns = batch_dict["returns"].detach().clone()
        critic_mask = (
            batch_dict["leader_online_mask"]
            | batch_dict["follower_online_mask"]
            | batch_dict["off_policy_mask"]
        )
        self.central_value_net.pending_critic_mask = critic_mask
        super().prepare_dataset(batch_dict, train_value_mean_std)
        self.dataset.values_dict["awac_mask"] = batch_dict["awac_mask"]
        self.dataset.values_dict["leader_online_mask"] = batch_dict["leader_online_mask"]
        self.dataset.values_dict["follower_online_mask"] = batch_dict["follower_online_mask"]

    def calc_gradients(self, input_dict):
        value_preds_batch = input_dict["old_values"]
        old_action_log_probs_batch = input_dict["old_logp_actions"]
        advantage = input_dict["advantages"]
        old_mu_batch = input_dict["mu"]
        old_sigma_batch = input_dict["sigma"]
        return_batch = input_dict["returns"]
        actions_batch = input_dict["actions"]
        obs_batch = self._preproc_obs(input_dict["obs"])

        off_policy_mask = input_dict["off_policy_mask"]
        awac_mask = input_dict["awac_mask"]
        leader_online_mask = input_dict["leader_online_mask"]
        follower_online_mask = input_dict["follower_online_mask"]
        critic_mask = leader_online_mask | follower_online_mask | off_policy_mask

        lr_mul = 1.0
        curr_e_clip = self.e_clip

        batch_dict = {
            "is_train": True,
            "prev_actions": actions_batch,
            "obs": obs_batch,
        }
        rnn_masks = None

        with torch.cuda.amp.autocast(enabled=self.mixed_precision, dtype=self.mixed_precision_dtype):
            res_dict = self.model(batch_dict)
            action_log_probs = res_dict["prev_neglogp"]
            values = res_dict["values"]
            raw_entropy = res_dict["entropy"]
            mu = res_dict["mus"]
            sigma = res_dict["sigmas"]

            leader_action_log_probs = None
            if self.cpo_lambda_ppo != 0.0:
                with torch.no_grad():
                    leader_batch_dict = copy.copy(batch_dict)
                    leader_obs = obs_batch.clone()
                    leader_obs[:, -self.intr_reward_coef_embd.shape[-1] :] = 0.0
                    leader_batch_dict["obs"] = leader_obs
                    leader_action_log_probs = self.model(leader_batch_dict)["prev_neglogp"]

            a_loss, a_info = actor_loss_cpo(
                old_action_log_probs_batch,
                action_log_probs,
                advantage,
                self.ppo,
                curr_e_clip,
                off_policy_mask,
                awac_mask,
                leader_online_mask,
                follower_online_mask,
                self.cpo_lambda_awac,
                self.cpo_lambda_ppo,
                self.cpo_awac_max,
                self.cpo_awac_alpha,
                self.cpo_awac_beta,
                self.cpo_awac_gamma,
                self.cpo_enable_w,
                leader_action_log_probs=leader_action_log_probs,
            )

            if self.has_value_loss:
                c_loss = common_losses.critic_loss(
                    self.model, value_preds_batch, values, curr_e_clip, return_batch, self.clip_value
                )
                c_loss = c_loss * critic_mask.unsqueeze(1).to(c_loss.dtype)
            else:
                c_loss = torch.zeros((len(values), 1), device=self.ppo_device)

            if self.bound_loss_type == "regularisation":
                b_loss = self.reg_loss(mu)
            elif self.bound_loss_type == "bound":
                b_loss = self.bound_loss(mu)
            else:
                b_loss = torch.zeros(len(mu), device=self.ppo_device)
            b_loss = b_loss * critic_mask.to(b_loss.dtype)

            entropy = raw_entropy * critic_mask.to(raw_entropy.dtype)

            if (
                self.expl_type.startswith("mixed_expl")
                and self.config.get("expl_reward_type") == "entropy"
            ):
                ec_candidates = self.intr_reward_coef[:: self.intr_coef_block_size]
                ec_identifiers = self.intr_reward_coef_embd[:: self.intr_coef_block_size, 0].reshape(
                    -1, 1
                )
                ec_indices = torch.argmax(
                    (obs_batch[:, -self.intr_reward_coef_embd.shape[1]] == ec_identifiers).float(),
                    dim=0,
                )
                entropy_coef = ec_candidates[ec_indices]
            elif self.expl_type.startswith("simple") and self.config.get("expl_reward_type") == "entropy":
                entropy_coef = self.intr_reward_coef
            else:
                entropy_coef = self.entropy_coef

            losses, _ = torch_ext.apply_masks(
                [
                    a_loss.unsqueeze(1),
                    c_loss,
                    (entropy_coef * entropy).unsqueeze(1),
                    b_loss.unsqueeze(1),
                ],
                rnn_masks,
            )
            a_loss_m, c_loss_m, entropy_loss_m, b_loss_m = (
                losses[0],
                losses[1],
                losses[2],
                losses[3],
            )
            loss = (
                a_loss_m
                + 0.5 * c_loss_m * self.critic_coef
                - entropy_loss_m
                + b_loss_m * self.bounds_loss_coef
            )

            if self.multi_gpu:
                self.optimizer.zero_grad()
            else:
                for param in self.model.parameters():
                    param.grad = None

        self.scaler.scale(loss).backward()
        all_grads = self.trancate_gradients_and_step()

        with torch.no_grad():
            kl_all = torch_ext.policy_kl(
                mu.detach(), sigma.detach(), old_mu_batch, old_sigma_batch, reduce=False
            )
            critic_mask_f = critic_mask.float()
            kl_dist = (kl_all * critic_mask_f).sum() / critic_mask_f.sum().clamp(min=1.0)
            lf_kl = (
                kl_all[awac_mask].mean() if awac_mask.any() else kl_all.new_zeros(())
            )

        self._cpo_epoch_metrics.append(
            {
                "ppo": float(a_info["ppo"]),
                "awac": float(a_info["awac"]),
                "follower_ppo": float(a_info["follower_ppo"]),
                "awac_weight_mean": float(a_info["awac_weight_mean"]),
                "awac_clipped_frac": float(a_info["awac_clipped_frac"]),
                "lf_kl": float(lf_kl),
            }
        )

        self.diagnostics.mini_batch(
            self,
            {
                "values": value_preds_batch,
                "returns": return_batch,
                "new_neglogp": action_log_probs,
                "old_neglogp": old_action_log_probs_batch,
                "masks": rnn_masks,
            },
            curr_e_clip,
            0,
        )

        ratio = torch.exp(old_action_log_probs_batch - action_log_probs)
        contrib = torch.logical_and(ratio < 1.0 + curr_e_clip, ratio > 1.0 - curr_e_clip).float()
        extras = {
            "on_policy_contrib": float(contrib[critic_mask].mean()) if critic_mask.any() else 0.0,
            "off_policy_contrib": 0,
            "on_policy_grads": all_grads.detach().cpu(),
            "off_policy_grads": torch.zeros_like(all_grads).cpu(),
        }
        if self.expl_type.startswith("mixed_expl"):
            bl_ids = self.intr_reward_coef_embd[:: self.intr_coef_block_size, 0].reshape(-1, 1)
            bl_idxs = torch.argmax(
                (obs_batch[:, -self.intr_reward_coef_embd.shape[1]] == bl_ids).float(), dim=0
            )
            num_blocks = self.num_actors // self.intr_coef_block_size
            extras["entropies"] = [
                torch.nan_to_num(
                    raw_entropy[(bl_idxs == i) & critic_mask].detach().mean()
                ).item()
                for i in range(num_blocks)
            ]

        self.train_result = (
            a_loss_m,
            c_loss_m,
            torch_ext.apply_masks([entropy.unsqueeze(1)], rnn_masks)[0][0],
            kl_dist,
            self.last_lr,
            lr_mul,
            mu.detach(),
            sigma.detach(),
            b_loss_m,
            extras,
        )

    def train_epoch(self):
        self._cpo_epoch_metrics = []
        res = super().train_epoch()
        if self.writer is not None and self._cpo_epoch_metrics:
            n = float(len(self._cpo_epoch_metrics))
            self.writer.add_scalar(
                "cpo/awac_loss", sum(m["awac"] for m in self._cpo_epoch_metrics) / n, self.frame
            )
            self.writer.add_scalar(
                "cpo/ppo_loss", sum(m["ppo"] for m in self._cpo_epoch_metrics) / n, self.frame
            )
            self.writer.add_scalar(
                "cpo/follower_ppo_loss",
                sum(m["follower_ppo"] for m in self._cpo_epoch_metrics) / n,
                self.frame,
            )
            self.writer.add_scalar(
                "cpo/awac_weight_mean",
                sum(m["awac_weight_mean"] for m in self._cpo_epoch_metrics) / n,
                self.frame,
            )
            self.writer.add_scalar(
                "cpo/awac_weight_clipped_frac",
                sum(m["awac_clipped_frac"] for m in self._cpo_epoch_metrics) / n,
                self.frame,
            )
            self.writer.add_scalar(
                "cpo/leader_follower_kl",
                sum(m["lf_kl"] for m in self._cpo_epoch_metrics) / n,
                self.frame,
            )
        return res
