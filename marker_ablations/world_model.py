"""Explicit physics World Model, deterministic & surrogate reward reconstructors, online evaluator, and H=4 BPTT updater."""
from pathlib import Path
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .fasttd3 import EmpiricalNormalizer
from .kinematics import (
    LeftSharpaKukaFK,
    quat_xyzw_to_rotmat,
    rotmat_delta_to_angvel,
    rotmat_geodesic_deg,
    rotmat_to_quat_xyzw,
    rotmat_to_rot6d,
    rotvec_to_rotmat,
)
from isaacgymenvs.tasks.simtoolreal.env import SimToolReal


class _WorldModelResBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PhysicsWorldModel(nn.Module):
    """Residual physics transition model over explicit state + FK fingertip features."""

    NUM_DOFS = 29
    OUT_DIM = 29 + 29 + 3 + 3 + 3 + 3 + 1  # dq, dqdot, dp, drotvec, dv, dw, done_logit = 71

    def __init__(
        self,
        fk: LeftSharpaKukaFK,
        hidden_dim: int = 512,
        num_blocks: int = 3,
    ):
        super().__init__()
        self.fk = fk
        in_dim = 29 + 29 + 29 + 3 + 1 + 6 + 3 + 3 + 15 + 5 + 3  # 126
        self.in_norm = EmpiricalNormalizer((in_dim,), clip=10.0)
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([_WorldModelResBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, self.OUT_DIM)
        # Zero-init residual head so initial step starts as identity dynamics.
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def build_features(
        self,
        q: torch.Tensor,
        q_dot: torch.Tensor,
        p_obj: torch.Tensor,
        r_obj: torch.Tensor,
        v_obj: torch.Tensor,
        w_obj: torch.Tensor,
        cur_targets: torch.Tensor,
        obj_scales: torch.Tensor,
        table_z: torch.Tensor,
        ft_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if ft_pos is None:
            ft_pos = self.fk(q)
        ft_rel_obj = ft_pos - p_obj.unsqueeze(1)
        ft_dist = torch.norm(ft_rel_obj, dim=-1)
        height_above_table = (p_obj[:, 2] - table_z).unsqueeze(-1)
        feat = torch.cat(
            [
                q.float(),
                q_dot.float(),
                (cur_targets - q).float(),
                p_obj.float(),
                height_above_table.float(),
                rotmat_to_rot6d(r_obj),
                v_obj.float(),
                w_obj.float(),
                ft_rel_obj.reshape(q.shape[0], -1).float(),
                ft_dist.float(),
                obj_scales.float(),
            ],
            dim=-1,
        )
        return feat, ft_pos

    def forward_deltas(self, feat: torch.Tensor, update_norm: bool = False) -> torch.Tensor:
        x = self.in_norm(feat, update=update_norm)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(F.silu(self.out_norm(h))).float()

    def step_state(
        self,
        state: Dict[str, torch.Tensor],
        cur_targets: torch.Tensor,
        obj_scales: torch.Tensor,
        table_z: torch.Tensor,
        q_min: torch.Tensor,
        q_max: torch.Tensor,
        update_norm: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        feat, _ = self.build_features(
            q=state["q"],
            q_dot=state["q_dot"],
            p_obj=state["p_obj"],
            r_obj=state["r_obj"],
            v_obj=state["v_obj"],
            w_obj=state["w_obj"],
            cur_targets=cur_targets,
            obj_scales=obj_scales,
            table_z=table_z,
        )
        raw = self.forward_deltas(feat, update_norm=update_norm)
        dq = raw[:, 0:29]
        dq_dot = raw[:, 29:58]
        dp_obj = raw[:, 58:61]
        drotvec = raw[:, 61:64]
        dv_obj = raw[:, 64:67]
        dw_obj = raw[:, 67:70]
        done_logit = raw[:, 70]

        q_next = torch.clamp(state["q"].float() + dq, q_min, q_max)
        q_dot_next = state["q_dot"].float() + dq_dot
        p_next = state["p_obj"].float() + dp_obj
        r_next = rotvec_to_rotmat(drotvec) @ state["r_obj"].float()
        v_next = state["v_obj"].float() + dv_obj
        w_next = state["w_obj"].float() + dw_obj
        ft_next = self.fk(q_next)

        next_state = dict(
            q=q_next,
            q_dot=q_dot_next,
            p_obj=p_next,
            r_obj=r_next,
            v_obj=v_next,
            w_obj=w_next,
            ft_pos=ft_next,
        )
        deltas = dict(
            dq=dq,
            dq_dot=dq_dot,
            dp_obj=dp_obj,
            drotvec=drotvec,
            dv_obj=dv_obj,
            dw_obj=dw_obj,
        )
        return next_state, deltas, done_logit


def reconstruct_step_reward(
    q_dot_next: torch.Tensor,
    p_obj_next: torch.Tensor,
    r_obj_next: torch.Tensor,
    v_obj_next: torch.Tensor,
    w_obj_next: torch.Tensor,
    ft_pos_next: torch.Tensor,
    history: Dict[str, torch.Tensor],
    goal_pos: torch.Tensor,
    goal_rot_mat: torch.Tensor,
    obj_init_z: torch.Tensor,
    kpt_offsets_fixed: torch.Tensor,
    cfg_scales: Dict[str, object],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Deterministic reward reconstructor matching SimToolReal.compute_kuka_reward."""
    z_lift = 0.05 + p_obj_next[:, 2] - obj_init_z
    lifting_rew = torch.clamp(z_lift, 0.0, 0.5)
    lifted_prev = history["lifted_object"].bool()
    lifted_next = (z_lift > cfg_scales["lifting_bonus_threshold"]) | lifted_prev
    just_lifted = lifted_next & (~lifted_prev)
    lift_bonus_rew = cfg_scales["lifting_bonus"] * just_lifted.float()
    lifting_rew = lifting_rew * (~lifted_next).float()

    curr_ft_dist = torch.norm(ft_pos_next - p_obj_next.unsqueeze(1), dim=-1)
    closest_ft_init = torch.where(history["closest_ft"] < 0.0, curr_ft_dist, history["closest_ft"])
    ft_deltas = torch.clamp(closest_ft_init - curr_ft_dist, 0.0, 10.0) * cfg_scales["finger_rew_coeffs"]
    fingertip_delta_rew = ft_deltas.sum(dim=-1) * (~lifted_next).float()
    closest_ft_next = torch.minimum(closest_ft_init, curr_ft_dist)

    # Fixed-size keypoints in world frame: (B, K, 3)
    obj_kpts = p_obj_next.unsqueeze(1) + torch.einsum("bij,bkj->bki", r_obj_next, kpt_offsets_fixed)
    goal_kpts = goal_pos.unsqueeze(1) + torch.einsum("bij,bkj->bki", goal_rot_mat, kpt_offsets_fixed)
    kpts_max_dist = torch.norm(obj_kpts - goal_kpts, dim=-1).max(dim=-1).values
    closest_kpt_init = torch.where(history["closest_kpt"] < 0.0, kpts_max_dist, history["closest_kpt"])
    keypoint_rew = torch.clamp(closest_kpt_init - kpts_max_dist, 0.0, 100.0) * lifted_next.float()
    closest_kpt_next = torch.minimum(closest_kpt_init, kpts_max_dist)

    keypoint_tol = history["success_tolerance"] * cfg_scales["keypoint_scale"]
    near_goal = kpts_max_dist <= keypoint_tol
    near_goal_steps_next = history["near_goal_steps"] + near_goal.long()
    bonus_rew = near_goal.float() * (cfg_scales["reach_goal_bonus"] / cfg_scales["success_steps"])

    obj_lin_pen = -torch.sum(v_obj_next.square(), dim=-1) * cfg_scales["object_lin_vel_penalty_scale"]
    obj_ang_pen = -torch.sum(w_obj_next.square(), dim=-1) * cfg_scales["object_ang_vel_penalty_scale"]
    kuka_pen = -torch.sum(torch.abs(q_dot_next[:, :7]), dim=-1) * cfg_scales["kuka_actions_penalty_scale"]
    hand_pen = -torch.sum(torch.abs(q_dot_next[:, 7:29]), dim=-1) * cfg_scales["hand_actions_penalty_scale"]

    reward = (
        fingertip_delta_rew * cfg_scales["distance_delta_rew_scale"]
        + lifting_rew * cfg_scales["lifting_rew_scale"]
        + lift_bonus_rew
        + keypoint_rew * cfg_scales["keypoint_rew_scale"]
        + kuka_pen
        + hand_pen
        + bonus_rew
        + obj_lin_pen
        + obj_ang_pen
    )
    next_hist = dict(
        lifted_object=lifted_next,
        closest_ft=closest_ft_next,
        closest_kpt=closest_kpt_next,
        near_goal_steps=near_goal_steps_next,
        success_tolerance=history["success_tolerance"],
    )
    return reward, next_hist


def compute_cur_targets(
    actions: torch.Tensor,
    q: torch.Tensor,
    prev_targets: torch.Tensor,
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    use_relative_control: bool,
    hand_dof_speed_scale: float,
    dt: float,
    arm_moving_average: float,
    hand_moving_average: float,
) -> torch.Tensor:
    """Differentiable replica of SimToolReal.pre_physics_step joint target mapping."""
    base_arm = q[:, :7].float() if use_relative_control else prev_targets[:, :7].float()
    arm_targets = torch.clamp(
        base_arm + float(hand_dof_speed_scale) * float(dt) * actions[:, :7].float(),
        q_min[:7],
        q_max[:7],
    )
    cur_arm = float(arm_moving_average) * arm_targets + (1.0 - float(arm_moving_average)) * prev_targets[:, :7].float()

    hand_targets = 0.5 * (actions[:, 7:29].float() + 1.0) * (q_max[7:29] - q_min[7:29]) + q_min[7:29]
    cur_hand = float(hand_moving_average) * hand_targets + (1.0 - float(hand_moving_average)) * prev_targets[:, 7:29].float()
    cur_hand = torch.clamp(cur_hand, q_min[7:29], q_max[7:29])
    return torch.cat([cur_arm, cur_hand], dim=-1)


def build_obs_and_state(
    fk: LeftSharpaKukaFK,
    q: torch.Tensor,
    q_dot: torch.Tensor,
    prev_targets: torch.Tensor,
    p_obj: torch.Tensor,
    r_obj: torch.Tensor,
    v_obj: torch.Tensor,
    w_obj: torch.Tensor,
    palm_vel: torch.Tensor,
    goal_pos: torch.Tensor,
    goal_rot_mat: torch.Tensor,
    kpt_offsets_obs: torch.Tensor,
    obj_scales_obs: torch.Tensor,
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    closest_kpt_max_dist: torch.Tensor,
    closest_ft_dist: torch.Tensor,
    lifted_object: torch.Tensor,
    progress_buf: torch.Tensor,
    successes: torch.Tensor,
    rew_buf: torch.Tensor,
    obs_list: Sequence[str],
    state_list: Sequence[str],
    clamp_abs: float = 10.0,
    ref_palm_quat: Optional[torch.Tensor] = None,
    ref_obj_quat: Optional[torch.Tensor] = None,
    coef_id: Optional[torch.Tensor] = None,
    ft_pos: Optional[torch.Tensor] = None,
    palm_center_pos: Optional[torch.Tensor] = None,
    palm_rot: Optional[torch.Tensor] = None,
    palm_quat: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably reconstruct clean SimToolReal obs_buf and states_buf from explicit state."""
    bsz = q.shape[0]
    if ft_pos is None or palm_center_pos is None or palm_rot is None or palm_quat is None:
        ft_pos, palm_center_pos, palm_rot, palm_quat = fk.forward_with_palm(q, ref_palm_quat=ref_palm_quat)

    obj_quat = rotmat_to_quat_xyzw(r_obj, ref_quat=ref_obj_quat)
    obj_kpts = p_obj.unsqueeze(1) + torch.einsum("bij,bkj->bki", r_obj.float(), kpt_offsets_obs.float())
    goal_kpts = goal_pos.unsqueeze(1) + torch.einsum("bij,bkj->bki", goal_rot_mat.float(), kpt_offsets_obs.float())
    keypoints_rel_palm = (obj_kpts - palm_center_pos.unsqueeze(1)).reshape(bsz, -1)
    keypoints_rel_goal = (obj_kpts - goal_kpts).reshape(bsz, -1)
    fingertip_pos_rel_palm = (ft_pos - palm_center_pos.unsqueeze(1)).reshape(bsz, -1)

    obs_dict: Dict[str, torch.Tensor] = {
        "joint_pos": (2.0 * q.float() - q_max - q_min) / (q_max - q_min),
        "joint_vel": q_dot.float(),
        "prev_action_targets": prev_targets.float(),
        "palm_pos": palm_center_pos,
        "palm_rot": palm_quat,
        "palm_vel": palm_vel.float(),
        "object_rot": obj_quat,
        "object_vel": torch.cat([v_obj.float(), w_obj.float()], dim=-1),
        "keypoints_rel_palm": keypoints_rel_palm,
        "keypoints_rel_goal": keypoints_rel_goal,
        "fingertip_pos_rel_palm": fingertip_pos_rel_palm,
        "object_scales": obj_scales_obs.float(),
        "closest_keypoint_max_dist": closest_kpt_max_dist.float().unsqueeze(-1),
        "closest_fingertip_dist": closest_ft_dist.float(),
        "lifted_object": lifted_object.float().unsqueeze(-1),
        "progress": torch.log(progress_buf.float() / 10.0 + 1.0).unsqueeze(-1),
        "successes": torch.log(successes.float() + 1.0).unsqueeze(-1),
        "reward": 0.01 * rew_buf.float().unsqueeze(-1),
    }

    states = torch.cat([obs_dict[k].reshape(bsz, -1) for k in state_list], dim=-1)
    obs = torch.cat([obs_dict[k].reshape(bsz, -1) for k in obs_list], dim=-1)
    if clamp_abs > 0.0:
        obs = torch.clamp(obs, -clamp_abs, clamp_abs)
        states = torch.clamp(states, -clamp_abs, clamp_abs)
    if coef_id is not None:
        cid = coef_id.reshape(bsz, -1).float()
        obs = torch.cat([obs, cid], dim=-1)
        states = torch.cat([states, cid], dim=-1)
    return obs, states, ft_pos, palm_center_pos, palm_rot


def reconstruct_surrogate_reward(
    q_dot_next: torch.Tensor,
    p_obj_next: torch.Tensor,
    r_obj_next: torch.Tensor,
    v_obj_next: torch.Tensor,
    w_obj_next: torch.Tensor,
    ft_pos_next: torch.Tensor,
    history: Dict[str, torch.Tensor],
    goal_pos: torch.Tensor,
    goal_rot_mat: torch.Tensor,
    obj_init_z: torch.Tensor,
    kpt_offsets_fixed: torch.Tensor,
    cfg_scales: Dict[str, object],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Smooth differentiable reward surrogate used ONLY inside World Model BPTT imagination."""
    z_lift = 0.05 + p_obj_next[:, 2] - obj_init_z
    lifted_prev_soft = history["lifted_soft"].float().clamp(0.0, 1.0)
    lift_prob = torch.sigmoid((z_lift - cfg_scales["lifting_bonus_threshold"]) / 0.015)
    soft_new_lift = (1.0 - lifted_prev_soft) * lift_prob
    lift_bonus_rew = cfg_scales["lifting_bonus"] * soft_new_lift
    lifted_next_soft = torch.clamp(lifted_prev_soft + soft_new_lift, 0.0, 1.0)
    lifting_rew = torch.clamp(z_lift, 0.0, 0.5) * (1.0 - lifted_next_soft)

    curr_ft_dist = torch.norm(ft_pos_next - p_obj_next.unsqueeze(1), dim=-1)
    closest_ft_init = torch.where(history["closest_ft"] < 0.0, curr_ft_dist.detach(), history["closest_ft"])
    ft_deltas = torch.clamp(closest_ft_init - curr_ft_dist, 0.0, 10.0) * cfg_scales["finger_rew_coeffs"]
    fingertip_delta_rew = ft_deltas.sum(dim=-1) * (1.0 - lifted_next_soft)
    closest_ft_next = torch.minimum(closest_ft_init, curr_ft_dist)

    obj_kpts = p_obj_next.unsqueeze(1) + torch.einsum("bij,bkj->bki", r_obj_next, kpt_offsets_fixed)
    goal_kpts = goal_pos.unsqueeze(1) + torch.einsum("bij,bkj->bki", goal_rot_mat, kpt_offsets_fixed)
    kpts_max_dist = torch.norm(obj_kpts - goal_kpts, dim=-1).max(dim=-1).values
    closest_kpt_init = torch.where(history["closest_kpt"] < 0.0, kpts_max_dist.detach(), history["closest_kpt"])
    keypoint_rew = torch.clamp(closest_kpt_init - kpts_max_dist, 0.0, 100.0) * lifted_next_soft
    closest_kpt_next = torch.minimum(closest_kpt_init, kpts_max_dist)

    keypoint_tol = history["success_tolerance"] * cfg_scales["keypoint_scale"]
    reach_temp = torch.clamp(0.25 * keypoint_tol, min=0.003, max=0.015)
    reach_prob = torch.sigmoid((keypoint_tol - kpts_max_dist) / reach_temp)
    bonus_rew = reach_prob * (cfg_scales["reach_goal_bonus"] / cfg_scales["success_steps"])

    obj_lin_pen = -torch.sum(v_obj_next.square(), dim=-1) * cfg_scales["object_lin_vel_penalty_scale"]
    obj_ang_pen = -torch.sum(w_obj_next.square(), dim=-1) * cfg_scales["object_ang_vel_penalty_scale"]
    kuka_pen = -torch.sum(torch.abs(q_dot_next[:, :7]), dim=-1) * cfg_scales["kuka_actions_penalty_scale"]
    hand_pen = -torch.sum(torch.abs(q_dot_next[:, 7:29]), dim=-1) * cfg_scales["hand_actions_penalty_scale"]
    fall_pen_scale = float(cfg_scales.get("fall_penalty", 0.0))
    fall_dist = float(cfg_scales.get("fall_dist", 0.24))
    fall_pen = -fall_pen_scale * torch.sigmoid((fall_dist - p_obj_next[:, 2]) / 0.02) if fall_pen_scale != 0.0 else 0.0

    reward = (
        fingertip_delta_rew * cfg_scales["distance_delta_rew_scale"]
        + lifting_rew * cfg_scales["lifting_rew_scale"]
        + lift_bonus_rew
        + keypoint_rew * cfg_scales["keypoint_rew_scale"]
        + kuka_pen
        + hand_pen
        + bonus_rew
        + obj_lin_pen
        + obj_ang_pen
        + fall_pen
    )
    next_hist = dict(
        lifted_soft=lifted_next_soft,
        closest_ft=closest_ft_next,
        closest_kpt=closest_kpt_next,
        near_goal_steps=history["near_goal_steps"],
        success_tolerance=history["success_tolerance"],
    )
    return reward, next_hist


def _diff_norm_obs(model: nn.Module, observation: torch.Tensor) -> torch.Tensor:
    """Differentiable replica of BaseModelNetwork.norm_obs (requires model.eval())."""
    if getattr(model, "normalize_input", False):
        idx = getattr(model, "extra_info_start_idx", None)
        if idx is not None:
            return torch.cat([model.running_mean_std(observation[:, :idx]), observation[:, idx:]], dim=1)
        return model.running_mean_std(observation)
    return observation


def _diff_denorm_value(model: nn.Module, value: torch.Tensor) -> torch.Tensor:
    """Differentiable replica of BaseModelNetwork.denorm_value (requires model.eval())."""
    if getattr(model, "normalize_value", False):
        return model.value_mean_std(value, denorm=True)
    return value


def _diff_actor_dist(actor_model: nn.Module, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiably compute Gaussian (mu, sigma) from actor_model without updating running stats."""
    x = _diff_norm_obs(actor_model, obs)
    mu, logstd, _, _ = actor_model.a2c_network({"obs": x, "is_train": True})
    sigma = torch.exp(logstd)
    return mu, sigma


def _diff_critic_value(cv_model: nn.Module, states: torch.Tensor) -> torch.Tensor:
    """Differentiably evaluate unnormalized central value V(s) from frozen critic."""
    x = _diff_norm_obs(cv_model, states)
    val_norm, _ = cv_model.a2c_network({"obs": x, "is_train": False})
    return _diff_denorm_value(cv_model, val_norm)


def _gaussian_kl(mu_p: torch.Tensor, sigma_p: torch.Tensor, mu_q: torch.Tensor, sigma_q: torch.Tensor) -> torch.Tensor:
    """Mean batch KL(N(mu_p, sigma_p^2) || N(mu_q, sigma_q^2)) summed over action dims."""
    var_q = (sigma_q * sigma_q).clamp(min=1e-12)
    kl_elem = (
        torch.log(sigma_q.clamp(min=1e-8) / sigma_p.clamp(min=1e-8))
        + (sigma_p * sigma_p + (mu_p - mu_q).square()) / (2.0 * var_q)
        - 0.5
    )
    return kl_elem.sum(dim=-1).mean()


class WorldModelTransitionBuffer:
    """Pure-GPU ring buffer of valid single-step physical transitions."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.size = 0
        self.write_idx = 0

        self.q = torch.zeros((self.capacity, 29), dtype=torch.float32, device=device)
        self.q_dot = torch.zeros((self.capacity, 29), dtype=torch.float32, device=device)
        self.p_obj = torch.zeros((self.capacity, 3), dtype=torch.float32, device=device)
        self.q_obj = torch.zeros((self.capacity, 4), dtype=torch.float32, device=device)
        self.v_obj = torch.zeros((self.capacity, 3), dtype=torch.float32, device=device)
        self.w_obj = torch.zeros((self.capacity, 3), dtype=torch.float32, device=device)
        self.cur_targets = torch.zeros((self.capacity, 29), dtype=torch.float32, device=device)
        self.obj_scales = torch.zeros((self.capacity, 3), dtype=torch.float32, device=device)
        self.table_z = torch.zeros((self.capacity,), dtype=torch.float32, device=device)

        self.next_q = torch.zeros((self.capacity, 29), dtype=torch.float32, device=device)
        self.next_q_dot = torch.zeros((self.capacity, 29), dtype=torch.float32, device=device)
        self.next_p_obj = torch.zeros((self.capacity, 3), dtype=torch.float32, device=device)
        self.next_q_obj = torch.zeros((self.capacity, 4), dtype=torch.float32, device=device)
        self.next_v_obj = torch.zeros((self.capacity, 3), dtype=torch.float32, device=device)
        self.next_w_obj = torch.zeros((self.capacity, 3), dtype=torch.float32, device=device)
        self.done = torch.zeros((self.capacity,), dtype=torch.float32, device=device)

    @torch.no_grad()
    def add(self, batch: Dict[str, torch.Tensor]) -> None:
        n = int(batch["q"].shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            sl = slice(n - self.capacity, n)
            for name in self._fields():
                getattr(self, name).copy_(batch[name][sl])
            self.size = self.capacity
            self.write_idx = 0
            return

        end = self.write_idx + n
        if end <= self.capacity:
            for name in self._fields():
                getattr(self, name)[self.write_idx : end] = batch[name]
        else:
            first = self.capacity - self.write_idx
            rem = n - first
            for name in self._fields():
                buf = getattr(self, name)
                src = batch[name]
                buf[self.write_idx :] = src[:first]
                buf[:rem] = src[first:]
        self.write_idx = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def _fields(self) -> Sequence[str]:
        return (
            "q",
            "q_dot",
            "p_obj",
            "q_obj",
            "v_obj",
            "w_obj",
            "cur_targets",
            "obj_scales",
            "table_z",
            "next_q",
            "next_q_dot",
            "next_p_obj",
            "next_q_obj",
            "next_v_obj",
            "next_w_obj",
            "done",
        )

    @torch.no_grad()
    def sample(self, batch_size: int, generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device, generator=generator)
        return {name: getattr(self, name)[idx] for name in self._fields()}


class SimToolRealWorldModelEnv(SimToolReal):
    """Unmodified SimToolReal physics + passive trajectory snapshot on a fixed env subset."""

    def _init_wm_capture(self) -> None:
        num_envs = int(self.num_envs)
        wm_n = min(num_envs, 4096)
        stride = max(1, num_envs // wm_n)
        env_ids = torch.arange(0, num_envs, stride, device=self.device, dtype=torch.long)[:wm_n]
        self._wm_env_ids = env_ids
        self._wm_obj_indices = self.object_indices[env_ids].long()
        self._wm_num_envs = int(env_ids.numel())
        self._wm_buf_len = 64
        self._wm_total_steps = 0

        # Deterministic 7/8 train vs 1/8 validation split interleaved across all blocks.
        local_idx = torch.arange(self._wm_num_envs, device=self.device, dtype=torch.long)
        self._wm_val_mask = (local_idx % 8) == 7
        self._wm_train_mask = ~self._wm_val_mask
        self._wm_train_local = local_idx[self._wm_train_mask]
        self._wm_val_local = local_idx[self._wm_val_mask]

        t_len, n_wm = self._wm_buf_len, self._wm_num_envs
        d = self.device
        self._wm_buf = {
            "q": torch.zeros((t_len, n_wm, 29), dtype=torch.float32, device=d),
            "q_dot": torch.zeros((t_len, n_wm, 29), dtype=torch.float32, device=d),
            "p_obj": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "q_obj": torch.zeros((t_len, n_wm, 4), dtype=torch.float32, device=d),
            "v_obj": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "w_obj": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "cur_targets": torch.zeros((t_len, n_wm, 29), dtype=torch.float32, device=d),
            "obj_scales": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "table_z": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "obj_init_z": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "goal_pose": torch.zeros((t_len, n_wm, 7), dtype=torch.float32, device=d),
            "obj_scales_obs": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "kpt_offsets_obs": torch.zeros((t_len, n_wm, self.num_keypoints, 3), dtype=torch.float32, device=d),
            "prev_targets": torch.zeros((t_len, n_wm, 29), dtype=torch.float32, device=d),
            "palm_pos": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "palm_rot": torch.zeros((t_len, n_wm, 4), dtype=torch.float32, device=d),
            "palm_vel": torch.zeros((t_len, n_wm, 6), dtype=torch.float32, device=d),
            "pre_closest_ft": torch.zeros((t_len, n_wm, 5), dtype=torch.float32, device=d),
            "pre_lifted": torch.zeros((t_len, n_wm), dtype=torch.bool, device=d),
            "pre_closest_kpt": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "pre_near_steps": torch.zeros((t_len, n_wm), dtype=torch.long, device=d),
            "pre_progress": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "pre_successes": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "pre_rew": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "tol": torch.zeros((t_len,), dtype=torch.float32, device=d),
            "next_q": torch.zeros((t_len, n_wm, 29), dtype=torch.float32, device=d),
            "next_q_dot": torch.zeros((t_len, n_wm, 29), dtype=torch.float32, device=d),
            "next_p_obj": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "next_q_obj": torch.zeros((t_len, n_wm, 4), dtype=torch.float32, device=d),
            "next_v_obj": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "next_w_obj": torch.zeros((t_len, n_wm, 3), dtype=torch.float32, device=d),
            "next_ft_gt": torch.zeros((t_len, n_wm, 5, 3), dtype=torch.float32, device=d),
            "next_rew": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "next_done": torch.zeros((t_len, n_wm), dtype=torch.bool, device=d),
            "next_goal_reset": torch.zeros((t_len, n_wm), dtype=torch.bool, device=d),
        }
        self._wm_last: Optional[Dict[str, torch.Tensor]] = None
        self._wm_pending_slot = None
        self._wm_ready = True

    def pre_physics_step(self, actions, joint_pos_targets=None):
        if not getattr(self, "_wm_ready", False):
            self._init_wm_capture()
        ids = self._wm_env_ids
        prev_targets_before = self.prev_targets[ids, :29].clone()
        super().pre_physics_step(actions, joint_pos_targets=joint_pos_targets)

        slot = self._wm_total_steps % self._wm_buf_len
        obj_idx = self._wm_obj_indices
        buf = self._wm_buf
        noise_mult = self.object_scale_noise_multiplier[ids]
        buf["q"][slot].copy_(self.arm_hand_dof_pos[ids, :29])
        buf["q_dot"][slot].copy_(self.arm_hand_dof_vel[ids, :29])
        obj_st = self.root_state_tensor[obj_idx, 0:13]
        buf["p_obj"][slot].copy_(obj_st[:, 0:3])
        buf["q_obj"][slot].copy_(obj_st[:, 3:7])
        buf["v_obj"][slot].copy_(obj_st[:, 7:10])
        buf["w_obj"][slot].copy_(obj_st[:, 10:13])
        buf["cur_targets"][slot].copy_(self.cur_targets[ids, :29])
        buf["prev_targets"][slot].copy_(prev_targets_before)
        buf["obj_scales"][slot].copy_(self.object_scales[ids])
        buf["obj_scales_obs"][slot].copy_(self.object_scales[ids] * noise_mult)
        buf["kpt_offsets_obs"][slot].copy_(self.object_keypoint_offsets[ids] * noise_mult.unsqueeze(1))
        buf["table_z"][slot].copy_(self.table_init_state[ids, 2])
        buf["obj_init_z"][slot].copy_(self.object_init_state[ids, 2])
        buf["goal_pose"][slot].copy_(self.goal_states[ids, 0:7])
        if hasattr(self, "palm_center_pos"):
            buf["palm_pos"][slot].copy_(self.palm_center_pos[ids])
        if hasattr(self, "_palm_state"):
            buf["palm_rot"][slot].copy_(self._palm_state[ids, 3:7])
            buf["palm_vel"][slot].copy_(self._palm_state[ids, 7:13])
        buf["pre_closest_ft"][slot].copy_(self.closest_fingertip_dist[ids])
        buf["pre_lifted"][slot].copy_(self.lifted_object[ids].bool())
        pre_kpt = (
            self.closest_keypoint_max_dist_fixed_size[ids]
            if self.cfg["env"]["fixedSizeKeypointReward"]
            else self.closest_keypoint_max_dist[ids]
        )
        buf["pre_closest_kpt"][slot].copy_(pre_kpt)
        buf["pre_near_steps"][slot].copy_(self.near_goal_steps[ids].long())
        buf["pre_progress"][slot].copy_(self.progress_buf[ids].float())
        buf["pre_successes"][slot].copy_(self.successes[ids].float())
        buf["pre_rew"][slot].copy_(self.rew_buf[ids].float())
        self._wm_pending_slot = slot

    def post_physics_step(self):
        super().post_physics_step()
        slot = getattr(self, "_wm_pending_slot", None)
        if slot is None:
            return
        ids = self._wm_env_ids
        buf = self._wm_buf
        buf["tol"][slot] = float(self.success_tolerance)
        buf["next_q"][slot].copy_(self.arm_hand_dof_pos[ids, :29])
        buf["next_q_dot"][slot].copy_(self.arm_hand_dof_vel[ids, :29])
        buf["next_p_obj"][slot].copy_(self.object_pos[ids])
        buf["next_q_obj"][slot].copy_(self.object_rot[ids])
        buf["next_v_obj"][slot].copy_(self.object_linvel[ids])
        buf["next_w_obj"][slot].copy_(self.object_angvel[ids])
        buf["next_ft_gt"][slot].copy_(self.fingertip_pos_offset[ids])
        buf["next_rew"][slot].copy_(self.rew_buf[ids])
        buf["next_done"][slot].copy_(self.reset_buf[ids].bool())
        buf["next_goal_reset"][slot].copy_(self.reset_goal_buf[ids].bool())

        noise_mult = self.object_scale_noise_multiplier[ids]
        next_kpt = (
            self.closest_keypoint_max_dist_fixed_size[ids]
            if self.cfg["env"]["fixedSizeKeypointReward"]
            else self.closest_keypoint_max_dist[ids]
        )
        self._wm_last = {
            "q": self.arm_hand_dof_pos[ids, :29].clone(),
            "q_dot": self.arm_hand_dof_vel[ids, :29].clone(),
            "prev_targets": self.prev_targets[ids, :29].clone(),
            "p_obj": self.object_pos[ids].clone(),
            "q_obj": self.object_rot[ids].clone(),
            "v_obj": self.object_linvel[ids].clone(),
            "w_obj": self.object_angvel[ids].clone(),
            "palm_pos": self.palm_center_pos[ids].clone(),
            "palm_rot": self._palm_state[ids, 3:7].clone(),
            "palm_vel": self._palm_state[ids, 7:13].clone(),
            "goal_pose": self.goal_states[ids, 0:7].clone(),
            "obj_scales_obs": (self.object_scales[ids] * noise_mult).clone(),
            "kpt_offsets_obs": (self.object_keypoint_offsets[ids] * noise_mult.unsqueeze(1)).clone(),
            "closest_kpt": next_kpt.clone(),
            "closest_ft": self.closest_fingertip_dist[ids].clone(),
            "lifted": self.lifted_object[ids].float().clone(),
            "progress": self.progress_buf[ids].float().clone(),
            "successes": self.successes[ids].float().clone(),
            "rew": self.rew_buf[ids].float().clone(),
            "obs_gt": self.obs_buf[ids].clone(),
            "states_gt": self.states_buf[ids].clone(),
        }
        self._wm_total_steps += 1
        self._wm_pending_slot = None


class WorldModelTrainer:
    """Online trainer, open-loop evaluator, and optional H=4 BPTT updater for PhysicsWorldModel."""

    DELTA_MINS = (1e-3, 1e-2, 1e-4, 1e-3, 1e-3, 1e-2)  # q, qdot, p, rot, v, w

    def __init__(
        self,
        env: SimToolRealWorldModelEnv,
        horizon_length: int,
        experiment_dir: Path,
        save_frequency: int,
        bptt_cfg: Optional[Dict[str, object]] = None,
    ):
        self.env = env
        self.device = env.device
        self.horizon_length = int(horizon_length)
        self.wm_dir = Path(experiment_dir) / "world_model"
        self.wm_dir.mkdir(parents=True, exist_ok=True)
        self.save_frequency = int(save_frequency)

        bcfg = dict(bptt_cfg or {})
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(bcfg.get("seed", 42)))

        self.bptt_enabled = bool(bcfg.get("enabled", False))
        self.bptt_horizon = int(bcfg.get("horizon", 4))
        default_bptt_bsz = 64 if int(env.num_envs) <= 256 else 1024
        self.bptt_batch_size = int(bcfg.get("batch_size", default_bptt_bsz))
        self.bptt_steps_per_epoch = int(bcfg.get("steps_per_epoch", 2))
        self.bptt_lr = float(bcfg.get("lr", 1e-4))
        self.bptt_kl_coef = float(bcfg.get("kl_coef", 0.5))
        self.bptt_grad_clip = float(bcfg.get("grad_clip", 0.5))
        self.bptt_warmup_epochs = int(bcfg.get("warmup_epochs", 100))
        self.bptt_max_wm_val_loss = float(bcfg.get("max_wm_val_loss", 3.0))
        self.bptt_gamma = float(bcfg.get("gamma", 0.995))
        self.bptt_reward_scale = float(bcfg.get("reward_scale", 0.01))
        self._bptt_opt: Optional[torch.optim.Optimizer] = None

        root = Path(__file__).resolve().parents[1]
        urdf_path = root / "assets" / env.cfg["env"]["asset"]["robot"]
        palm_offset = [float(v) for v in env.palm_offset] if hasattr(env, "palm_offset") else (0.0, -0.02, 0.16)
        fk = LeftSharpaKukaFK(
            urdf_path=urdf_path,
            dof_names=list(env.joint_names),
            fingertip_links=list(env.fingertips),
            fingertip_offsets=env.fingertip_offsets[0].detach().cpu().tolist(),
            base_pos=(0.0, 0.8, 0.0),
            base_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            palm_link="iiwa14_link_7",
            palm_offset=palm_offset,
        ).to(self.device)
        self.model = PhysicsWorldModel(fk=fk, hidden_dim=512, num_blocks=3).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4, weight_decay=1e-4)

        self.q_min = env.arm_hand_dof_lower_limits[:29].to(self.device).float()
        self.q_max = env.arm_hand_dof_upper_limits[:29].to(self.device).float()
        self.use_relative_control = bool(env.use_relative_control)
        self.hand_dof_speed_scale = float(env.hand_dof_speed_scale)
        self.sim_dt = float(env.dt)
        self.control_dt = float(getattr(env, "control_dt", env.dt * getattr(env, "control_freq_inv", 1)))
        self.arm_moving_average = float(env.arm_moving_average)
        self.hand_moving_average = float(env.hand_moving_average)
        self.clamp_abs_observations = float(getattr(env, "clamp_abs_observations", 10.0))
        self.obs_list = list(env.obs_list)
        self.state_list = list(env.state_list)

        self.kpt_offsets_sub = env.object_keypoint_offsets_fixed_size[env._wm_env_ids].to(self.device).float()
        fc = env.finger_rew_coeffs.to(self.device).float()
        self.finger_rew_coeffs_sub = fc[env._wm_env_ids] if fc.ndim == 2 else fc.unsqueeze(0).expand(env._wm_num_envs, -1)

        self.cfg_scales = {
            "distance_delta_rew_scale": float(env.distance_delta_rew_scale),
            "lifting_rew_scale": float(env.lifting_rew_scale),
            "lifting_bonus": float(env.lifting_bonus),
            "lifting_bonus_threshold": float(env.lifting_bonus_threshold),
            "keypoint_rew_scale": float(env.keypoint_rew_scale),
            "kuka_actions_penalty_scale": float(env.kuka_actions_penalty_scale),
            "hand_actions_penalty_scale": float(env.hand_actions_penalty_scale),
            "object_lin_vel_penalty_scale": float(env.object_lin_vel_penalty_scale),
            "object_ang_vel_penalty_scale": float(env.object_ang_vel_penalty_scale),
            "reach_goal_bonus": float(env.reach_goal_bonus),
            "success_steps": float(env.success_steps),
            "keypoint_scale": float(env.keypoint_scale),
            "fall_penalty": float(getattr(env, "fall_penalty", 0.0)),
            "fall_dist": float(getattr(env, "fall_dist", 0.24)),
            "finger_rew_coeffs": self.finger_rew_coeffs_sub,
        }

        buf_cap = 8192 if int(env.num_envs) <= 256 else 524288
        self.replay = WorldModelTransitionBuffer(capacity=buf_cap, device=self.device)
        self.batch_size_1step = 1024 if int(env.num_envs) <= 256 else 8192
        self.batch_size_kstep = 128 if int(env.num_envs) <= 256 else 2048
        self.delta_scale = torch.tensor([0.02, 0.25, 0.005, 0.05, 0.05, 0.3], dtype=torch.float32, device=self.device)
        self.rollout_horizons = (4, 8, 16) if self.horizon_length < 32 else (4, 8, 16, 32)
        self.last_train_loss = 0.0
        self.last_val_loss = float("inf")

    def _get_epoch_window(self) -> Dict[str, torch.Tensor]:
        t_len = self.horizon_length
        slots = (self.env._wm_total_steps - t_len + torch.arange(t_len, device=self.device)) % self.env._wm_buf_len
        return {k: v[slots] for k, v in self.env._wm_buf.items()}

    def _compute_step_loss(
        self,
        pred_state: Dict[str, torch.Tensor],
        done_logit: torch.Tensor,
        tgt_q: torch.Tensor,
        tgt_qdot: torch.Tensor,
        tgt_p: torch.Tensor,
        tgt_r: torch.Tensor,
        tgt_v: torch.Tensor,
        tgt_w: torch.Tensor,
        tgt_done: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        sc = self.delta_scale
        l_q = F.smooth_l1_loss((pred_state["q"] - tgt_q) / sc[0], torch.zeros_like(tgt_q))
        l_qd = F.smooth_l1_loss((pred_state["q_dot"] - tgt_qdot) / sc[1], torch.zeros_like(tgt_qdot))
        l_p = F.smooth_l1_loss((pred_state["p_obj"] - tgt_p) / sc[2], torch.zeros_like(tgt_p))
        l_r = F.smooth_l1_loss((pred_state["r_obj"] - tgt_r) / sc[3], torch.zeros_like(tgt_r))
        l_v = F.smooth_l1_loss((pred_state["v_obj"] - tgt_v) / sc[4], torch.zeros_like(tgt_v))
        l_w = F.smooth_l1_loss((pred_state["w_obj"] - tgt_w) / sc[5], torch.zeros_like(tgt_w))
        loss = l_q + l_qd + l_p + l_r + l_v + l_w
        if tgt_done is not None:
            loss = loss + 0.1 * F.binary_cross_entropy_with_logits(done_logit, tgt_done.float())
        return loss

    @torch.no_grad()
    def _update_delta_scale(self, batch: Dict[str, torch.Tensor]) -> None:
        r_prev = quat_xyzw_to_rotmat(batch["q_obj"])
        r_next = quat_xyzw_to_rotmat(batch["next_q_obj"])
        r_err = (r_next - r_prev).reshape(r_prev.shape[0], -1).norm(dim=-1).mean() / 1.4142135
        cur = torch.stack(
            [
                (batch["next_q"] - batch["q"]).abs().mean(),
                (batch["next_q_dot"] - batch["q_dot"]).abs().mean(),
                (batch["next_p_obj"] - batch["p_obj"]).abs().mean(),
                r_err,
                (batch["next_v_obj"] - batch["v_obj"]).abs().mean(),
                (batch["next_w_obj"] - batch["w_obj"]).abs().mean(),
            ]
        )
        mins = torch.tensor(self.DELTA_MINS, dtype=torch.float32, device=self.device)
        self.delta_scale.mul_(0.98).add_(torch.maximum(cur, mins), alpha=0.02)

    def _train_step(self, win: Dict[str, torch.Tensor], max_epochs: int) -> None:
        tr = self.env._wm_train_local
        t_len = self.horizon_length
        n_tr = tr.numel()
        flat = {
            "q": win["q"][:, tr].reshape(t_len * n_tr, 29),
            "q_dot": win["q_dot"][:, tr].reshape(t_len * n_tr, 29),
            "p_obj": win["p_obj"][:, tr].reshape(t_len * n_tr, 3),
            "q_obj": win["q_obj"][:, tr].reshape(t_len * n_tr, 4),
            "v_obj": win["v_obj"][:, tr].reshape(t_len * n_tr, 3),
            "w_obj": win["w_obj"][:, tr].reshape(t_len * n_tr, 3),
            "cur_targets": win["cur_targets"][:, tr].reshape(t_len * n_tr, 29),
            "obj_scales": win["obj_scales"][:, tr].reshape(t_len * n_tr, 3),
            "table_z": win["table_z"][:, tr].reshape(t_len * n_tr),
            "next_q": win["next_q"][:, tr].reshape(t_len * n_tr, 29),
            "next_q_dot": win["next_q_dot"][:, tr].reshape(t_len * n_tr, 29),
            "next_p_obj": win["next_p_obj"][:, tr].reshape(t_len * n_tr, 3),
            "next_q_obj": win["next_q_obj"][:, tr].reshape(t_len * n_tr, 4),
            "next_v_obj": win["next_v_obj"][:, tr].reshape(t_len * n_tr, 3),
            "next_w_obj": win["next_w_obj"][:, tr].reshape(t_len * n_tr, 3),
            "done": win["next_done"][:, tr].reshape(t_len * n_tr).float(),
        }
        self.replay.add(flat)
        self._update_delta_scale(flat)

        self.model.train()
        bsz = min(self.batch_size_1step, self.replay.size)
        num_1step = 4 if max_epochs <= 10 else 16
        losses = []
        for upd in range(num_1step):
            b = self.replay.sample(bsz, generator=self._rng)
            r0 = quat_xyzw_to_rotmat(b["q_obj"])
            r_tgt = quat_xyzw_to_rotmat(b["next_q_obj"])
            st0 = dict(q=b["q"], q_dot=b["q_dot"], p_obj=b["p_obj"], r_obj=r0, v_obj=b["v_obj"], w_obj=b["w_obj"])
            pred, _, done_logit = self.model.step_state(
                st0, b["cur_targets"], b["obj_scales"], b["table_z"], self.q_min, self.q_max, update_norm=(upd < 2)
            )
            loss = self._compute_step_loss(
                pred, done_logit, b["next_q"], b["next_q_dot"], b["next_p_obj"], r_tgt, b["next_v_obj"], b["next_w_obj"], b["done"]
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(float(loss.detach().item()))

        # Short K-step open-loop training windows (K=4) from current epoch's train envs.
        k_unroll = min(4, t_len)
        if t_len >= k_unroll:
            done_tr = win["next_done"][:, tr]  # (T, N_tr)
            # Window [t0 .. t0+K-1] is continuous if done[t0 .. t0+K-2] are all False.
            starts = t_len - k_unroll + 1
            cont = torch.ones((starts, n_tr), dtype=torch.bool, device=self.device)
            for off in range(k_unroll - 1):
                cont = cont & (~done_tr[off : off + starts])
            valid_pairs = cont.nonzero(as_tuple=False)
            if valid_pairs.shape[0] > 0:
                num_kstep = 2 if max_epochs <= 10 else 4
                k_bsz = min(self.batch_size_kstep, valid_pairs.shape[0])
                for _ in range(num_kstep):
                    pick = torch.randint(0, valid_pairs.shape[0], (k_bsz,), device=self.device, generator=self._rng)
                    t0 = valid_pairs[pick, 0]
                    e0 = valid_pairs[pick, 1]
                    env_g = tr[e0]
                    r0 = quat_xyzw_to_rotmat(win["q_obj"][t0, env_g])
                    state = dict(
                        q=win["q"][t0, env_g],
                        q_dot=win["q_dot"][t0, env_g],
                        p_obj=win["p_obj"][t0, env_g],
                        r_obj=r0,
                        v_obj=win["v_obj"][t0, env_g],
                        w_obj=win["w_obj"][t0, env_g],
                    )
                    scales = win["obj_scales"][t0, env_g]
                    tz = win["table_z"][t0, env_g]
                    k_loss = 0.0
                    for k in range(k_unroll):
                        tk = t0 + k
                        state, _, d_log = self.model.step_state(
                            state, win["cur_targets"][tk, env_g], scales, tz, self.q_min, self.q_max, update_norm=False
                        )
                        r_tgt = quat_xyzw_to_rotmat(win["next_q_obj"][tk, env_g])
                        k_loss = k_loss + self._compute_step_loss(
                            state,
                            d_log,
                            win["next_q"][tk, env_g],
                            win["next_q_dot"][tk, env_g],
                            win["next_p_obj"][tk, env_g],
                            r_tgt,
                            win["next_v_obj"][tk, env_g],
                            win["next_w_obj"][tk, env_g],
                            win["next_done"][tk, env_g],
                        )
                    k_loss = k_loss / float(k_unroll)
                    self.optimizer.zero_grad(set_to_none=True)
                    k_loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    losses.append(float(k_loss.detach().item()))

        self.last_train_loss = float(sum(losses) / max(1, len(losses)))

    @torch.no_grad()
    def _evaluate(self, win: Dict[str, torch.Tensor], frame: int, writer) -> None:
        self.model.eval()
        val = self.env._wm_val_local
        t_len = self.horizon_length
        n_val = val.numel()
        vn = t_len * n_val

        q0 = win["q"][:, val].reshape(vn, 29)
        qd0 = win["q_dot"][:, val].reshape(vn, 29)
        p0 = win["p_obj"][:, val].reshape(vn, 3)
        r0 = quat_xyzw_to_rotmat(win["q_obj"][:, val].reshape(vn, 4))
        v0 = win["v_obj"][:, val].reshape(vn, 3)
        w0 = win["w_obj"][:, val].reshape(vn, 3)
        u0 = win["cur_targets"][:, val].reshape(vn, 29)
        sc0 = win["obj_scales"][:, val].reshape(vn, 3)
        tz0 = win["table_z"][:, val].reshape(vn)

        tq1 = win["next_q"][:, val].reshape(vn, 29)
        tqd1 = win["next_q_dot"][:, val].reshape(vn, 29)
        tp1 = win["next_p_obj"][:, val].reshape(vn, 3)
        tr1 = quat_xyzw_to_rotmat(win["next_q_obj"][:, val].reshape(vn, 4))
        tv1 = win["next_v_obj"][:, val].reshape(vn, 3)
        tw1 = win["next_w_obj"][:, val].reshape(vn, 3)
        tft1 = win["next_ft_gt"][:, val].reshape(vn, 5, 3)
        trew1 = win["next_rew"][:, val].reshape(vn)
        tdone1 = win["next_done"][:, val].reshape(vn)

        # Verify exact URDF FK against Isaac Gym ground-truth fingertip_pos_offset.
        fk_gt_err_mm = float((self.model.fk(tq1) - tft1).norm(dim=-1).max().item() * 1000.0)
        writer.add_scalar("wm/fk_gt_max_err_mm", fk_gt_err_mm, frame)

        # Verify palm FK and clean obs/state reconstruction against ground-truth Isaac Gym buffers.
        last = getattr(self.env, "_wm_last", None)
        if last is not None:
            obs_gt_recon, states_gt_recon, _, palm_pos_fk, _ = build_obs_and_state(
                fk=self.model.fk,
                q=last["q"][val],
                q_dot=last["q_dot"][val],
                prev_targets=last["prev_targets"][val],
                p_obj=last["p_obj"][val],
                r_obj=quat_xyzw_to_rotmat(last["q_obj"][val]),
                v_obj=last["v_obj"][val],
                w_obj=last["w_obj"][val],
                palm_vel=last["palm_vel"][val],
                goal_pos=last["goal_pose"][val, 0:3],
                goal_rot_mat=quat_xyzw_to_rotmat(last["goal_pose"][val, 3:7]),
                kpt_offsets_obs=last["kpt_offsets_obs"][val],
                obj_scales_obs=last["obj_scales_obs"][val],
                q_min=self.q_min,
                q_max=self.q_max,
                closest_kpt_max_dist=last["closest_kpt"][val],
                closest_ft_dist=last["closest_ft"][val],
                lifted_object=last["lifted"][val],
                progress_buf=last["progress"][val],
                successes=last["successes"][val],
                rew_buf=last["rew"][val],
                obs_list=self.obs_list,
                state_list=self.state_list,
                clamp_abs=self.clamp_abs_observations,
                ref_palm_quat=last["palm_rot"][val],
                ref_obj_quat=last["q_obj"][val],
            )
            writer.add_scalar("wm/palm_gt_max_err_mm", float((palm_pos_fk - last["palm_pos"][val]).norm(dim=-1).max().item() * 1000.0), frame)
            writer.add_scalar("wm/obs_recon_gt_mae", float((obs_gt_recon - last["obs_gt"][val]).abs().mean().item()), frame)
            writer.add_scalar("wm/states_recon_gt_mae", float((states_gt_recon - last["states_gt"][val]).abs().mean().item()), frame)

        # Verify deterministic reward reconstructor using ground-truth next physical state.
        goal_pos = win["goal_pose"][:, val, 0:3].reshape(vn, 3)
        goal_rot = quat_xyzw_to_rotmat(win["goal_pose"][:, val, 3:7].reshape(vn, 4))
        kpt_sub = self.kpt_offsets_sub[val].unsqueeze(0).expand(t_len, n_val, -1, 3).reshape(vn, -1, 3)
        scales_1 = dict(
            self.cfg_scales,
            finger_rew_coeffs=self.finger_rew_coeffs_sub[val].unsqueeze(0).expand(t_len, n_val, -1).reshape(vn, -1),
        )
        hist0 = dict(
            lifted_object=win["pre_lifted"][:, val].reshape(vn),
            closest_ft=win["pre_closest_ft"][:, val].reshape(vn, 5),
            closest_kpt=win["pre_closest_kpt"][:, val].reshape(vn),
            near_goal_steps=win["pre_near_steps"][:, val].reshape(vn),
            success_tolerance=win["tol"].unsqueeze(1).expand(t_len, n_val).reshape(vn),
        )
        gt_rew_recon, _ = reconstruct_step_reward(
            q_dot_next=tqd1,
            p_obj_next=tp1,
            r_obj_next=tr1,
            v_obj_next=tv1,
            w_obj_next=tw1,
            ft_pos_next=tft1,
            history=hist0,
            goal_pos=goal_pos,
            goal_rot_mat=goal_rot,
            obj_init_z=win["obj_init_z"][:, val].reshape(vn),
            kpt_offsets_fixed=kpt_sub,
            cfg_scales=scales_1,
        )
        writer.add_scalar("wm/rew_recon_gt_mae", float((gt_rew_recon - trew1).abs().mean().item()), frame)

        # 1-step validation error.
        st0 = dict(q=q0, q_dot=qd0, p_obj=p0, r_obj=r0, v_obj=v0, w_obj=w0)
        pred1, _, dlog1 = self.model.step_state(st0, u0, sc0, tz0, self.q_min, self.q_max, update_norm=False)
        val_loss = float(self._compute_step_loss(pred1, dlog1, tq1, tqd1, tp1, tr1, tv1, tw1, tdone1).item())
        pred_rew1, _ = reconstruct_step_reward(
            q_dot_next=pred1["q_dot"],
            p_obj_next=pred1["p_obj"],
            r_obj_next=pred1["r_obj"],
            v_obj_next=pred1["v_obj"],
            w_obj_next=pred1["w_obj"],
            ft_pos_next=pred1["ft_pos"],
            history=hist0,
            goal_pos=goal_pos,
            goal_rot_mat=goal_rot,
            obj_init_z=win["obj_init_z"][:, val].reshape(vn),
            kpt_offsets_fixed=kpt_sub,
            cfg_scales=scales_1,
        )

        # Correlation of 1-step predicted reward vs true reward.
        rx = pred_rew1 - pred_rew1.mean()
        ry = trew1 - trew1.mean()
        rew_corr = float(((rx * ry).sum() / (rx.norm() * ry.norm() + 1e-8)).clamp(-1.0, 1.0).item())
        done_bce = float(F.binary_cross_entropy_with_logits(dlog1, tdone1.float()).item())
        done_acc = float(((dlog1 > 0.0) == tdone1).float().mean().item())

        writer.add_scalar("wm/train_loss", self.last_train_loss, frame)
        self.last_val_loss = val_loss
        writer.add_scalar("wm/val_1step_loss", val_loss, frame)
        writer.add_scalar("wm/err1_q_rad", float((pred1["q"] - tq1).abs().mean().item()), frame)
        writer.add_scalar("wm/err1_qdot_rads", float((pred1["q_dot"] - tqd1).abs().mean().item()), frame)
        writer.add_scalar("wm/err1_p_obj_mm", float((pred1["p_obj"] - tp1).norm(dim=-1).mean().item() * 1000.0), frame)
        writer.add_scalar("wm/err1_r_obj_deg", float(rotmat_geodesic_deg(pred1["r_obj"], tr1).mean().item()), frame)
        writer.add_scalar("wm/err1_v_obj_ms", float((pred1["v_obj"] - tv1).norm(dim=-1).mean().item()), frame)
        writer.add_scalar("wm/err1_w_obj_rads", float((pred1["w_obj"] - tw1).norm(dim=-1).mean().item()), frame)
        writer.add_scalar("wm/err1_ft_mm", float((pred1["ft_pos"] - tft1).norm(dim=-1).mean().item() * 1000.0), frame)
        writer.add_scalar("wm/err1_rew_mae", float((pred_rew1 - trew1).abs().mean().item()), frame)
        writer.add_scalar("wm/err1_rew_corr", rew_corr, frame)
        writer.add_scalar("wm/done_bce", done_bce, frame)
        writer.add_scalar("wm/done_acc", done_acc, frame)

        # Open-loop multi-step rollout evaluation on held-out validation trajectories.
        done_val = win["next_done"][:, val]
        goal_reset_val = win["next_goal_reset"][:, val]
        # Start from t0=0 across val envs that stay continuous (no reset / goal switch during rollout).
        for H in self.rollout_horizons:
            if H > t_len:
                continue
            bad = done_val[: H - 1].any(dim=0) | goal_reset_val[: H - 1].any(dim=0)
            keep = (~bad).nonzero(as_tuple=False).squeeze(-1)
            if keep.numel() == 0:
                continue
            env_g = val[keep]
            st = dict(
                q=win["q"][0, env_g],
                q_dot=win["q_dot"][0, env_g],
                p_obj=win["p_obj"][0, env_g],
                r_obj=quat_xyzw_to_rotmat(win["q_obj"][0, env_g]),
                v_obj=win["v_obj"][0, env_g],
                w_obj=win["w_obj"][0, env_g],
            )
            hist = dict(
                lifted_object=win["pre_lifted"][0, env_g].clone(),
                closest_ft=win["pre_closest_ft"][0, env_g].clone(),
                closest_kpt=win["pre_closest_kpt"][0, env_g].clone(),
                near_goal_steps=win["pre_near_steps"][0, env_g].clone(),
                success_tolerance=win["tol"][0].expand(env_g.numel()),
            )
            scales = win["obj_scales"][0, env_g]
            tz = win["table_z"][0, env_g]
            obj_init_z = win["obj_init_z"][0, env_g]
            g_pos = win["goal_pose"][0, env_g, 0:3]
            g_rot = quat_xyzw_to_rotmat(win["goal_pose"][0, env_g, 3:7])
            kpt_e = self.kpt_offsets_sub[env_g].float()
            scales_h = dict(self.cfg_scales, finger_rew_coeffs=self.finger_rew_coeffs_sub[env_g])

            pred_cum_rew = torch.zeros((env_g.numel(),), dtype=torch.float32, device=self.device)
            gt_cum_rew = torch.zeros((env_g.numel(),), dtype=torch.float32, device=self.device)
            for t in range(H):
                st, _, _ = self.model.step_state(st, win["cur_targets"][t, env_g], scales, tz, self.q_min, self.q_max, update_norm=False)
                hist["success_tolerance"] = win["tol"][t].expand(env_g.numel())
                r_hat, hist = reconstruct_step_reward(
                    q_dot_next=st["q_dot"],
                    p_obj_next=st["p_obj"],
                    r_obj_next=st["r_obj"],
                    v_obj_next=st["v_obj"],
                    w_obj_next=st["w_obj"],
                    ft_pos_next=st["ft_pos"],
                    history=hist,
                    goal_pos=g_pos,
                    goal_rot_mat=g_rot,
                    obj_init_z=obj_init_z,
                    kpt_offsets_fixed=kpt_e,
                    cfg_scales=scales_h,
                )
                pred_cum_rew += r_hat
                gt_cum_rew += win["next_rew"][t, env_g]

            end_t = H - 1
            p_err_mm = float((st["p_obj"] - win["next_p_obj"][end_t, env_g]).norm(dim=-1).mean().item() * 1000.0)
            r_tgt_end = quat_xyzw_to_rotmat(win["next_q_obj"][end_t, env_g])
            r_err_deg = float(rotmat_geodesic_deg(st["r_obj"], r_tgt_end).mean().item())
            q_err_rad = float((st["q"] - win["next_q"][end_t, env_g]).abs().mean().item())
            ft_err_mm = float((st["ft_pos"] - win["next_ft_gt"][end_t, env_g]).norm(dim=-1).mean().item() * 1000.0)
            cum_rew_mae = float((pred_cum_rew - gt_cum_rew).abs().mean().item())
            cum_rew_rel = float((pred_cum_rew - gt_cum_rew).abs().mean().item() / (gt_cum_rew.abs().mean().item() + 1e-3))

            writer.add_scalar(f"wm/rollout_h{H}_p_obj_mm", p_err_mm, frame)
            writer.add_scalar(f"wm/rollout_h{H}_r_obj_deg", r_err_deg, frame)
            writer.add_scalar(f"wm/rollout_h{H}_q_rad", q_err_rad, frame)
            writer.add_scalar(f"wm/rollout_h{H}_ft_mm", ft_err_mm, frame)
            writer.add_scalar(f"wm/rollout_h{H}_cum_rew_mae", cum_rew_mae, frame)
            writer.add_scalar(f"wm/rollout_h{H}_cum_rew_rel_err", cum_rew_rel, frame)

    def update_and_eval(self, epoch: int, max_epochs: int, frame: int, writer) -> Dict[str, torch.Tensor]:
        t_start = time.time()
        win = self._get_epoch_window()
        self._train_step(win, max_epochs=max_epochs)
        if epoch <= 2 or epoch % 10 == 0 or epoch == max_epochs or (self.bptt_enabled and epoch >= self.bptt_warmup_epochs):
            self._evaluate(win, frame=frame, writer=writer)
        elapsed_ms = (time.time() - t_start) * 1000.0
        writer.add_scalar("wm/epoch_time_ms", elapsed_ms, frame)
        if epoch % self.save_frequency == 0 or epoch == max_epochs:
            torch.save(
                {
                    "epoch": int(epoch),
                    "frame": int(frame),
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "delta_scale": self.delta_scale.detach().cpu(),
                },
                self.wm_dir / f"wm_epoch_{epoch:05d}.pt",
            )
        return win

    def bptt_actor_update(self, agent, win: Dict[str, torch.Tensor], epoch: int, frame: int, writer) -> None:
        if not self.bptt_enabled:
            return
        active = (epoch > self.bptt_warmup_epochs) and (self.last_val_loss < self.bptt_max_wm_val_loss)
        writer.add_scalar("bptt/active", 1.0 if active else 0.0, frame)
        if not active:
            return

        t_len = self.horizon_length
        if t_len < 2 or self.bptt_horizon < 1:
            return

        # Pick starting steps t0 >= 1 where neither t0-1 nor t0 experienced an env/goal reset.
        bad = (
            win["next_done"][:-1]
            | win["next_done"][1:]
            | win["next_goal_reset"][:-1]
            | win["next_goal_reset"][1:]
        )
        valid_pairs = (~bad).nonzero(as_tuple=False)
        if valid_pairs.shape[0] == 0:
            return
        bsz = min(self.bptt_batch_size, int(valid_pairs.shape[0]))
        pick = torch.randint(0, valid_pairs.shape[0], (bsz,), device=self.device, generator=self._rng)
        t0 = valid_pairs[pick, 0] + 1
        e0 = valid_pairs[pick, 1]
        global_ids = self.env._wm_env_ids[e0]

        coef_embd = getattr(agent, "intr_reward_coef_embd", None)
        coef_id = coef_embd[global_ids].detach() if coef_embd is not None else None
        cv_model = agent.central_value_net.model
        actor_params = [p for p in agent.model.a2c_network.parameters() if p.requires_grad]
        if self._bptt_opt is None:
            self._bptt_opt = torch.optim.Adam(actor_params, lr=self.bptt_lr)

        q0 = win["q"][t0, e0].detach()
        qd0 = win["q_dot"][t0, e0].detach()
        p0 = win["p_obj"][t0, e0].detach()
        qobj0 = win["q_obj"][t0, e0].detach()
        r0 = quat_xyzw_to_rotmat(qobj0)
        v0 = win["v_obj"][t0, e0].detach()
        w0 = win["w_obj"][t0, e0].detach()
        prev_tgt0 = win["prev_targets"][t0, e0].detach()
        palm_pos0 = win["palm_pos"][t0, e0].detach()
        palm_quat0 = win["palm_rot"][t0, e0].detach()
        palm_rot0 = quat_xyzw_to_rotmat(palm_quat0)
        palm_vel0 = win["palm_vel"][t0, e0].detach()
        obj_scales = win["obj_scales"][t0, e0].detach()
        obj_scales_obs = win["obj_scales_obs"][t0, e0].detach()
        kpt_obs = win["kpt_offsets_obs"][t0, e0].detach()
        kpt_fixed = self.kpt_offsets_sub[e0].detach()
        tz = win["table_z"][t0, e0].detach()
        obj_init_z = win["obj_init_z"][t0, e0].detach()
        goal_pos = win["goal_pose"][t0, e0, 0:3].detach()
        goal_rot = quat_xyzw_to_rotmat(win["goal_pose"][t0, e0, 3:7].detach())
        tol0 = win["tol"][t0].detach()
        scales_b = dict(self.cfg_scales, finger_rew_coeffs=self.finger_rew_coeffs_sub[e0].detach())
        hist0 = dict(
            lifted_soft=win["pre_lifted"][t0, e0].float().detach(),
            closest_ft=win["pre_closest_ft"][t0, e0].detach(),
            closest_kpt=win["pre_closest_kpt"][t0, e0].detach(),
            near_goal_steps=win["pre_near_steps"][t0, e0].detach(),
            success_tolerance=tol0,
        )
        prog0 = win["pre_progress"][t0, e0].detach()
        succ0 = win["pre_successes"][t0, e0].detach()
        rew0 = win["pre_rew"][t0, e0].detach()

        wm_was_training = self.model.training
        actor_was_training = agent.model.training
        cv_was_training = cv_model.training
        wm_req = [p.requires_grad for p in self.model.parameters()]
        cv_req = [p.requires_grad for p in cv_model.parameters()]

        try:
            self.model.eval()
            agent.model.eval()
            cv_model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            for p in cv_model.parameters():
                p.requires_grad_(False)

            with torch.no_grad():
                obs0_anchor, _, ft0_cached, ppos0_cached, prot0_cached = build_obs_and_state(
                    fk=self.model.fk,
                    q=q0,
                    q_dot=qd0,
                    prev_targets=prev_tgt0,
                    p_obj=p0,
                    r_obj=r0,
                    v_obj=v0,
                    w_obj=w0,
                    palm_vel=palm_vel0,
                    goal_pos=goal_pos,
                    goal_rot_mat=goal_rot,
                    kpt_offsets_obs=kpt_obs,
                    obj_scales_obs=obj_scales_obs,
                    q_min=self.q_min,
                    q_max=self.q_max,
                    closest_kpt_max_dist=hist0["closest_kpt"],
                    closest_ft_dist=hist0["closest_ft"],
                    lifted_object=hist0["lifted_soft"],
                    progress_buf=prog0,
                    successes=succ0,
                    rew_buf=rew0,
                    obs_list=self.obs_list,
                    state_list=self.state_list,
                    clamp_abs=self.clamp_abs_observations,
                    ref_palm_quat=palm_quat0,
                    ref_obj_quat=qobj0,
                    coef_id=coef_id,
                )
                mu_old0, sigma_old0 = _diff_actor_dist(agent.model, obs0_anchor)
                mu_old0 = mu_old0.detach()
                sigma_old0 = sigma_old0.detach()

            logs: Dict[str, List[float]] = {k: [] for k in ("loss", "imag_return", "terminal_val", "kl", "grad_norm")}
            for _ in range(self.bptt_steps_per_epoch):
                st = dict(q=q0, q_dot=qd0, p_obj=p0, r_obj=r0, v_obj=v0, w_obj=w0, ft_pos=ft0_cached)
                prev_tgt = prev_tgt0
                palm_pos_prev = ppos0_cached
                palm_rot_prev = prot0_cached
                palm_quat_cur = palm_quat0
                palm_vel = palm_vel0
                ref_palm_quat = palm_quat0
                ref_obj_quat = qobj0
                hist = dict(hist0)
                prog = prog0
                rew_prev = rew0

                imag_return = torch.zeros((bsz,), dtype=torch.float32, device=self.device)
                alive_prob = torch.ones((bsz,), dtype=torch.float32, device=self.device)
                discount = 1.0
                kl_0 = torch.tensor(0.0, device=self.device)

                for k in range(self.bptt_horizon):
                    obs_k, _, _, _, _ = build_obs_and_state(
                        fk=self.model.fk,
                        q=st["q"],
                        q_dot=st["q_dot"],
                        prev_targets=prev_tgt,
                        p_obj=st["p_obj"],
                        r_obj=st["r_obj"],
                        v_obj=st["v_obj"],
                        w_obj=st["w_obj"],
                        palm_vel=palm_vel,
                        goal_pos=goal_pos,
                        goal_rot_mat=goal_rot,
                        kpt_offsets_obs=kpt_obs,
                        obj_scales_obs=obj_scales_obs,
                        q_min=self.q_min,
                        q_max=self.q_max,
                        closest_kpt_max_dist=hist["closest_kpt"],
                        closest_ft_dist=hist["closest_ft"],
                        lifted_object=hist["lifted_soft"],
                        progress_buf=prog,
                        successes=succ0,
                        rew_buf=rew_prev,
                        obs_list=self.obs_list,
                        state_list=self.state_list,
                        clamp_abs=self.clamp_abs_observations,
                        ref_palm_quat=ref_palm_quat,
                        ref_obj_quat=ref_obj_quat,
                        coef_id=coef_id,
                        ft_pos=st["ft_pos"],
                        palm_center_pos=palm_pos_prev,
                        palm_rot=palm_rot_prev,
                        palm_quat=palm_quat_cur,
                    )
                    mu_k, sigma_k = _diff_actor_dist(agent.model, obs_k)
                    if k == 0:
                        kl_0 = _gaussian_kl(mu_k, sigma_k, mu_old0, sigma_old0)
                    eps = torch.randn(mu_k.shape, dtype=mu_k.dtype, device=self.device, generator=self._rng)
                    a_k = torch.clamp(mu_k + sigma_k * eps, -1.0, 1.0)
                    cur_tgt_k = compute_cur_targets(
                        actions=a_k,
                        q=st["q"],
                        prev_targets=prev_tgt,
                        q_min=self.q_min,
                        q_max=self.q_max,
                        use_relative_control=self.use_relative_control,
                        hand_dof_speed_scale=self.hand_dof_speed_scale,
                        dt=self.sim_dt,
                        arm_moving_average=self.arm_moving_average,
                        hand_moving_average=self.hand_moving_average,
                    )
                    st_next, _, dlog_k = self.model.step_state(
                        st, cur_tgt_k, obj_scales, tz, self.q_min, self.q_max, update_norm=False
                    )
                    ft_next, palm_pos_next, palm_rot_next, palm_quat_next = self.model.fk.forward_with_palm(
                        st_next["q"], ref_palm_quat=ref_palm_quat
                    )
                    st_next["ft_pos"] = ft_next
                    palm_vel_next = torch.cat(
                        [
                            (palm_pos_next - palm_pos_prev) / self.control_dt,
                            rotmat_delta_to_angvel(palm_rot_prev, palm_rot_next, self.control_dt),
                        ],
                        dim=-1,
                    )
                    r_k, hist_next = reconstruct_surrogate_reward(
                        q_dot_next=st_next["q_dot"],
                        p_obj_next=st_next["p_obj"],
                        r_obj_next=st_next["r_obj"],
                        v_obj_next=st_next["v_obj"],
                        w_obj_next=st_next["w_obj"],
                        ft_pos_next=ft_next,
                        history=hist,
                        goal_pos=goal_pos,
                        goal_rot_mat=goal_rot,
                        obj_init_z=obj_init_z,
                        kpt_offsets_fixed=kpt_fixed,
                        cfg_scales=scales_b,
                    )
                    imag_return = imag_return + discount * alive_prob * (r_k * self.bptt_reward_scale)
                    alive_prob = alive_prob * (1.0 - torch.sigmoid(dlog_k))
                    discount *= self.bptt_gamma

                    st = st_next
                    prev_tgt = cur_tgt_k
                    palm_pos_prev = palm_pos_next
                    palm_rot_prev = palm_rot_next
                    palm_quat_cur = palm_quat_next
                    palm_vel = palm_vel_next
                    ref_palm_quat = palm_quat_next.detach()
                    ref_obj_quat = rotmat_to_quat_xyzw(st_next["r_obj"], ref_quat=ref_obj_quat).detach()
                    hist = hist_next
                    prog = prog + 1.0
                    rew_prev = r_k

                _, states_H, _, _, _ = build_obs_and_state(
                    fk=self.model.fk,
                    q=st["q"],
                    q_dot=st["q_dot"],
                    prev_targets=prev_tgt,
                    p_obj=st["p_obj"],
                    r_obj=st["r_obj"],
                    v_obj=st["v_obj"],
                    w_obj=st["w_obj"],
                    palm_vel=palm_vel,
                    goal_pos=goal_pos,
                    goal_rot_mat=goal_rot,
                    kpt_offsets_obs=kpt_obs,
                    obj_scales_obs=obj_scales_obs,
                    q_min=self.q_min,
                    q_max=self.q_max,
                    closest_kpt_max_dist=hist["closest_kpt"],
                    closest_ft_dist=hist["closest_ft"],
                    lifted_object=hist["lifted_soft"],
                    progress_buf=prog,
                    successes=succ0,
                    rew_buf=rew_prev,
                    obs_list=self.obs_list,
                    state_list=self.state_list,
                    clamp_abs=self.clamp_abs_observations,
                    ref_palm_quat=ref_palm_quat,
                    ref_obj_quat=ref_obj_quat,
                    coef_id=coef_id,
                    ft_pos=st["ft_pos"],
                    palm_center_pos=palm_pos_prev,
                    palm_rot=palm_rot_prev,
                    palm_quat=palm_quat_cur,
                )
                v_H = _diff_critic_value(cv_model, states_H).squeeze(-1)
                total_return = imag_return + discount * alive_prob * v_H
                ret_scale = max(float(total_return.detach().std().item()), 1e-2)
                loss = -total_return.mean() / ret_scale + self.bptt_kl_coef * kl_0

                self._bptt_opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(actor_params, self.bptt_grad_clip)
                if torch.isfinite(loss) and torch.isfinite(grad_norm):
                    self._bptt_opt.step()
                    logs["loss"].append(float(loss.detach().item()))
                    logs["imag_return"].append(float(imag_return.detach().mean().item()))
                    logs["terminal_val"].append(float(v_H.detach().mean().item()))
                    logs["kl"].append(float(kl_0.detach().item()))
                    logs["grad_norm"].append(float(grad_norm.detach().item()))

            if logs["loss"]:
                for k, vals in logs.items():
                    writer.add_scalar(f"bptt/{k}", float(sum(vals) / len(vals)), frame)
        finally:
            for p, rg in zip(self.model.parameters(), wm_req):
                p.requires_grad_(rg)
            for p, rg in zip(cv_model.parameters(), cv_req):
                p.requires_grad_(rg)
            self.model.train(wm_was_training)
            agent.model.train(actor_was_training)
            cv_model.train(cv_was_training)


def get_world_model_agent_cls():
    """Return A2CAgent subclass that trains/evaluates the World Model and optionally runs H=4 BPTT."""
    from rl_games.algos_torch import a2c_continuous

    class WorldModelAgent(a2c_continuous.A2CAgent):
        def _snapshot_actor_params(self) -> torch.Tensor:
            net = getattr(self.model, "a2c_network", self.model)
            vecs = [p.detach().float().reshape(-1) for p in net.parameters() if p.requires_grad]
            if not vecs:
                return torch.zeros(1)
            return torch.cat(vecs)

        def trancate_gradients_and_step(self):
            scaler = getattr(self, "scaler", None)
            grad_scale = float(scaler.get_scale()) if (scaler is not None and scaler.is_enabled()) else 1.0
            all_grads = super().trancate_gradients_and_step()
            if all_grads is not None:
                gnorm = float(all_grads.detach().float().norm().item()) / max(grad_scale, 1e-12)
                if math.isfinite(gnorm):
                    if not hasattr(self, "_ppo_grad_norms") or self._ppo_grad_norms is None:
                        self._ppo_grad_norms = []
                    self._ppo_grad_norms.append(gnorm)
            return all_grads

        def train_epoch(self):
            self._ppo_grad_norms = []
            theta_before = self._snapshot_actor_params()
            res = super().train_epoch()
            theta_after_ppo = self._snapshot_actor_params()
            delta_ppo = theta_after_ppo - theta_before
            ppo_delta_norm = float(delta_ppo.norm().item())

            if not hasattr(self, "wm_trainer"):
                env = getattr(self.vec_env, "env", self.vec_env)
                rs = self.config.get("reward_shaper", None)
                if isinstance(rs, dict):
                    rew_scale = float(rs.get("scale_value", 0.01))
                else:
                    rew_scale = float(getattr(rs, "scale_value", 0.01) if rs is not None else 0.01)
                bptt_cfg = {
                    "enabled": bool(self.config.get("wm_bptt_enabled", False)),
                    "horizon": int(self.config.get("wm_bptt_horizon", 4)),
                    "batch_size": int(self.config.get("wm_bptt_batch_size", 64 if int(env.num_envs) <= 256 else 1024)),
                    "steps_per_epoch": int(self.config.get("wm_bptt_steps_per_epoch", 2)),
                    "lr": float(self.config.get("wm_bptt_lr", 1e-4)),
                    "kl_coef": float(self.config.get("wm_bptt_kl_coef", 0.5)),
                    "grad_clip": float(self.config.get("wm_bptt_grad_clip", 0.5)),
                    "warmup_epochs": int(self.config.get("wm_bptt_warmup_epochs", 100)),
                    "max_wm_val_loss": float(self.config.get("wm_bptt_max_wm_val_loss", 3.0)),
                    "gamma": float(self.config.get("gamma", 0.995)),
                    "reward_scale": rew_scale,
                    "seed": int(self.config.get("seed", env.cfg.get("seed", 42) if isinstance(getattr(env, "cfg", None), dict) else 42)),
                }
                self.wm_trainer = WorldModelTrainer(
                    env=env,
                    horizon_length=self.horizon_length,
                    experiment_dir=Path(self.experiment_dir),
                    save_frequency=self.save_freq,
                    bptt_cfg=bptt_cfg,
                )
            frame = int(self.frame + getattr(self, "curr_frames", 0))
            if self.writer is not None:
                if self._ppo_grad_norms:
                    self.writer.add_scalar(
                        "ppo/grad_norm",
                        float(sum(self._ppo_grad_norms) / len(self._ppo_grad_norms)),
                        frame,
                    )
                if math.isfinite(ppo_delta_norm):
                    self.writer.add_scalar("ppo/param_delta_norm", ppo_delta_norm, frame)
            win = self.wm_trainer.update_and_eval(
                epoch=int(self.epoch_num),
                max_epochs=int(self.max_epochs),
                frame=frame,
                writer=self.writer,
            )
            self.wm_trainer.bptt_actor_update(
                agent=self,
                win=win,
                epoch=int(self.epoch_num),
                frame=frame,
                writer=self.writer,
            )
            if self.wm_trainer.bptt_enabled and self.writer is not None:
                theta_after_bptt = self._snapshot_actor_params()
                delta_bptt = theta_after_bptt - theta_after_ppo
                bptt_delta_norm = float(delta_bptt.norm().item())
                if math.isfinite(bptt_delta_norm) and bptt_delta_norm > 0.0:
                    self.writer.add_scalar("bptt/param_delta_norm", bptt_delta_norm, frame)
                    if math.isfinite(ppo_delta_norm) and ppo_delta_norm > 0.0:
                        cosine = float(torch.dot(delta_ppo, delta_bptt).item() / (ppo_delta_norm * bptt_delta_norm + 1e-12))
                        ratio = float(bptt_delta_norm / (ppo_delta_norm + 1e-12))
                        if math.isfinite(cosine):
                            self.writer.add_scalar("bptt/ppo_update_cosine", cosine, frame)
                        if math.isfinite(ratio):
                            self.writer.add_scalar("bptt/delta_ratio_vs_ppo", ratio, frame)
            return res

    return WorldModelAgent
