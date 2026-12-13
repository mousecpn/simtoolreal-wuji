"""Passive explicit physics World Model, deterministic reward reconstructor, and online evaluator.

Trains alongside an unmodified on-policy RL run (no BPTT, zero interference with
rewards/observations/gradients) and logs 1-step & open-loop multi-step rollout
prediction accuracy (physical states + reconstructed rewards + done) to TensorBoard.
"""
from pathlib import Path
import time
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .fasttd3 import EmpiricalNormalizer
from .kinematics import (
    LeftSharpaKukaFK,
    quat_xyzw_to_rotmat,
    rotmat_geodesic_deg,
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
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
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
            "pre_closest_ft": torch.zeros((t_len, n_wm, 5), dtype=torch.float32, device=d),
            "pre_lifted": torch.zeros((t_len, n_wm), dtype=torch.bool, device=d),
            "pre_closest_kpt": torch.zeros((t_len, n_wm), dtype=torch.float32, device=d),
            "pre_near_steps": torch.zeros((t_len, n_wm), dtype=torch.long, device=d),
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
        self._wm_pending_slot = None
        self._wm_ready = True

    def pre_physics_step(self, actions, joint_pos_targets=None):
        if not getattr(self, "_wm_ready", False):
            self._init_wm_capture()
        super().pre_physics_step(actions, joint_pos_targets=joint_pos_targets)

        slot = self._wm_total_steps % self._wm_buf_len
        ids = self._wm_env_ids
        obj_idx = self._wm_obj_indices
        buf = self._wm_buf
        buf["q"][slot].copy_(self.arm_hand_dof_pos[ids, :29])
        buf["q_dot"][slot].copy_(self.arm_hand_dof_vel[ids, :29])
        obj_st = self.root_state_tensor[obj_idx, 0:13]
        buf["p_obj"][slot].copy_(obj_st[:, 0:3])
        buf["q_obj"][slot].copy_(obj_st[:, 3:7])
        buf["v_obj"][slot].copy_(obj_st[:, 7:10])
        buf["w_obj"][slot].copy_(obj_st[:, 10:13])
        buf["cur_targets"][slot].copy_(self.cur_targets[ids, :29])
        buf["obj_scales"][slot].copy_(self.object_scales[ids])
        buf["table_z"][slot].copy_(self.table_init_state[ids, 2])
        buf["obj_init_z"][slot].copy_(self.object_init_state[ids, 2])
        buf["goal_pose"][slot].copy_(self.goal_states[ids, 0:7])
        buf["pre_closest_ft"][slot].copy_(self.closest_fingertip_dist[ids])
        buf["pre_lifted"][slot].copy_(self.lifted_object[ids].bool())
        buf["pre_closest_kpt"][slot].copy_(self.closest_keypoint_max_dist_fixed_size[ids])
        buf["pre_near_steps"][slot].copy_(self.near_goal_steps[ids].long())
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
        self._wm_total_steps += 1
        self._wm_pending_slot = None


class WorldModelTrainer:
    """Online trainer & open-loop multi-step evaluator for PhysicsWorldModel."""

    DELTA_MINS = (1e-3, 1e-2, 1e-4, 1e-3, 1e-3, 1e-2)  # q, qdot, p, rot, v, w

    def __init__(self, env: SimToolRealWorldModelEnv, horizon_length: int, experiment_dir: Path, save_frequency: int):
        self.env = env
        self.device = env.device
        self.horizon_length = int(horizon_length)
        self.wm_dir = Path(experiment_dir) / "world_model"
        self.wm_dir.mkdir(parents=True, exist_ok=True)
        self.save_frequency = int(save_frequency)

        root = Path(__file__).resolve().parents[1]
        urdf_path = root / "assets" / env.cfg["env"]["asset"]["robot"]
        fk = LeftSharpaKukaFK(
            urdf_path=urdf_path,
            dof_names=list(env.joint_names),
            fingertip_links=list(env.fingertips),
            fingertip_offsets=env.fingertip_offsets[0].detach().cpu().tolist(),
            base_pos=(0.0, 0.8, 0.0),
            base_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        ).to(self.device)
        self.model = PhysicsWorldModel(fk=fk, hidden_dim=512, num_blocks=3).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4, weight_decay=1e-4)

        self.q_min = env.arm_hand_dof_lower_limits[:29].to(self.device).float()
        self.q_max = env.arm_hand_dof_upper_limits[:29].to(self.device).float()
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
            "finger_rew_coeffs": self.finger_rew_coeffs_sub,
        }

        buf_cap = 8192 if int(env.num_envs) <= 256 else 524288
        self.replay = WorldModelTransitionBuffer(capacity=buf_cap, device=self.device)
        self.batch_size_1step = 1024 if int(env.num_envs) <= 256 else 8192
        self.batch_size_kstep = 128 if int(env.num_envs) <= 256 else 2048
        self.delta_scale = torch.tensor([0.02, 0.25, 0.005, 0.05, 0.05, 0.3], dtype=torch.float32, device=self.device)
        self.rollout_horizons = (4, 8, 16) if self.horizon_length < 32 else (4, 8, 16, 32)
        self.last_train_loss = 0.0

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
            b = self.replay.sample(bsz)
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
                    pick = torch.randint(0, valid_pairs.shape[0], (k_bsz,), device=self.device)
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

    def update_and_eval(self, epoch: int, max_epochs: int, frame: int, writer) -> None:
        t_start = time.time()
        win = self._get_epoch_window()
        self._train_step(win, max_epochs=max_epochs)
        if epoch <= 2 or epoch % 10 == 0 or epoch == max_epochs:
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


def get_world_model_agent_cls():
    """Return A2CAgent subclass that passively trains & evaluates the World Model after each epoch."""
    from rl_games.algos_torch import a2c_continuous

    class WorldModelAgent(a2c_continuous.A2CAgent):
        def train_epoch(self):
            res = super().train_epoch()
            if not hasattr(self, "wm_trainer"):
                env = getattr(self.vec_env, "env", self.vec_env)
                self.wm_trainer = WorldModelTrainer(
                    env=env,
                    horizon_length=self.horizon_length,
                    experiment_dir=Path(self.experiment_dir),
                    save_frequency=self.save_freq,
                )
            self.wm_trainer.update_and_eval(
                epoch=int(self.epoch_num),
                max_epochs=int(self.max_epochs),
                frame=int(self.frame + getattr(self, "curr_frames", 0)),
                writer=self.writer,
            )
            return res

    return WorldModelAgent
