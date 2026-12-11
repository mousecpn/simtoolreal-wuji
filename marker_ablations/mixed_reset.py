"""Online self-bootstrapped GPU ring buffer mixed reset for SimToolReal."""
import torch
from isaacgym import gymtorch
from isaacgymenvs.tasks.simtoolreal.env import SimToolReal


class LiftedStateRingBuffer:
    """Pure-GPU circular buffer holding stable lifted grasp snapshots."""

    def __init__(self, capacity: int, num_dofs: int, device, min_size_to_sample: int = 256):
        self.capacity = int(capacity)
        self.num_dofs = int(num_dofs)
        self.device = device
        self.min_size_to_sample = int(min_size_to_sample)

        self.dof_pos = torch.zeros((self.capacity, self.num_dofs), dtype=torch.float32, device=device)
        self.prev_targets = torch.zeros((self.capacity, self.num_dofs), dtype=torch.float32, device=device)
        self.object_pose = torch.zeros((self.capacity, 7), dtype=torch.float32, device=device)
        self.table_z = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)

        self.size = 0
        self.write_idx = 0
        self.total_added = 0

    def add(self, dof_pos: torch.Tensor, prev_targets: torch.Tensor, object_pose: torch.Tensor, table_z: torch.Tensor) -> None:
        n = int(dof_pos.shape[0])
        if n == 0:
            return
        dof_pos = dof_pos.detach().to(device=self.device, dtype=torch.float32).clone()
        prev_targets = prev_targets.detach().to(device=self.device, dtype=torch.float32).clone()
        object_pose = object_pose.detach().to(device=self.device, dtype=torch.float32).clone()
        table_z = table_z.detach().to(device=self.device, dtype=torch.float32).clone()

        if n >= self.capacity:
            self.dof_pos[:] = dof_pos[-self.capacity :]
            self.prev_targets[:] = prev_targets[-self.capacity :]
            self.object_pose[:] = object_pose[-self.capacity :]
            self.table_z[:] = table_z[-self.capacity :]
            self.size = self.capacity
            self.write_idx = 0
        else:
            first = min(n, self.capacity - self.write_idx)
            end = self.write_idx + first
            self.dof_pos[self.write_idx : end] = dof_pos[:first]
            self.prev_targets[self.write_idx : end] = prev_targets[:first]
            self.object_pose[self.write_idx : end] = object_pose[:first]
            self.table_z[self.write_idx : end] = table_z[:first]

            rem = n - first
            if rem > 0:
                self.dof_pos[:rem] = dof_pos[first:]
                self.prev_targets[:rem] = prev_targets[first:]
                self.object_pose[:rem] = object_pose[first:]
                self.table_z[:rem] = table_z[first:]

            self.size = min(self.size + n, self.capacity)
            self.write_idx = (self.write_idx + n) % self.capacity

        self.total_added += n

    def can_sample(self) -> bool:
        return self.size >= self.min_size_to_sample

    def sample(self, n: int):
        idx = torch.randint(0, self.size, (n,), device=self.device)
        return (
            self.dof_pos[idx],
            self.prev_targets[idx],
            self.object_pose[idx],
            self.table_z[idx],
        )


class SimToolRealMixedReset(SimToolReal):
    """SimToolReal env augmented with online lifted-state in-hand mixed reset."""

    def __init__(self, *args, **kwargs):
        self._mixed_reset_ready = False
        super().__init__(*args, **kwargs)

        env_cfg = self.cfg["env"]
        self.mixed_reset_prob = float(env_cfg.get("mixedResetProb", 0.4))
        self.mixed_reset_buffer_capacity = int(env_cfg.get("mixedResetBufferCapacity", 8192))
        self.mixed_reset_min_buffer_size = int(env_cfg.get("mixedResetMinBufferSize", 256))
        self.mixed_reset_min_stable_steps = int(env_cfg.get("mixedResetMinStableSteps", 15))
        self.mixed_reset_max_lin_vel = float(env_cfg.get("mixedResetMaxLinVel", 0.25))
        self.mixed_reset_max_ang_vel = float(env_cfg.get("mixedResetMaxAngVel", 2.0))
        self.mixed_reset_max_fingertip_dist = float(env_cfg.get("mixedResetMaxFingertipDist", 0.10))
        self.mixed_reset_min_close_fingertips = int(env_cfg.get("mixedResetMinCloseFingertips", 2))
        self.mixed_reset_max_add_per_step = int(env_cfg.get("mixedResetMaxAddPerStep", 128))

        self.mixed_reset_buffer = LiftedStateRingBuffer(
            capacity=self.mixed_reset_buffer_capacity,
            num_dofs=self.num_hand_arm_dofs,
            device=self.device,
            min_size_to_sample=self.mixed_reset_min_buffer_size,
        )

        self.stable_lift_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.episode_from_inhand = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_ep_from_inhand = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_ep_return = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.cur_ep_return = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.has_finished_ep = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._mixed_reset_ready = True

    def reset_idx(
        self,
        env_ids,
        reset_buf_idxs=None,
        episode_reset=True,
        tensor_reset=True,
    ) -> None:
        if self._mixed_reset_ready and episode_reset and tensor_reset and len(env_ids) > 0:
            self.prev_ep_from_inhand[env_ids] = self.episode_from_inhand[env_ids]
            self.prev_ep_return[env_ids] = self.cur_ep_return[env_ids]
            self.cur_ep_return[env_ids] = 0.0
            self.has_finished_ep[env_ids] = True
            self.stable_lift_steps[env_ids] = 0
            self.episode_from_inhand[env_ids] = False

        super().reset_idx(
            env_ids,
            reset_buf_idxs=reset_buf_idxs,
            episode_reset=episode_reset,
            tensor_reset=tensor_reset,
        )

        if (
            self._mixed_reset_ready
            and episode_reset
            and tensor_reset
            and reset_buf_idxs is None
            and len(env_ids) > 0
            and self.mixed_reset_prob > 0.0
            and self.mixed_reset_buffer.can_sample()
        ):
            inhand_mask = torch.rand(len(env_ids), device=self.device) < self.mixed_reset_prob
            inhand_ids = env_ids[inhand_mask]
            if len(inhand_ids) > 0:
                dof_pos, prev_targets, obj_pose, table_z = self.mixed_reset_buffer.sample(len(inhand_ids))
                dof_pos = torch.max(
                    torch.min(dof_pos, self.arm_hand_dof_upper_limits),
                    self.arm_hand_dof_lower_limits,
                )
                prev_targets = torch.max(
                    torch.min(prev_targets, self.arm_hand_dof_upper_limits),
                    self.arm_hand_dof_lower_limits,
                )

                self.table_init_state[inhand_ids, 2:3] = table_z
                self.object_init_state[inhand_ids, 2:3] = table_z + self.cfg["env"]["tableObjectZOffset"]
                table_indices = self.table_indices[inhand_ids]
                self.root_state_tensor[table_indices] = self.table_init_state[inhand_ids].clone()

                obj_indices = self.object_indices[inhand_ids]
                self.root_state_tensor[obj_indices, 0:7] = obj_pose
                self.root_state_tensor[obj_indices, 7:13] = 0.0

                self._clip_goal_z(inhand_ids)
                self.root_state_tensor[self.goal_object_indices[inhand_ids], 0:7] = (
                    self.goal_states[inhand_ids, 0:7]
                )

                self.arm_hand_dof_pos[inhand_ids, :] = dof_pos
                self.arm_hand_dof_vel[inhand_ids, :] = 0.0
                self.prev_targets[inhand_ids, : self.num_hand_arm_dofs] = prev_targets
                self.cur_targets[inhand_ids, : self.num_hand_arm_dofs] = prev_targets

                robot_indices = self.robot_indices[inhand_ids].to(torch.int32)
                self.gym.set_dof_position_target_tensor_indexed(
                    self.sim,
                    gymtorch.unwrap_tensor(self.prev_targets),
                    gymtorch.unwrap_tensor(robot_indices),
                    len(inhand_ids),
                )

                # Prevent spurious +300 lift bonus on step 1 and enable keypoint/goal rewards immediately.
                self.lifted_object[inhand_ids] = True
                self.episode_from_inhand[inhand_ids] = True

    def post_physics_step(self):
        super().post_physics_step()
        if not self._mixed_reset_ready:
            return

        self.cur_ep_return += self.rew_buf

        # Enroll only table-origin stable lifted states to avoid feedback-loop collapse.
        z_lift = 0.05 + self.object_pos[:, 2] - self.object_init_state[:, 2]
        currently_lifted = self.lifted_object & (z_lift > self.lifting_bonus_threshold)
        obj_lin_speed = torch.norm(self.object_linvel, dim=-1)
        obj_ang_speed = torch.norm(self.object_angvel, dim=-1)
        close_fingertips = (self.curr_fingertip_distances < self.mixed_reset_max_fingertip_dist).sum(dim=-1)

        is_stable_now = (
            (~self.episode_from_inhand)
            & (self.reset_buf == 0)
            & currently_lifted
            & (obj_lin_speed < self.mixed_reset_max_lin_vel)
            & (obj_ang_speed < self.mixed_reset_max_ang_vel)
            & (close_fingertips >= self.mixed_reset_min_close_fingertips)
        )
        self.stable_lift_steps = torch.where(
            is_stable_now,
            self.stable_lift_steps + 1,
            torch.zeros_like(self.stable_lift_steps),
        )

        enroll_ids = (self.stable_lift_steps == self.mixed_reset_min_stable_steps).nonzero(as_tuple=False).squeeze(-1)
        if enroll_ids.numel() > 0:
            if enroll_ids.numel() > self.mixed_reset_max_add_per_step:
                perm = torch.randperm(enroll_ids.numel(), device=self.device)[: self.mixed_reset_max_add_per_step]
                enroll_ids = enroll_ids[perm]
            self.mixed_reset_buffer.add(
                dof_pos=self.arm_hand_dof_pos[enroll_ids, : self.num_hand_arm_dofs],
                prev_targets=self.prev_targets[enroll_ids, : self.num_hand_arm_dofs],
                object_pose=self.root_state_tensor[self.object_indices[enroll_ids], 0:7],
                table_z=self.table_init_state[enroll_ids, 2:3],
            )

        table_mask = self.has_finished_ep & (~self.prev_ep_from_inhand)
        inhand_mask = self.has_finished_ep & self.prev_ep_from_inhand
        table_count = table_mask.float().sum()
        inhand_count = inhand_mask.float().sum()

        metrics = torch.stack([
            self.episode_from_inhand.float().mean(),
            (self.prev_episode_successes * table_mask).sum() / table_count.clamp(min=1.0),
            (self.prev_episode_successes * inhand_mask).sum() / inhand_count.clamp(min=1.0),
            (self.prev_ep_return * table_mask).sum() / table_count.clamp(min=1.0),
            (self.prev_ep_return * inhand_mask).sum() / inhand_count.clamp(min=1.0),
        ]).tolist()

        self.extras["mixed_reset"] = {
            "buffer_size": int(self.mixed_reset_buffer.size),
            "buffer_total_added": int(self.mixed_reset_buffer.total_added),
            "active_inhand_fraction": float(metrics[0]),
            "table_mean_successes": float(metrics[1]),
            "inhand_mean_successes": float(metrics[2]),
            "table_mean_return": float(metrics[3]),
            "inhand_mean_return": float(metrics[4]),
        }
