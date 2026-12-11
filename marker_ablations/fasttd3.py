"""Off-policy FastTD3 (Seo et al., 2025) for Isaac Gym SimToolRealMarker (PyTorch 1.12 compatible)."""
from collections import deque
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F


class EmpiricalNormalizer(nn.Module):
    """Running mean/variance normalizer updated directly from valid rollout transitions."""

    def __init__(self, shape, eps: float = 1e-5, clip: float = 10.0):
        super().__init__()
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x = x.detach().float()
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=self.eps))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor, update: bool = False) -> torch.Tensor:
        if update:
            self.update(x)
        normed = (x.float() - self.mean) / torch.sqrt(self.var + self.eps)
        return torch.clamp(normed, -self.clip, self.clip)


class FastTD3ReplayBuffer:
    """Pure-GPU circular replay buffer storing asymmetric actor/critic transitions."""

    def __init__(self, capacity: int, obs_dim: int, state_dim: int, act_dim: int, device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.zeros((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.next_states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((self.capacity, act_dim), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((self.capacity,), dtype=torch.float32, device=device)
        self.terminated = torch.zeros((self.capacity,), dtype=torch.float32, device=device)

        self.size = 0
        self.write_idx = 0
        self.total_added = 0

    def add(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        states: torch.Tensor,
        next_states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
    ) -> None:
        n = int(obs.shape[0])
        if n == 0:
            return
        obs = obs.detach().to(device=self.device, dtype=torch.float32)
        next_obs = next_obs.detach().to(device=self.device, dtype=torch.float32)
        states = states.detach().to(device=self.device, dtype=torch.float32)
        next_states = next_states.detach().to(device=self.device, dtype=torch.float32)
        actions = actions.detach().to(device=self.device, dtype=torch.float32)
        rewards = rewards.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        terminated = terminated.detach().to(device=self.device, dtype=torch.float32).reshape(-1)

        if n >= self.capacity:
            sl = slice(-self.capacity, None)
            self.obs[:] = obs[sl]
            self.next_obs[:] = next_obs[sl]
            self.states[:] = states[sl]
            self.next_states[:] = next_states[sl]
            self.actions[:] = actions[sl]
            self.rewards[:] = rewards[sl]
            self.terminated[:] = terminated[sl]
            self.size = self.capacity
            self.write_idx = 0
        else:
            first = min(n, self.capacity - self.write_idx)
            end = self.write_idx + first
            self.obs[self.write_idx : end] = obs[:first]
            self.next_obs[self.write_idx : end] = next_obs[:first]
            self.states[self.write_idx : end] = states[:first]
            self.next_states[self.write_idx : end] = next_states[:first]
            self.actions[self.write_idx : end] = actions[:first]
            self.rewards[self.write_idx : end] = rewards[:first]
            self.terminated[self.write_idx : end] = terminated[:first]

            rem = n - first
            if rem > 0:
                self.obs[:rem] = obs[first:]
                self.next_obs[:rem] = next_obs[first:]
                self.states[:rem] = states[first:]
                self.next_states[:rem] = next_states[first:]
                self.actions[:rem] = actions[first:]
                self.rewards[:rem] = rewards[first:]
                self.terminated[:rem] = terminated[first:]

            self.size = min(self.size + n, self.capacity)
            self.write_idx = (self.write_idx + n) % self.capacity

        self.total_added += n

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "obs": self.obs[idx],
            "next_obs": self.next_obs[idx],
            "states": self.states[idx],
            "next_states": self.next_states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "terminated": self.terminated[idx],
        }


class FastTD3Actor(nn.Module):
    """MLP deterministic policy with LayerNorm + SiLU and Tanh action head."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims=(512, 256, 128)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.LayerNorm(h), nn.SiLU()])
            in_dim = h
        layers.extend([nn.Linear(in_dim, act_dim), nn.Tanh()])
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DistributionalQNet(nn.Module):
    """Single C51 distributional Q-network over (privileged_state, action)."""

    def __init__(self, state_dim: int, act_dim: int, num_atoms: int = 101, hidden_dims=(1024, 512, 256)):
        super().__init__()
        layers = []
        in_dim = state_dim + act_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.LayerNorm(h), nn.SiLU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, num_atoms))
        self.net = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([states, actions], dim=-1))


class FastTD3Critic(nn.Module):
    """Twin C51 distributional Q-networks for asymmetric TD3."""

    def __init__(self, state_dim: int, act_dim: int, num_atoms: int = 101, v_min: float = -10.0, v_max: float = 150.0):
        super().__init__()
        self.num_atoms = int(num_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.q1 = DistributionalQNet(state_dim, act_dim, num_atoms=self.num_atoms)
        self.q2 = DistributionalQNet(state_dim, act_dim, num_atoms=self.num_atoms)
        self.register_buffer("support", torch.linspace(self.v_min, self.v_max, self.num_atoms))

    def forward(self, states: torch.Tensor, actions: torch.Tensor):
        return self.q1(states, actions), self.q2(states, actions)

    def q_values(self, states: torch.Tensor, actions: torch.Tensor):
        logits1, logits2 = self.forward(states, actions)
        q1 = (F.softmax(logits1.float(), dim=-1) * self.support).sum(dim=-1, keepdim=True)
        q2 = (F.softmax(logits2.float(), dim=-1) * self.support).sum(dim=-1, keepdim=True)
        return q1, q2


@torch.no_grad()
def project_c51_distribution(
    next_probs: torch.Tensor,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
    support: torch.Tensor,
    v_min: float,
    v_max: float,
):
    """Project Bellman-backed C51 target distribution onto fixed atom support."""
    num_atoms = support.numel()
    delta_z = (v_max - v_min) / (num_atoms - 1)
    raw_tz = rewards[:, None] + (1.0 - terminated[:, None]) * gamma * support[None, :]
    sat_fraction = ((raw_tz < v_min) | (raw_tz > v_max)).float().mean()
    tz = raw_tz.clamp(v_min, v_max)
    b = (tz - v_min) / delta_z
    l = b.floor().long().clamp(0, num_atoms - 1)
    u = b.ceil().long().clamp(0, num_atoms - 1)

    d_m_l = (u.float() + (l == u).float() - b) * next_probs
    d_m_u = (b - l.float()) * next_probs

    target_probs = torch.zeros_like(next_probs)
    target_probs.scatter_add_(1, l, d_m_l)
    target_probs.scatter_add_(1, u, d_m_u)
    return target_probs, sat_fraction


@torch.no_grad()
def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def run_fasttd3(cfg, out_dir: Path, train_dir: str) -> None:
    """Train FastTD3 on unmodified SimToolRealMarker with matching TensorBoard & checkpoint layout."""
    from omegaconf import OmegaConf
    from tensorboardX import SummaryWriter
    import isaacgymenvs
    from isaacgymenvs.utils.utils import set_seed

    ft_cfg = OmegaConf.to_container(cfg.get("fasttd3", {}), resolve=True) if cfg.get("fasttd3") is not None else {}
    horizon_length = int(ft_cfg.get("horizon_length", 16))
    num_updates = int(ft_cfg.get("num_updates", 16))
    policy_frequency = int(ft_cfg.get("policy_frequency", 2))
    batch_size = int(ft_cfg.get("batch_size", 32768))
    buffer_size = int(ft_cfg.get("buffer_size", 1048576))
    learning_starts = int(ft_cfg.get("learning_starts", 32768))
    gamma = float(ft_cfg.get("gamma", 0.99))
    tau = float(ft_cfg.get("tau", 0.01))
    actor_lr = float(ft_cfg.get("actor_lr", 3e-4))
    critic_lr = float(ft_cfg.get("critic_lr", 3e-4))
    weight_decay = float(ft_cfg.get("weight_decay", 1e-3))
    grad_norm = float(ft_cfg.get("grad_norm", 1.0))
    policy_noise = float(ft_cfg.get("policy_noise", 0.2))
    noise_clip = float(ft_cfg.get("noise_clip", 0.5))
    std_min = float(ft_cfg.get("std_min", 0.05))
    std_max = float(ft_cfg.get("std_max", 0.4))
    reward_scale = float(ft_cfg.get("reward_scale", 0.01))
    num_atoms = int(ft_cfg.get("num_atoms", 101))
    v_min = float(ft_cfg.get("v_min", -10.0))
    v_max = float(ft_cfg.get("v_max", 150.0))

    max_epochs = int(cfg.train.params.config.max_epochs)
    save_frequency = int(cfg.train.params.config.save_frequency)
    num_envs = int(cfg.task.env.numEnvs)

    set_seed(int(cfg.seed))
    env = isaacgymenvs.make(
        int(cfg.seed),
        cfg.task.name,
        num_envs,
        cfg.sim_device,
        cfg.rl_device,
        -1,
        True,
        multi_gpu=False,
        virtual_screen_capture=False,
        force_render=False,
        cfg=cfg,
    )

    device = torch.device(env.rl_device)
    exp_dir = Path(train_dir) / "0_marker_mlp_fasttd3"
    nn_dir = exp_dir / "nn"
    summaries_dir = exp_dir / "summaries"
    nn_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(summaries_dir))

    try:
        obs_dim = int(env.num_obs)
        state_dim = int(env.num_states)
        act_dim = int(env.num_actions)

        actor = FastTD3Actor(obs_dim, act_dim).to(device)
        target_actor = FastTD3Actor(obs_dim, act_dim).to(device)
        target_actor.load_state_dict(actor.state_dict())

        critic = FastTD3Critic(state_dim, act_dim, num_atoms=num_atoms, v_min=v_min, v_max=v_max).to(device)
        target_critic = FastTD3Critic(state_dim, act_dim, num_atoms=num_atoms, v_min=v_min, v_max=v_max).to(device)
        target_critic.load_state_dict(critic.state_dict())

        obs_rms = EmpiricalNormalizer((obs_dim,)).to(device)
        state_rms = EmpiricalNormalizer((state_dim,)).to(device)

        actor_opt = torch.optim.AdamW(actor.parameters(), lr=actor_lr, weight_decay=weight_decay)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=critic_lr, weight_decay=weight_decay)
        scaler = torch.cuda.amp.GradScaler()

        replay = FastTD3ReplayBuffer(buffer_size, obs_dim, state_dim, act_dim, device=device)

        # Mixed-noise exploration schedule: 90% log-uniform [std_min, std_max], 10% std_min
        num_explore = max(1, int(0.9 * num_envs))
        env_noise_std = torch.full((num_envs,), std_min, dtype=torch.float32, device=device)
        if num_explore > 1:
            log_stds = torch.linspace(
                float(torch.log(torch.tensor(std_min))),
                float(torch.log(torch.tensor(std_max))),
                num_explore,
                device=device,
            )
            env_noise_std[:num_explore] = torch.exp(log_stds)

        obs_dict = env.reset()
        obs = obs_dict["obs"].clone()
        states = obs_dict["states"].clone()
        prev_done = torch.zeros(num_envs, dtype=torch.bool, device=device)
        cur_ep_ret = torch.zeros(num_envs, dtype=torch.float32, device=device)
        finished_returns = deque(maxlen=3000)

        total_frames = 0
        start_time = time.time()
        last_qf_loss = 0.0
        last_actor_loss = 0.0
        last_q_mean = 0.0
        last_sat = 0.0

        for epoch in range(1, max_epochs + 1):
            epoch_start = time.time()
            for _ in range(horizon_length):
                with torch.no_grad():
                    if replay.size < learning_starts:
                        actions = torch.empty((num_envs, act_dim), device=device).uniform_(-1.0, 1.0)
                    else:
                        actor.eval()
                        mu = actor(obs_rms(obs, update=False))
                        noise = torch.randn_like(mu) * env_noise_std[:, None]
                        actions = torch.clamp(mu + noise, -1.0, 1.0)

                next_obs_dict, raw_rew, done, extras = env.step(actions)
                next_obs = next_obs_dict["obs"].clone()
                next_states = next_obs_dict["states"].clone()
                done_bool = done.bool()
                trunc_bool = extras["time_outs"].bool()
                terminated = (done_bool & (~trunc_bool)).float()

                # Exclude 1-step VecTask auto-reset teleport frames.
                valid_ids = (~prev_done).nonzero(as_tuple=False).squeeze(-1)
                if valid_ids.numel() > 0:
                    obs_rms.update(obs[valid_ids])
                    state_rms.update(states[valid_ids])
                    replay.add(
                        obs=obs[valid_ids],
                        next_obs=next_obs[valid_ids],
                        states=states[valid_ids],
                        next_states=next_states[valid_ids],
                        actions=actions[valid_ids],
                        rewards=raw_rew[valid_ids] * reward_scale,
                        terminated=terminated[valid_ids],
                    )

                cur_ep_ret += raw_rew
                done_ids = done_bool.nonzero(as_tuple=False).squeeze(-1)
                if done_ids.numel() > 0:
                    finished_returns.extend(cur_ep_ret[done_ids].detach().cpu().tolist())
                    cur_ep_ret[done_ids] = 0.0

                prev_done = done_bool
                obs = next_obs
                states = next_states
                total_frames += num_envs

            if replay.size >= max(learning_starts, batch_size):
                actor.train()
                critic.train()
                for upd in range(num_updates):
                    batch = replay.sample(batch_size)
                    norm_obs = obs_rms(batch["obs"], update=False)
                    norm_next_obs = obs_rms(batch["next_obs"], update=False)
                    norm_states = state_rms(batch["states"], update=False)
                    norm_next_states = state_rms(batch["next_states"], update=False)

                    with torch.no_grad():
                        with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                            next_actions = target_actor(norm_next_obs)
                            noise = torch.clamp(
                                torch.randn_like(next_actions) * policy_noise,
                                -noise_clip,
                                noise_clip,
                            )
                            next_actions = torch.clamp(next_actions + noise, -1.0, 1.0)
                            tq1_logits, tq2_logits = target_critic(norm_next_states, next_actions)
                        tq1_probs = F.softmax(tq1_logits.float(), dim=-1)
                        tq2_probs = F.softmax(tq2_logits.float(), dim=-1)
                        tq1_val = (tq1_probs * critic.support).sum(dim=-1, keepdim=True)
                        tq2_val = (tq2_probs * critic.support).sum(dim=-1, keepdim=True)
                        use_q1 = tq1_val < tq2_val
                        next_probs = torch.where(use_q1, tq1_probs, tq2_probs)
                        target_probs, sat = project_c51_distribution(
                            next_probs=next_probs,
                            rewards=batch["rewards"],
                            terminated=batch["terminated"],
                            gamma=gamma,
                            support=critic.support,
                            v_min=v_min,
                            v_max=v_max,
                        )
                        last_sat = float(sat.item())

                    critic_opt.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                        q1_logits, q2_logits = critic(norm_states, batch["actions"])
                    loss1 = -(target_probs * F.log_softmax(q1_logits.float(), dim=-1)).sum(dim=-1).mean()
                    loss2 = -(target_probs * F.log_softmax(q2_logits.float(), dim=-1)).sum(dim=-1).mean()
                    qf_loss = loss1 + loss2
                    scaler.scale(qf_loss).backward()
                    scaler.unscale_(critic_opt)
                    nn.utils.clip_grad_norm_(critic.parameters(), grad_norm)
                    scaler.step(critic_opt)
                    last_qf_loss = float(qf_loss.detach().item())

                    if upd % policy_frequency == 0:
                        for p in critic.parameters():
                            p.requires_grad_(False)
                        actor_opt.zero_grad(set_to_none=True)
                        with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                            pi_actions = actor(norm_obs)
                            q1_pi, q2_pi = critic.q_values(norm_states, pi_actions)
                            q_pi = 0.5 * (q1_pi + q2_pi)
                            actor_loss = -q_pi.mean()
                        scaler.scale(actor_loss).backward()
                        scaler.unscale_(actor_opt)
                        nn.utils.clip_grad_norm_(actor.parameters(), grad_norm)
                        scaler.step(actor_opt)
                        for p in critic.parameters():
                            p.requires_grad_(True)
                        last_actor_loss = float(actor_loss.detach().item())
                        last_q_mean = float(q_pi.detach().mean().item())

                        _soft_update(target_actor, actor, tau)
                        _soft_update(target_critic, critic, tau)

                    scaler.update()

            mean_ret = float(sum(finished_returns) / len(finished_returns)) if finished_returns else float(cur_ep_ret.mean().item())
            mean_succ = float(env.prev_episode_successes.mean().item())
            tol = float(env.success_tolerance)
            epoch_dt = max(1e-6, time.time() - epoch_start)
            fps = float(horizon_length * num_envs) / epoch_dt

            writer.add_scalar("info/epochs", float(epoch), total_frames)
            writer.add_scalar("rewards/step", mean_ret, total_frames)
            writer.add_scalar("mean_successes/frame", mean_succ, total_frames)
            writer.add_scalar("scalars/success_tolerance/frame", tol, total_frames)
            writer.add_scalar("losses/qf_loss", last_qf_loss, total_frames)
            writer.add_scalar("losses/actor_loss", last_actor_loss, total_frames)
            writer.add_scalar("fasttd3/q_mean", last_q_mean, total_frames)
            writer.add_scalar("fasttd3/target_saturation_fraction", last_sat, total_frames)
            writer.add_scalar("fasttd3/buffer_size", float(replay.size), total_frames)
            writer.add_scalar("fasttd3/fps", fps, total_frames)

            if max_epochs <= 10 or epoch % 50 == 0 or epoch == max_epochs:
                print(
                    f"[FastTD3] ep={epoch}/{max_epochs} frames={total_frames} ret={mean_ret:.2f} "
                    f"succ={mean_succ:.4f} tol={tol:.4f} qf={last_qf_loss:.4f} act={last_actor_loss:.4f} "
                    f"buf={replay.size} fps={fps:.0f} elapsed={time.time()-start_time:.1f}s",
                    flush=True,
                )

            if epoch % save_frequency == 0 or epoch == max_epochs:
                ckpt_path = nn_dir / f"last_0_marker_mlp_fasttd3_ep_{epoch}.pth"
                torch.save(
                    {
                        "epoch": epoch,
                        "total_frames": total_frames,
                        "actor": actor.state_dict(),
                        "critic": critic.state_dict(),
                        "target_actor": target_actor.state_dict(),
                        "target_critic": target_critic.state_dict(),
                        "obs_rms": obs_rms.state_dict(),
                        "state_rms": state_rms.state_dict(),
                        "actor_optimizer": actor_opt.state_dict(),
                        "critic_optimizer": critic_opt.state_dict(),
                    },
                    ckpt_path,
                )

        writer.flush()
    finally:
        writer.close()
        env.gym.destroy_sim(env.sim)
