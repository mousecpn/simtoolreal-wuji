"""Off-policy FastTD3 v2 for Isaac Gym SimToolRealMarker (PyTorch 1.12 compatible).

Fixes over v1:
1. Symmetric symlog two-hot distributional critic [-10, 10] with zero-init head (E[Q0] = 0.0).
2. Faster target tracking (tau = 0.05) + critic-only warmup (actor_warmup_epochs = 30).
3. Anti-tanh saturation: small actor head init [-1e-3, 1e-3] + pre-tanh L2 penalty.
4. Vectorized GPU n-step returns (n_step = 3) respecting VecTask auto-reset boundaries.
"""
from collections import deque
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return x.sign() * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return x.sign() * torch.expm1(x.abs())


@torch.no_grad()
def twohot_symlog_encode(targets: torch.Tensor, support: torch.Tensor):
    """Encode scalar targets into two-hot categorical probabilities in symlog space."""
    z_raw = symlog(targets.detach().float().reshape(-1))
    sat_fraction = ((z_raw < support[0]) | (z_raw > support[-1])).float().mean()
    z = z_raw.clamp(support[0], support[-1])
    num_atoms = support.numel()
    pos = (z - support[0]) / (support[-1] - support[0]) * (num_atoms - 1)
    lower = pos.floor().long().clamp(0, num_atoms - 1)
    upper = (lower + 1).clamp(max=num_atoms - 1)
    w = (pos - lower.float()).clamp(0.0, 1.0)
    probs = torch.zeros((z.numel(), num_atoms), device=z.device, dtype=torch.float32)
    probs.scatter_add_(1, lower[:, None], (1.0 - w)[:, None])
    probs.scatter_add_(1, upper[:, None], w[:, None])
    return probs, sat_fraction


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


class NStepAccumulator:
    """Pure-GPU n-step transition accumulator skipping VecTask auto-reset teleport frames."""

    def __init__(
        self,
        n_step: int,
        num_envs: int,
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        gamma: float,
        device,
    ):
        self.n_step = int(n_step)
        assert self.n_step >= 1
        self.num_envs = int(num_envs)
        self.gamma = float(gamma)
        self.device = device

        self.obs_buf = torch.zeros((self.num_envs, self.n_step, obs_dim), dtype=torch.float32, device=device)
        self.state_buf = torch.zeros((self.num_envs, self.n_step, state_dim), dtype=torch.float32, device=device)
        self.act_buf = torch.zeros((self.num_envs, self.n_step, act_dim), dtype=torch.float32, device=device)
        self.rew_buf = torch.zeros((self.num_envs, self.n_step), dtype=torch.float32, device=device)
        self.q_len = torch.zeros((self.num_envs,), dtype=torch.long, device=device)

    @torch.no_grad()
    def step(
        self,
        obs: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        next_states: torch.Tensor,
        done_bool: torch.Tensor,
        terminated: torch.Tensor,
        prev_done: torch.Tensor,
    ):
        if bool(prev_done.any()):
            self.q_len[prev_done] = 0

        valid_mask = ~prev_done
        valid_ids = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid_ids.numel() == 0:
            return None

        idx = self.q_len[valid_ids]
        self.obs_buf[valid_ids, idx] = obs[valid_ids].float()
        self.state_buf[valid_ids, idx] = states[valid_ids].float()
        self.act_buf[valid_ids, idx] = actions[valid_ids].float()
        self.rew_buf[valid_ids, idx] = rewards[valid_ids].float()
        self.q_len[valid_ids] = idx + 1

        em_obs, em_next_obs = [], []
        em_states, em_next_states = [], []
        em_actions, em_rewards, em_term, em_disc = [], [], [], []

        # Flush terminated/truncated episodes without crossing episode boundaries.
        done_valid = valid_mask & done_bool
        if bool(done_valid.any()):
            for length in range(1, self.n_step + 1):
                ids_l = (done_valid & (self.q_len == length)).nonzero(as_tuple=False).squeeze(-1)
                if ids_l.numel() == 0:
                    continue
                n_obs_l = next_obs[ids_l].float()
                n_st_l = next_states[ids_l].float()
                term_l = terminated[ids_l].float()
                for j in range(length):
                    steps_rem = length - j
                    ret = torch.zeros((ids_l.numel(),), dtype=torch.float32, device=self.device)
                    for k in range(j, length):
                        ret = ret + (self.gamma ** (k - j)) * self.rew_buf[ids_l, k]
                    disc = torch.full((ids_l.numel(),), self.gamma ** steps_rem, dtype=torch.float32, device=self.device)
                    em_obs.append(self.obs_buf[ids_l, j])
                    em_next_obs.append(n_obs_l)
                    em_states.append(self.state_buf[ids_l, j])
                    em_next_states.append(n_st_l)
                    em_actions.append(self.act_buf[ids_l, j])
                    em_rewards.append(ret)
                    em_term.append(term_l)
                    em_disc.append(disc)
            self.q_len[done_valid] = 0

        # Emit full n-step transitions for continuing environments.
        full_ids = (valid_mask & (~done_bool) & (self.q_len == self.n_step)).nonzero(as_tuple=False).squeeze(-1)
        if full_ids.numel() > 0:
            ret = torch.zeros((full_ids.numel(),), dtype=torch.float32, device=self.device)
            for k in range(self.n_step):
                ret = ret + (self.gamma ** k) * self.rew_buf[full_ids, k]
            disc = torch.full((full_ids.numel(),), self.gamma ** self.n_step, dtype=torch.float32, device=self.device)
            em_obs.append(self.obs_buf[full_ids, 0])
            em_next_obs.append(next_obs[full_ids].float())
            em_states.append(self.state_buf[full_ids, 0])
            em_next_states.append(next_states[full_ids].float())
            em_actions.append(self.act_buf[full_ids, 0])
            em_rewards.append(ret)
            em_term.append(terminated[full_ids].float())
            em_disc.append(disc)

            if self.n_step > 1:
                self.obs_buf[full_ids, : self.n_step - 1] = self.obs_buf[full_ids, 1:].clone()
                self.state_buf[full_ids, : self.n_step - 1] = self.state_buf[full_ids, 1:].clone()
                self.act_buf[full_ids, : self.n_step - 1] = self.act_buf[full_ids, 1:].clone()
                self.rew_buf[full_ids, : self.n_step - 1] = self.rew_buf[full_ids, 1:].clone()
            self.q_len[full_ids] = self.n_step - 1

        if not em_obs:
            return None
        return (
            torch.cat(em_obs, dim=0),
            torch.cat(em_next_obs, dim=0),
            torch.cat(em_states, dim=0),
            torch.cat(em_next_states, dim=0),
            torch.cat(em_actions, dim=0),
            torch.cat(em_rewards, dim=0),
            torch.cat(em_term, dim=0),
            torch.cat(em_disc, dim=0),
        )


class FastTD3ReplayBuffer:
    """Pure-GPU circular replay buffer storing asymmetric actor/critic n-step transitions."""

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
        self.discounts = torch.zeros((self.capacity,), dtype=torch.float32, device=device)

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
        discounts: torch.Tensor,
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
        discounts = discounts.detach().to(device=self.device, dtype=torch.float32).reshape(-1)

        if n >= self.capacity:
            sl = slice(-self.capacity, None)
            self.obs[:] = obs[sl]
            self.next_obs[:] = next_obs[sl]
            self.states[:] = states[sl]
            self.next_states[:] = next_states[sl]
            self.actions[:] = actions[sl]
            self.rewards[:] = rewards[sl]
            self.terminated[:] = terminated[sl]
            self.discounts[:] = discounts[sl]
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
            self.discounts[self.write_idx : end] = discounts[:first]

            rem = n - first
            if rem > 0:
                self.obs[:rem] = obs[first:]
                self.next_obs[:rem] = next_obs[first:]
                self.states[:rem] = states[first:]
                self.next_states[:rem] = next_states[first:]
                self.actions[:rem] = actions[first:]
                self.rewards[:rem] = rewards[first:]
                self.terminated[:rem] = terminated[first:]
                self.discounts[:rem] = discounts[first:]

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
            "discounts": self.discounts[idx],
        }


class FastTD3Actor(nn.Module):
    """MLP deterministic policy with LayerNorm + SiLU, small-init head, and Tanh action bounds."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims=(512, 256, 128)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.LayerNorm(h), nn.SiLU()])
            in_dim = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, act_dim)
        nn.init.uniform_(self.head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.head.bias)

    def forward_with_pre_tanh(self, obs: torch.Tensor):
        pre_tanh = self.head(self.trunk(obs))
        return torch.tanh(pre_tanh), pre_tanh

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(self.trunk(obs)))


class DistributionalQNet(nn.Module):
    """Single symlog two-hot distributional Q-network over (privileged_state, action)."""

    def __init__(self, state_dim: int, act_dim: int, num_atoms: int = 101, hidden_dims=(1024, 512, 256)):
        super().__init__()
        layers = []
        in_dim = state_dim + act_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.LayerNorm(h), nn.SiLU()])
            in_dim = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, num_atoms)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat([states, actions], dim=-1)))


class FastTD3Critic(nn.Module):
    """Twin symmetric symlog distributional Q-networks for asymmetric TD3."""

    def __init__(self, state_dim: int, act_dim: int, num_atoms: int = 101, v_min: float = -10.0, v_max: float = 10.0):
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
        z1 = (F.softmax(logits1.float(), dim=-1) * self.support).sum(dim=-1, keepdim=True)
        z2 = (F.softmax(logits2.float(), dim=-1) * self.support).sum(dim=-1, keepdim=True)
        return symexp(z1), symexp(z2)


@torch.no_grad()
def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def run_fasttd3(cfg, out_dir: Path, train_dir: str) -> None:
    """Train FastTD3 v2 on unmodified SimToolRealMarker with matching TensorBoard & checkpoint layout."""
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
    tau = float(ft_cfg.get("tau", 0.05))
    actor_warmup_epochs = int(ft_cfg.get("actor_warmup_epochs", 30))
    pre_tanh_reg = float(ft_cfg.get("pre_tanh_reg", 1e-3))
    n_step = int(ft_cfg.get("n_step", 3))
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
    v_max = float(ft_cfg.get("v_max", 10.0))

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
    exp_name = str(cfg.train.params.config.name)
    exp_dir = Path(train_dir) / exp_name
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
        nstep_acc = NStepAccumulator(n_step, num_envs, obs_dim, state_dim, act_dim, gamma, device=device)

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
        last_act_sat = 0.0
        last_pre_tanh_abs = 0.0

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

                valid_ids = (~prev_done).nonzero(as_tuple=False).squeeze(-1)
                if valid_ids.numel() > 0:
                    obs_rms.update(obs[valid_ids])
                    state_rms.update(states[valid_ids])

                emitted = nstep_acc.step(
                    obs=obs,
                    states=states,
                    actions=actions,
                    rewards=raw_rew * reward_scale,
                    next_obs=next_obs,
                    next_states=next_states,
                    done_bool=done_bool,
                    terminated=terminated,
                    prev_done=prev_done,
                )
                if emitted is not None:
                    replay.add(*emitted)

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
                            tq1_next, tq2_next = target_critic.q_values(norm_next_states, next_actions)
                        q_next = torch.minimum(tq1_next.float(), tq2_next.float())
                        y = batch["rewards"][:, None] + (1.0 - batch["terminated"][:, None]) * batch["discounts"][:, None] * q_next
                        target_probs, sat = twohot_symlog_encode(y, critic.support)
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
                        if epoch > actor_warmup_epochs:
                            for p in critic.parameters():
                                p.requires_grad_(False)
                            actor_opt.zero_grad(set_to_none=True)
                            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                                pi_actions, pre_tanh = actor.forward_with_pre_tanh(norm_obs)
                                q1_pi, q2_pi = critic.q_values(norm_states, pi_actions)
                                q_pi = 0.5 * (q1_pi.float() + q2_pi.float())
                                actor_loss = -q_pi.mean() + pre_tanh_reg * pre_tanh.float().square().mean()
                            scaler.scale(actor_loss).backward()
                            scaler.unscale_(actor_opt)
                            nn.utils.clip_grad_norm_(actor.parameters(), grad_norm)
                            scaler.step(actor_opt)
                            for p in critic.parameters():
                                p.requires_grad_(True)
                            last_actor_loss = float(actor_loss.detach().item())
                            last_q_mean = float(q_pi.detach().mean().item())
                            last_act_sat = float((pi_actions.detach().abs() > 0.95).float().mean().item())
                            last_pre_tanh_abs = float(pre_tanh.detach().abs().mean().item())
                            _soft_update(target_actor, actor, tau)
                        elif upd == num_updates - policy_frequency or upd == num_updates - 1:
                            with torch.no_grad():
                                pi_actions, pre_tanh = actor.forward_with_pre_tanh(norm_obs)
                                q1_pi, q2_pi = critic.q_values(norm_states, pi_actions)
                                q_pi = 0.5 * (q1_pi.float() + q2_pi.float())
                                last_q_mean = float(q_pi.mean().item())
                                last_act_sat = float((pi_actions.abs() > 0.95).float().mean().item())
                                last_pre_tanh_abs = float(pre_tanh.abs().mean().item())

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
            writer.add_scalar("fasttd3/action_sat_frac", last_act_sat, total_frames)
            writer.add_scalar("fasttd3/pre_tanh_abs_mean", last_pre_tanh_abs, total_frames)
            writer.add_scalar("fasttd3/buffer_size", float(replay.size), total_frames)
            writer.add_scalar("fasttd3/fps", fps, total_frames)
            mr_extras = env.extras.get("mixed_reset") if hasattr(env, "extras") else None
            if isinstance(mr_extras, dict):
                for k, v in mr_extras.items():
                    writer.add_scalar(f"mixed_reset/{k}/frame", float(v), total_frames)

            tag = "[FastTD3-v3]" if exp_name == "0_marker_mlp_fasttd3_v3" else "[FastTD3-v2]"
            if max_epochs <= 10 or epoch % 50 == 0 or epoch == max_epochs:
                print(
                    f"{tag} ep={epoch}/{max_epochs} frames={total_frames} ret={mean_ret:.2f} "
                    f"succ={mean_succ:.4f} tol={tol:.4f} qf={last_qf_loss:.4f} act={last_actor_loss:.4f} "
                    f"q_mean={last_q_mean:.3f} sat={last_act_sat:.3f} buf={replay.size} fps={fps:.0f} "
                    f"elapsed={time.time()-start_time:.1f}s",
                    flush=True,
                )

            if epoch % save_frequency == 0 or epoch == max_epochs:
                ckpt_path = nn_dir / f"last_{exp_name}_ep_{epoch}.pth"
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
