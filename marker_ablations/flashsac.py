"""Off-policy FlashSAC for Isaac Gym SimToolRealMarker (PyTorch 1.12 compatible).

Combines FlashSAC core mechanisms with lessons from FastTD3 v2:
1. Inverted Residual + Pre-activation BatchNorm1d + Post-RMSNorm backbone.
2. Cross-Batch Value Prediction (concatenated current & next pairs for shared BN stats).
3. Unified entropy target via target action std (sigma_tgt = 0.18).
4. Symmetric symlog two-hot distributional critic [-10, 10] with zero-init head (E[Q0] = 0.0).
5. Anti-tanh saturation init + pre-tanh regularization + critic warmup + tau = 0.05 + n_step = 3.
"""
from collections import deque
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .fasttd3 import (
    EmpiricalNormalizer,
    FastTD3ReplayBuffer,
    NStepAccumulator,
    _soft_update,
    symexp,
    twohot_symlog_encode,
)


class RMSNorm(nn.Module):
    """Per-sample Root Mean Square Normalization computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return rms.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class InvertedResidualBlock(nn.Module):
    """Pre-activation BatchNorm1d inverted bottleneck residual block."""

    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        hidden = int(dim * expansion)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(x))
        h = self.fc1(h)
        h = F.silu(self.bn2(h))
        h = self.fc2(h)
        return x + h


class FlashSACActor(nn.Module):
    """Squashed Gaussian policy with Inverted Residual + BN + RMSNorm backbone."""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        num_blocks: int = 2,
        expansion: int = 2,
    ):
        super().__init__()
        self.in_proj = nn.Linear(obs_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [InvertedResidualBlock(hidden_dim, expansion=expansion) for _ in range(num_blocks)]
        )
        self.norm = RMSNorm(hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)
        nn.init.uniform_(self.mean_head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.uniform_(self.log_std_head.weight, -1e-3, 1e-3)
        nn.init.constant_(self.log_std_head.bias, -1.0)

    def _trunk(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(obs)
        for blk in self.blocks:
            h = blk(h)
        return F.silu(self.norm(h))

    def sample_and_log_prob(self, obs: torch.Tensor, deterministic: bool = False):
        h = self._trunk(obs)
        mean_raw = self.mean_head(h)
        log_std_raw = self.log_std_head(h)
        with torch.cuda.amp.autocast(enabled=False):
            mean = mean_raw.float()
            log_std = torch.clamp(log_std_raw.float(), self.LOG_STD_MIN, self.LOG_STD_MAX)
            std = torch.exp(log_std)
            if deterministic:
                u = mean
            else:
                u = mean + std * torch.randn_like(mean)
            action = torch.tanh(u)
            log_prob_gauss = -0.5 * (
                ((u - mean) / std).square() + 2.0 * log_std + math.log(2.0 * math.pi)
            )
            log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
            log_prob = (log_prob_gauss - log_det).sum(dim=-1, keepdim=True)
            return action, log_prob, mean

    def forward(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        action, _, _ = self.sample_and_log_prob(obs, deterministic=deterministic)
        return action


class FlashSACQNet(nn.Module):
    """Single Inverted-Residual distributional Q-network over (privileged_state, action)."""

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        num_atoms: int = 101,
        hidden_dim: int = 512,
        num_blocks: int = 2,
        expansion: int = 2,
    ):
        super().__init__()
        self.in_proj = nn.Linear(state_dim + act_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [InvertedResidualBlock(hidden_dim, expansion=expansion) for _ in range(num_blocks)]
        )
        self.norm = RMSNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, num_atoms)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([states, actions], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(F.silu(self.norm(h)))


class FlashSACCritic(nn.Module):
    """Twin symmetric symlog two-hot distributional Q-networks for asymmetric FlashSAC."""

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        num_atoms: int = 101,
        v_min: float = -10.0,
        v_max: float = 10.0,
        hidden_dim: int = 512,
        num_blocks: int = 2,
        expansion: int = 2,
    ):
        super().__init__()
        self.num_atoms = int(num_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.q1 = FlashSACQNet(
            state_dim, act_dim, num_atoms=self.num_atoms, hidden_dim=hidden_dim, num_blocks=num_blocks, expansion=expansion
        )
        self.q2 = FlashSACQNet(
            state_dim, act_dim, num_atoms=self.num_atoms, hidden_dim=hidden_dim, num_blocks=num_blocks, expansion=expansion
        )
        self.register_buffer("support", torch.linspace(self.v_min, self.v_max, self.num_atoms))

    def forward(self, states: torch.Tensor, actions: torch.Tensor):
        return self.q1(states, actions), self.q2(states, actions)

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        z = (F.softmax(logits.float(), dim=-1) * self.support).sum(dim=-1, keepdim=True)
        return symexp(z)

    def q_values(self, states: torch.Tensor, actions: torch.Tensor):
        logits1, logits2 = self.forward(states, actions)
        return self.decode(logits1), self.decode(logits2)


@torch.no_grad()
def _sync_bn_buffers(target: nn.Module, source: nn.Module) -> None:
    for tm, sm in zip(target.modules(), source.modules()):
        if isinstance(tm, nn.BatchNorm1d) and isinstance(sm, nn.BatchNorm1d):
            tm.running_mean.copy_(sm.running_mean)
            tm.running_var.copy_(sm.running_var)
            tm.num_batches_tracked.copy_(sm.num_batches_tracked)


def run_flashsac(cfg, out_dir: Path, train_dir: str) -> None:
    """Train FlashSAC on unmodified SimToolRealMarker with matching TensorBoard & checkpoint layout."""
    from omegaconf import OmegaConf
    from tensorboardX import SummaryWriter
    import isaacgymenvs
    from isaacgymenvs.utils.utils import set_seed

    fs_cfg = OmegaConf.to_container(cfg.get("flashsac", {}), resolve=True) if cfg.get("flashsac") is not None else {}
    horizon_length = int(fs_cfg.get("horizon_length", 16))
    num_updates = int(fs_cfg.get("num_updates", 16))
    policy_frequency = int(fs_cfg.get("policy_frequency", 2))
    batch_size = int(fs_cfg.get("batch_size", 32768))
    buffer_size = int(fs_cfg.get("buffer_size", 2000000))
    learning_starts = int(fs_cfg.get("learning_starts", 65536))
    gamma = float(fs_cfg.get("gamma", 0.99))
    tau = float(fs_cfg.get("tau", 0.05))
    actor_warmup_epochs = int(fs_cfg.get("actor_warmup_epochs", 30))
    pre_tanh_reg = float(fs_cfg.get("pre_tanh_reg", 1e-4))
    n_step = int(fs_cfg.get("n_step", 3))
    actor_lr = float(fs_cfg.get("actor_lr", 3e-4))
    critic_lr = float(fs_cfg.get("critic_lr", 3e-4))
    alpha_lr = float(fs_cfg.get("alpha_lr", 3e-4))
    weight_decay = float(fs_cfg.get("weight_decay", 1e-3))
    grad_norm = float(fs_cfg.get("grad_norm", 1.0))
    reward_scale = float(fs_cfg.get("reward_scale", 0.01))
    target_std = float(fs_cfg.get("target_std", 0.18))
    init_alpha = float(fs_cfg.get("init_alpha", 0.05))
    num_atoms = int(fs_cfg.get("num_atoms", 101))
    v_min = float(fs_cfg.get("v_min", -10.0))
    v_max = float(fs_cfg.get("v_max", 10.0))
    hidden_dim = int(fs_cfg.get("hidden_dim", 512))
    num_blocks = int(fs_cfg.get("num_blocks", 2))
    expansion = int(fs_cfg.get("expansion", 2))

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
    exp_dir = Path(train_dir) / "0_marker_mlp_flashsac"
    nn_dir = exp_dir / "nn"
    summaries_dir = exp_dir / "summaries"
    nn_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(summaries_dir))

    try:
        obs_dim = int(env.num_obs)
        state_dim = int(env.num_states)
        act_dim = int(env.num_actions)

        actor = FlashSACActor(obs_dim, act_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, expansion=expansion).to(device)
        critic = FlashSACCritic(
            state_dim,
            act_dim,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            expansion=expansion,
        ).to(device)
        target_critic = FlashSACCritic(
            state_dim,
            act_dim,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            expansion=expansion,
        ).to(device)
        target_critic.load_state_dict(critic.state_dict())

        obs_rms = EmpiricalNormalizer((obs_dim,)).to(device)
        state_rms = EmpiricalNormalizer((state_dim,)).to(device)

        log_alpha = nn.Parameter(torch.tensor(math.log(init_alpha), dtype=torch.float32, device=device))
        target_entropy = float(act_dim) * 0.5 * math.log(2.0 * math.pi * math.e * (target_std ** 2))

        actor_opt = torch.optim.AdamW(actor.parameters(), lr=actor_lr, weight_decay=weight_decay)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=critic_lr, weight_decay=weight_decay)
        alpha_opt = torch.optim.Adam([log_alpha], lr=alpha_lr)
        scaler = torch.cuda.amp.GradScaler()

        replay = FastTD3ReplayBuffer(buffer_size, obs_dim, state_dim, act_dim, device=device)
        nstep_acc = NStepAccumulator(n_step, num_envs, obs_dim, state_dim, act_dim, gamma, device=device)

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
        last_entropy = -target_entropy

        for epoch in range(1, max_epochs + 1):
            epoch_start = time.time()
            for _ in range(horizon_length):
                with torch.no_grad():
                    if replay.size < learning_starts:
                        actions = torch.empty((num_envs, act_dim), device=device).uniform_(-1.0, 1.0)
                    else:
                        actor.eval()
                        actions, _, _ = actor.sample_and_log_prob(obs_rms(obs, update=False), deterministic=False)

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
                for upd in range(num_updates):
                    batch = replay.sample(batch_size)
                    norm_obs = obs_rms(batch["obs"], update=False)
                    norm_next_obs = obs_rms(batch["next_obs"], update=False)
                    norm_states = state_rms(batch["states"], update=False)
                    norm_next_states = state_rms(batch["next_states"], update=False)
                    bsz = norm_states.shape[0]
                    alpha = float(log_alpha.detach().exp().item())

                    with torch.no_grad():
                        actor.eval()
                        target_critic.train()
                        with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                            next_actions, next_log_prob, _ = actor.sample_and_log_prob(norm_next_obs, deterministic=False)
                            states_cb = torch.cat([norm_states, norm_next_states], dim=0)
                            actions_cb = torch.cat([batch["actions"], next_actions], dim=0)
                            tl1_cb, tl2_cb = target_critic(states_cb, actions_cb)
                        tq1_next = target_critic.decode(tl1_cb[bsz:])
                        tq2_next = target_critic.decode(tl2_cb[bsz:])
                        q_next = torch.minimum(tq1_next.float(), tq2_next.float()) - alpha * next_log_prob.float()
                        y = batch["rewards"][:, None] + (1.0 - batch["terminated"][:, None]) * batch["discounts"][:, None] * q_next
                        target_probs, sat = twohot_symlog_encode(y, critic.support)
                        last_sat = float(sat.item())

                    critic.train()
                    critic_opt.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                        states_cb = torch.cat([norm_states, norm_next_states], dim=0)
                        actions_cb = torch.cat([batch["actions"], next_actions], dim=0)
                        q1_cb, q2_cb = critic(states_cb, actions_cb)
                    q1_logits = q1_cb[:bsz]
                    q2_logits = q2_cb[:bsz]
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
                            critic.eval()
                            actor.train()
                            for p in critic.parameters():
                                p.requires_grad_(False)
                            actor_opt.zero_grad(set_to_none=True)
                            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                                pi_actions, log_prob, pre_mean = actor.sample_and_log_prob(norm_obs, deterministic=False)
                                q1_pi, q2_pi = critic.q_values(norm_states, pi_actions)
                                q_pi = torch.minimum(q1_pi.float(), q2_pi.float())
                                actor_loss = (alpha * log_prob.float() - q_pi).mean() + pre_tanh_reg * pre_mean.float().square().mean()
                            scaler.scale(actor_loss).backward()
                            scaler.unscale_(actor_opt)
                            nn.utils.clip_grad_norm_(actor.parameters(), grad_norm)
                            scaler.step(actor_opt)
                            for p in critic.parameters():
                                p.requires_grad_(True)

                            alpha_opt.zero_grad(set_to_none=True)
                            alpha_loss = -(log_alpha * (log_prob.detach().float() + target_entropy)).mean()
                            alpha_loss.backward()
                            alpha_opt.step()
                            with torch.no_grad():
                                log_alpha.clamp_(-10.0, 2.0)

                            last_actor_loss = float(actor_loss.detach().item())
                            last_q_mean = float(q_pi.detach().mean().item())
                            last_act_sat = float((pi_actions.detach().abs() > 0.95).float().mean().item())
                            last_pre_tanh_abs = float(pre_mean.detach().abs().mean().item())
                            last_entropy = float((-log_prob.detach()).mean().item())
                        elif upd == num_updates - policy_frequency or upd == num_updates - 1:
                            with torch.no_grad():
                                critic.eval()
                                actor.eval()
                                pi_actions, log_prob, pre_mean = actor.sample_and_log_prob(norm_obs, deterministic=False)
                                q1_pi, q2_pi = critic.q_values(norm_states, pi_actions)
                                q_pi = torch.minimum(q1_pi.float(), q2_pi.float())
                                last_q_mean = float(q_pi.mean().item())
                                last_act_sat = float((pi_actions.abs() > 0.95).float().mean().item())
                                last_pre_tanh_abs = float(pre_mean.abs().mean().item())
                                last_entropy = float((-log_prob).mean().item())

                    _soft_update(target_critic, critic, tau)
                    _sync_bn_buffers(target_critic, critic)
                    scaler.update()

            mean_ret = float(sum(finished_returns) / len(finished_returns)) if finished_returns else float(cur_ep_ret.mean().item())
            mean_succ = float(env.prev_episode_successes.mean().item())
            tol = float(env.success_tolerance)
            epoch_dt = max(1e-6, time.time() - epoch_start)
            fps = float(horizon_length * num_envs) / epoch_dt
            cur_alpha = float(log_alpha.detach().exp().item())

            writer.add_scalar("info/epochs", float(epoch), total_frames)
            writer.add_scalar("rewards/step", mean_ret, total_frames)
            writer.add_scalar("mean_successes/frame", mean_succ, total_frames)
            writer.add_scalar("scalars/success_tolerance/frame", tol, total_frames)
            writer.add_scalar("losses/qf_loss", last_qf_loss, total_frames)
            writer.add_scalar("losses/actor_loss", last_actor_loss, total_frames)
            writer.add_scalar("flashsac/q_mean", last_q_mean, total_frames)
            writer.add_scalar("flashsac/alpha", cur_alpha, total_frames)
            writer.add_scalar("flashsac/entropy", last_entropy, total_frames)
            writer.add_scalar("flashsac/target_entropy", target_entropy, total_frames)
            writer.add_scalar("flashsac/target_saturation_fraction", last_sat, total_frames)
            writer.add_scalar("flashsac/action_sat_frac", last_act_sat, total_frames)
            writer.add_scalar("flashsac/pre_tanh_abs_mean", last_pre_tanh_abs, total_frames)
            writer.add_scalar("flashsac/buffer_size", float(replay.size), total_frames)
            writer.add_scalar("flashsac/fps", fps, total_frames)

            if max_epochs <= 10 or epoch % 50 == 0 or epoch == max_epochs:
                print(
                    f"[FlashSAC] ep={epoch}/{max_epochs} frames={total_frames} ret={mean_ret:.2f} "
                    f"succ={mean_succ:.4f} tol={tol:.4f} qf={last_qf_loss:.4f} act={last_actor_loss:.4f} "
                    f"q_mean={last_q_mean:.3f} alpha={cur_alpha:.4f} ent={last_entropy:.2f} sat={last_act_sat:.3f} "
                    f"buf={replay.size} fps={fps:.0f} elapsed={time.time()-start_time:.1f}s",
                    flush=True,
                )

            if epoch % save_frequency == 0 or epoch == max_epochs:
                ckpt_path = nn_dir / f"last_0_marker_mlp_flashsac_ep_{epoch}.pth"
                torch.save(
                    {
                        "epoch": epoch,
                        "total_frames": total_frames,
                        "actor": actor.state_dict(),
                        "critic": critic.state_dict(),
                        "target_critic": target_critic.state_dict(),
                        "log_alpha": log_alpha.detach().clone(),
                        "obs_rms": obs_rms.state_dict(),
                        "state_rms": state_rms.state_dict(),
                        "actor_optimizer": actor_opt.state_dict(),
                        "critic_optimizer": critic_opt.state_dict(),
                        "alpha_optimizer": alpha_opt.state_dict(),
                    },
                    ckpt_path,
                )

        writer.flush()
    finally:
        writer.close()
        env.gym.destroy_sim(env.sim)
