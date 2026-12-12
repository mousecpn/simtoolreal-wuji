"""Opt-in subclasses; native PPO/SAPG rollout and actor objective are inherited."""
import torch
from torch import nn
from rl_games.algos_torch import a2c_continuous, central_value, torch_ext
from .simbav2 import project_weights


class ProjectedCentralValue(central_value.CentralValueTrain):
    def calc_gradients(self, batch):
        loss = super().calc_gradients(batch)
        project_weights(self.model)
        return loss


class DistributionalCentralValue(central_value.CentralValueTrain):
    def update_dataset(self, batch):
        assert self.num_agents == 1 and not self.is_rnn
        assert self.pending_raw_returns is not None
        batch = dict(batch, raw_returns=self.pending_raw_returns)
        self.pending_raw_returns = None
        super().update_dataset(batch)

    def calc_gradients(self, batch):
        assert not self.multi_gpu, 'This isolated experiment uses one GPU'
        result = self.model(dict(obs=self._preproc_obs(batch['obs']), is_train=True))
        loss = self.model.codec.loss(result['logits'], batch['raw_returns'])
        loss = torch_ext.apply_masks([loss], batch.get('rnn_masks'))[0][0]
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.truncate_grads:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
        self.optimizer.step()
        return loss

    def train_net(self):
        raw = self.dataset.values_dict['raw_returns']
        if self.writter is not None:
            from .twohot import symlog
            support = self.model.codec.support
            low, high = float(support[0]), float(support[-1])
            z = symlog(raw)
            rate = ((z < low) | (z > high)).float().mean()
            self.writter.add_scalar('twohot/target_saturation_fraction', float(rate), self.frame)
            self.writter.add_scalar('twohot/absolute_raw_return_max', float(raw.abs().max()), self.frame)
        return super().train_net()


class AblationAgent(a2c_continuous.A2CAgent):
    def __init__(self, base_name, params):
        self.variant = params['config']['marker_variant']
        factory = ProjectedCentralValue if self.variant == 'simbav2' else DistributionalCentralValue
        # The native constructor has no central-value factory hook. Scope this
        # replacement to construction in this opt-in process and restore it even
        # on exceptions; native source and other processes remain unchanged.
        native = central_value.CentralValueTrain
        central_value.CentralValueTrain = factory
        try:
            super().__init__(base_name, params)
        finally:
            central_value.CentralValueTrain = native
        assert not self.is_rnn and self.has_central_value
        if self.variant == 'simbav2':
            project_weights(self.model)
            project_weights(self.central_value_net.model)

    def prepare_dataset(self, batch_dict, train_value_mean_std=True):
        if self.variant.startswith('twohot'):
            # Preserve actual GAE returns BEFORE native running-value
            # normalization/clipping. Actor auxiliary value loss keeps its
            # original normalized targets; categorical critic gets raw ones.
            self.central_value_net.pending_raw_returns = batch_dict['returns'].detach().clone()
        super().prepare_dataset(batch_dict, train_value_mean_std)

    def trancate_gradients_and_step(self):
        grads = super().trancate_gradients_and_step()
        if self.variant == 'simbav2':
            project_weights(self.model)
        return grads
