"""Numerical and integration-boundary checks for the two independent ablations."""
import unittest,copy
import isaacgym
import torch
from torch import nn
from .simbav2 import Backbone,HyperDense,project_weights,SimbaBuilder
from .twohot import TwoHot,symlog,symexp,TwoHotBuilder,TwoHotModel
from .agents import AblationAgent
from rl_games.algos_torch import model_builder
from rl_games.common.datasets import PPODataset
from rl_games.algos_torch.running_mean_std import RunningMeanStd


def spec():
    return dict(name='actor_critic',separate=False,mlp=dict(units=[32,32],activation='elu',d2rl=False,
        initializer=dict(name='default'),regularizer=dict(name='None')),
        space=dict(continuous=dict(mu_activation='None',sigma_activation='None',mu_init=dict(name='default'),
            sigma_init=dict(name='const_initializer',val=0),fixed_sigma='coef_cond')))


class Tests(unittest.TestCase):
    def test_symlog_roundtrip_signed(self):
        x=torch.tensor([-1e6,-10.,-.1,0.,.1,10.,1e6])
        torch.testing.assert_close(symexp(symlog(x)),x,rtol=2e-6,atol=1e-6)

    def test_twohot_mass_and_interpolation(self):
        codec=TwoHot()
        z=torch.tensor([-20.,-3.24,-.071,0.,.071,3.24,20.])
        target=codec.encode(symexp(z))
        torch.testing.assert_close(target.sum(-1),torch.ones(len(z)))
        self.assertTrue(bool(((target>0).sum(-1)<=2).all()))
        torch.testing.assert_close((target*codec.support).sum(-1),z,atol=3e-6,rtol=1e-5)
        self.assertTrue(bool(torch.isfinite(codec.encode(torch.tensor([-1e30,1e30]))).all()))

    def test_twohot_decode_and_gradient(self):
        codec=TwoHot();logits=nn.Parameter(torch.zeros(3,255))
        optimizer=torch.optim.Adam([logits],lr=.1)
        targets=torch.tensor([-10.,0.,10.])
        start=float(codec.loss(logits,targets).mean())
        for _ in range(30):
            optimizer.zero_grad();loss=codec.loss(logits,targets).mean();loss.backward();optimizer.step()
        self.assertLess(float(loss),start)
        decoded=codec.decode(logits).flatten()
        self.assertLess(float(decoded[0]),0);self.assertGreater(float(decoded[-1]),0)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_simba_hypersphere_and_projection(self):
        torch.manual_seed(42)
        net=Backbone(9,32,2)
        x=torch.cat([torch.zeros(1,9),torch.randn(3,9)],0)
        y=net(x)
        torch.testing.assert_close(y.norm(dim=-1),torch.ones(4),atol=1e-6,rtol=1e-5)
        opt=torch.optim.Adam(net.parameters(),lr=.01)
        opt.zero_grad();(y*torch.randn_like(y)).sum().backward();opt.step();project_weights(net)
        for m in net.modules():
            if isinstance(m,HyperDense):
                self.assertIsNone(m.bias)
                torch.testing.assert_close(m.weight.norm(dim=1),torch.ones(len(m.weight)),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(net(x).norm(dim=-1),torch.ones(4),atol=1e-6,rtol=1e-5)

    def test_native_condition_and_sigma_preserved(self):
        model_builder.register_network('marker_simbav2',SimbaBuilder)
        p=spec();p['name']='marker_simbav2'
        model=model_builder.ModelBuilder().load(dict(model=dict(name='continuous_a2c_logstd'),network=p)).build(
            dict(actions_num=3,input_shape=(10,),value_size=1,num_seqs=1,
                 normalize_input=True,normalize_value=True,type='extra_param',coef_ids=torch.tensor([50.,0.]),coef_id_idx=9))
        self.assertFalse(model.is_rnn())
        self.assertEqual(tuple(model.a2c_network.sigma.shape),(2,3))
        obs=torch.cat([torch.randn(4,9),torch.tensor([[50.],[0.],[50.],[0.]])],1)
        model.eval();result=model(dict(obs=obs,is_train=False))
        self.assertEqual(tuple(result['mus'].shape),(4,3))
        self.assertTrue(torch.isfinite(result['mus']).all())
        snapshot=copy.deepcopy(model.state_dict());model.load_state_dict(snapshot,strict=True)

    def test_raw_returns_survive_native_normalization(self):
        # Exercise inherited PPO dataset creation with extreme raw returns.
        agent=object.__new__(AblationAgent)
        agent.variant='twohot';agent.normalize_value=True;agent.normalize_advantage=False;agent.is_rnn=False
        agent.value_mean_std=RunningMeanStd((1,))
        agent.dataset=PPODataset(4,2,False,False,'cpu',16)
        agent.has_central_value=True
        class Sink:
            def update_dataset(self,batch):
                self.batch=batch;self.raw=self.pending_raw_returns
        agent.central_value_net=Sink()
        raw=torch.tensor([[0.],[100.],[1000.],[1e6]])
        batch=dict(obses=torch.zeros(4,9),states=torch.zeros(4,11),returns=raw,
            values=torch.zeros(4,1),dones=torch.zeros(4),actions=torch.zeros(4,3),
            neglogpacs=torch.zeros(4),mus=torch.zeros(4,3),sigmas=torch.ones(4,3))
        agent.prepare_dataset(batch)
        torch.testing.assert_close(agent.central_value_net.raw,raw)
        self.assertFalse(torch.equal(agent.central_value_net.batch['returns'],raw))
        torch.testing.assert_close(batch['returns'],raw)

    def test_twohot_native_model_units_and_serialization(self):
        model_builder.register_network('marker_twohot',TwoHotBuilder)
        model_builder.register_model('marker_twohot_value',TwoHotModel)
        p=spec();p.pop('space');p['name']='marker_twohot';p['central_value']=True
        m=model_builder.ModelBuilder().load(dict(model=dict(name='marker_twohot_value'),network=p)).build(
            dict(actions_num=3,input_shape=(12,),value_size=1,num_seqs=1,
                 normalize_input=True,normalize_value=True,type='extra_param',coef_ids=torch.tensor([50.,0.]),coef_id_idx=11))
        m.eval()
        with torch.no_grad():
            m.value_mean_std.running_mean.fill_(12345.)
            m.value_mean_std.running_var.fill_(100.)
            m.a2c_network.value.bias.fill_(-100.)
            m.a2c_network.value.bias[140]=0.
        obs=torch.cat([torch.randn(4,11),torch.zeros(4,1)],1)
        out=m(dict(obs=obs,is_train=False))
        torch.testing.assert_close(out['values'],m.codec.decode(out['logits']))
        self.assertLess(float(out['values'].max()),100.) # no accidental RMS denormalization
        state=copy.deepcopy(m.state_dict());m.load_state_dict(state,strict=True)


if __name__=='__main__':unittest.main()
