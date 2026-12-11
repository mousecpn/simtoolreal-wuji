"""Numerical and integration-boundary checks for the two independent ablations."""
import unittest,copy
from unittest import mock
import isaacgym
import torch
from torch import nn
from .simbav2 import Backbone,HyperDense,project_weights,SimbaBuilder
from .twohot import TwoHot,symlog,symexp,TwoHotBuilder,TwoHotModel,TwoHotModel10
from .agents import AblationAgent
from .mixed_reset import LiftedStateRingBuffer, SimToolRealMixedReset
from .fasttd3 import (
    EmpiricalNormalizer,
    FastTD3Actor,
    FastTD3Critic,
    FastTD3ReplayBuffer,
    project_c51_distribution,
)
from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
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


    def test_lifted_state_ring_buffer_wraparound_and_sampling(self):
        buf=LiftedStateRingBuffer(capacity=4,num_dofs=3,device='cpu',min_size_to_sample=3)
        self.assertFalse(buf.can_sample())
        def make(vals):
            n=len(vals);v=torch.tensor(vals,dtype=torch.float32)
            return v[:,None].repeat(1,3),v[:,None].repeat(1,3)+10.,v[:,None].repeat(1,7)+20.,v[:,None]+0.38
        buf.add(*make([1.,2.]))
        self.assertFalse(buf.can_sample());self.assertEqual(buf.size,2);self.assertEqual(buf.write_idx,2)
        buf.add(*make([3.,4.]))
        self.assertTrue(buf.can_sample());self.assertEqual(buf.size,4);self.assertEqual(buf.write_idx,0)
        buf.add(*make([5.,6.]))
        self.assertEqual((buf.size,buf.write_idx,buf.total_added),(4,2,6))
        torch.testing.assert_close(buf.dof_pos[:,0],torch.tensor([5.,6.,3.,4.]))
        buf.add(*make([7.,8.,9.,10.,11.,12.]))
        self.assertEqual((buf.size,buf.write_idx,buf.total_added),(4,0,12))
        torch.testing.assert_close(buf.dof_pos[:,0],torch.tensor([9.,10.,11.,12.]))
        dp,pt,op,tz=buf.sample(5)
        self.assertEqual((dp.shape,pt.shape,op.shape,tz.shape),((5,3),(5,3),(5,7),(5,1)))
        self.assertTrue(bool(((dp[:,0]>=9.)&(dp[:,0]<=12.)).all()))

    def test_mixed_reset_enrollment_and_inhand_reset(self):
        env=object.__new__(SimToolRealMixedReset)
        env.device=torch.device('cpu');env.num_environments=4;env.num_hand_arm_dofs=3
        env.cfg={'env':{'tableObjectZOffset':0.25}}
        env.lifting_bonus_threshold=0.15
        env.mixed_reset_prob=1.0;env.mixed_reset_buffer_capacity=16;env.mixed_reset_min_buffer_size=1
        env.mixed_reset_min_stable_steps=2;env.mixed_reset_max_lin_vel=0.25;env.mixed_reset_max_ang_vel=2.0
        env.mixed_reset_max_fingertip_dist=0.10;env.mixed_reset_min_close_fingertips=2;env.mixed_reset_max_add_per_step=128
        env.mixed_reset_buffer=LiftedStateRingBuffer(16,3,env.device,1)
        env.stable_lift_steps=torch.zeros(4,dtype=torch.long)
        env.episode_from_inhand=torch.tensor([False,True,False,False])
        env.prev_ep_from_inhand=torch.zeros(4,dtype=torch.bool)
        env.prev_ep_return=torch.zeros(4);env.cur_ep_return=torch.tensor([12.5,0.,0.,0.])
        env.has_finished_ep=torch.zeros(4,dtype=torch.bool)
        env.prev_episode_successes=torch.zeros(4)
        env.arm_hand_dof_lower_limits=torch.tensor([-1.,-1.,-1.])
        env.arm_hand_dof_upper_limits=torch.tensor([1.,1.,1.])
        env.table_init_state=torch.zeros(4,13);env.table_init_state[:,2]=0.38
        env.object_init_state=torch.zeros(4,13);env.object_init_state[:,2]=0.63
        env.goal_states=torch.zeros(4,7);env.goal_states[:,2]=0.70
        env.root_state_tensor=torch.zeros(12,13)
        env.object_indices=torch.tensor([0,1,2,3])
        env.table_indices=torch.tensor([4,5,6,7])
        env.goal_object_indices=torch.tensor([8,9,10,11])
        env.robot_indices=torch.tensor([0,1,2,3],dtype=torch.int32)
        env.arm_hand_dof_pos=torch.tensor([[0.4,-0.3,1.5],[0.1,0.1,0.1],[0.2,0.2,0.2],[0.3,0.3,0.3]])
        env.arm_hand_dof_vel=torch.ones(4,3)
        env.prev_targets=torch.tensor([[0.5,-0.2,0.8],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]])
        env.cur_targets=torch.zeros(4,3)
        env.lifted_object=torch.ones(4,dtype=torch.bool)
        env.reset_buf=torch.zeros(4,dtype=torch.long)
        env.rew_buf=torch.ones(4)
        env.extras={}
        env.object_pos=torch.zeros(4,3);env.object_pos[:,2]=0.80
        env.object_linvel=torch.zeros(4,3);env.object_linvel[2,0]=0.5 # env 2 too fast
        env.object_angvel=torch.zeros(4,3)
        env.curr_fingertip_distances=torch.full((4,5),0.05)
        env.curr_fingertip_distances[3,1:]=0.25 # env 3 only 1 close fingertip
        env.root_state_tensor[env.object_indices,2]=0.80
        env.root_state_tensor[env.object_indices,6]=1.0
        env.table_init_state[0,2]=0.39
        env.sim=object();env.gym=mock.MagicMock()
        env._mixed_reset_ready=True

        def fake_post(self_arg): pass
        def fake_reset(self_arg,env_ids,**kw):
            self_arg.lifted_object[env_ids]=False
            self_arg.arm_hand_dof_pos[env_ids]=0.
            self_arg.prev_targets[env_ids]=0.
            self_arg.cur_targets[env_ids]=0.
            self_arg.table_init_state[env_ids,2]=0.38
            self_arg.object_init_state[env_ids,2]=0.63
            self_arg.goal_states[env_ids,2]=0.65
        def fake_clip(self_arg,env_ids):
            floor=self_arg.object_init_state[env_ids,2]-0.05+self_arg.lifting_bonus_threshold
            self_arg.goal_states[env_ids,2]=torch.maximum(self_arg.goal_states[env_ids,2],floor)

        with mock.patch.object(SimToolReal,'post_physics_step',fake_post), \
             mock.patch.object(SimToolReal,'reset_idx',fake_reset), \
             mock.patch.object(SimToolReal,'_clip_goal_z',fake_clip):
            env.post_physics_step()
            self.assertEqual(env.mixed_reset_buffer.size,0)
            self.assertEqual(env.stable_lift_steps.tolist(),[1,0,0,0])
            env.post_physics_step()
            self.assertEqual(env.mixed_reset_buffer.size,1) # only env 0 enrolled
            self.assertEqual(env.stable_lift_steps.tolist(),[2,0,0,0])
            env.post_physics_step()
            self.assertEqual(env.mixed_reset_buffer.size,1) # enrolled once at min_stable_steps

            env.reset_idx(torch.tensor([0]))
            self.assertTrue(bool(env.episode_from_inhand[0]))
            self.assertTrue(bool(env.lifted_object[0]))
            self.assertEqual(float(env.prev_ep_return[0]),15.5) # 12.5 + 3 steps * 1.0
            self.assertEqual(float(env.cur_ep_return[0]),0.0)
            torch.testing.assert_close(env.arm_hand_dof_pos[0],torch.tensor([0.4,-0.3,1.0]))
            torch.testing.assert_close(env.prev_targets[0],torch.tensor([0.5,-0.2,0.8]))
            torch.testing.assert_close(env.cur_targets[0],torch.tensor([0.5,-0.2,0.8]))
            torch.testing.assert_close(env.arm_hand_dof_vel[0],torch.zeros(3))
            torch.testing.assert_close(env.root_state_tensor[env.object_indices[0],7:13],torch.zeros(6))
            self.assertAlmostEqual(float(env.table_init_state[0,2]),0.39,places=5)
            self.assertAlmostEqual(float(env.object_init_state[0,2]),0.64,places=5)
            self.assertGreaterEqual(float(env.goal_states[0,2]),0.64-0.05+0.15-1e-6)
            env.gym.set_dof_position_target_tensor_indexed.assert_called_once()


    def test_twohot_10_support_and_model(self):
        codec=TwoHot(bins=255,low=-10.,high=10.)
        self.assertEqual((float(codec.support[0]),float(codec.support[-1])),(-10.,10.))
        z=torch.tensor([-10.,-3.4,-0.05,0.,0.05,3.4,10.])
        target=codec.encode(symexp(z))
        torch.testing.assert_close(target.sum(-1),torch.ones(len(z)))
        self.assertTrue(bool(((target>0).sum(-1)<=2).all()))
        torch.testing.assert_close((target*codec.support).sum(-1),z,atol=3e-6,rtol=1e-5)
        self.assertTrue(bool(torch.isfinite(codec.encode(torch.tensor([-1e30,1e30]))).all()))

        model_builder.register_network('marker_twohot',TwoHotBuilder)
        model_builder.register_model('marker_twohot_value_10',TwoHotModel10)
        p=spec();p.pop('space');p['name']='marker_twohot';p['central_value']=True
        m=model_builder.ModelBuilder().load(dict(model=dict(name='marker_twohot_value_10'),network=p)).build(
            dict(actions_num=3,input_shape=(12,),value_size=1,num_seqs=1,
                 normalize_input=True,normalize_value=True,type='extra_param',coef_ids=torch.tensor([50.,0.]),coef_id_idx=11))
        self.assertEqual((float(m.codec.support[0]),float(m.codec.support[-1])),(-10.,10.))
        m.eval()
        obs=torch.cat([torch.randn(4,11),torch.zeros(4,1)],1)
        out=m(dict(obs=obs,is_train=False))
        self.assertTrue(torch.isfinite(out['values']).all())
        torch.testing.assert_close(out['values'],m.codec.decode(out['logits']))
        state=copy.deepcopy(m.state_dict());m.load_state_dict(state,strict=True)

    def test_fasttd3_c51_projection_and_bounds(self):
        support=torch.linspace(-10.,150.,101)
        next_probs=torch.zeros(3,101)
        next_probs[0,50]=1.0
        next_probs[1,20]=0.4;next_probs[1,60]=0.6
        next_probs[2,100]=1.0
        rewards=torch.tensor([5.0,-2.0,100.0])
        terminated=torch.tensor([0.0,1.0,0.0])
        target_probs,sat=project_c51_distribution(next_probs,rewards,terminated,0.99,support,-10.,150.)
        torch.testing.assert_close(target_probs.sum(-1),torch.ones(3),atol=1e-5,rtol=1e-5)
        self.assertTrue(bool((target_probs>=0).all()))
        self.assertGreater(float(sat),0.0)
        # Non-saturated row 0 and terminated row 1 should match exact Bellman mean
        exp=(target_probs*support).sum(-1)
        raw_exp=rewards+(1.0-terminated)*0.99*(next_probs*support).sum(-1)
        torch.testing.assert_close(exp[:2],raw_exp[:2],atol=1e-4,rtol=1e-4)
        self.assertAlmostEqual(float(exp[2]),150.0,places=4)
        # Edge case l == u (exact atom hit)
        exact_probs=torch.zeros(1,101);exact_probs[0,0]=1.0
        tp_exact,sat_exact=project_c51_distribution(exact_probs,torch.tensor([-10.0]),torch.tensor([1.0]),0.99,support,-10.,150.)
        torch.testing.assert_close(tp_exact,exact_probs)
        self.assertEqual(float(sat_exact),0.0)

    def test_fasttd3_replay_buffer_and_models(self):
        buf=FastTD3ReplayBuffer(capacity=4,obs_dim=5,state_dim=7,act_dim=3,device='cpu')
        def make_batch(vals):
            n=len(vals);v=torch.tensor(vals,dtype=torch.float32)
            return (v[:,None].repeat(1,5),v[:,None].repeat(1,5)+1.,v[:,None].repeat(1,7)+2.,
                    v[:,None].repeat(1,7)+3.,torch.tanh(v[:,None].repeat(1,3)*0.1),v,torch.zeros(n))
        buf.add(*make_batch([1.,2.,3.]))
        self.assertEqual((buf.size,buf.write_idx,buf.total_added),(3,3,3))
        buf.add(*make_batch([4.,5.]))
        self.assertEqual((buf.size,buf.write_idx,buf.total_added),(4,1,5))
        torch.testing.assert_close(buf.rewards,torch.tensor([5.,2.,3.,4.]))
        buf.add(*make_batch([6.,7.,8.,9.,10.]))
        self.assertEqual((buf.size,buf.write_idx,buf.total_added),(4,0,10))
        torch.testing.assert_close(buf.rewards,torch.tensor([7.,8.,9.,10.]))
        sample=buf.sample(6)
        self.assertEqual(sample['obs'].shape,(6,5))
        self.assertEqual(sample['states'].shape,(6,7))
        self.assertEqual(sample['actions'].shape,(6,3))

        norm=EmpiricalNormalizer((5,),clip=5.0)
        x=torch.randn(16,5)*3.0+10.0
        out_n=norm(x,update=True)
        self.assertTrue(bool((out_n.abs()<=5.0+1e-6).all()))
        self.assertTrue(torch.isfinite(out_n).all())

        actor=FastTD3Actor(5,3,hidden_dims=(32,32))
        critic=FastTD3Critic(7,3,num_atoms=101,v_min=-10.,v_max=150.)
        act=actor(out_n)
        self.assertEqual(act.shape,(16,3))
        self.assertTrue(bool((act.abs()<=1.0+1e-6).all()))
        q1_l,q2_l=critic(torch.randn(16,7),act.detach())
        q1_v,q2_v=critic.q_values(torch.randn(16,7),act)
        self.assertEqual((q1_l.shape,q2_l.shape,q1_v.shape,q2_v.shape),((16,101),(16,101),(16,1),(16,1)))
        loss=q1_l.square().mean()+q2_l.square().mean()-0.5*(q1_v+q2_v).mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in actor.parameters() if param.grad is not None))
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in critic.parameters() if param.grad is not None))
        actor_sd=copy.deepcopy(actor.state_dict());actor.load_state_dict(actor_sd,strict=True)
        critic_sd=copy.deepcopy(critic.state_dict());critic.load_state_dict(critic_sd,strict=True)

if __name__=='__main__':unittest.main()
