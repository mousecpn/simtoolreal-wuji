"""Numerical and integration-boundary checks for the two independent ablations."""
import unittest,copy
from unittest import mock
import isaacgym
import torch
from torch import nn
from .simbav2 import Backbone,HyperDense,project_weights,SimbaBuilder
from .twohot import TwoHot,symlog,symexp,TwoHotBuilder,TwoHotModel,TwoHotModel10
from .agents import AblationAgent
from .cpo import CPOAgent, CPOCentralValue, actor_loss_cpo
from .mixed_reset import LiftedStateRingBuffer, SimToolRealMixedReset
from .flashsac import FlashSACActor, FlashSACCritic, InvertedResidualBlock, RMSNorm
from pathlib import Path
from .kinematics import (
    LeftSharpaKukaFK,
    quat_xyzw_to_rotmat,
    rotmat_delta_to_angvel,
    rotmat_geodesic_deg,
    rotmat_to_quat_xyzw,
    rotvec_to_rotmat,
)
from .world_model import (
    PhysicsWorldModel,
    WorldModelTrainer,
    build_obs_and_state,
    compute_cur_targets,
    reconstruct_step_reward,
    reconstruct_surrogate_reward,
)
from .train import (
    BPTT_VARIANTS,
    CPO_VARIANTS,
    FASTTD3_VARIANTS,
    HORIZON_GAMMA_VARIANTS,
    WORLD_MODEL_VARIANTS,
    MIXED_RESET_VARIANTS,
    RELAXED_PPO_VARIANTS,
    TWOHOT_VARIANTS,
    VARIANTS,
)
from .fasttd3 import (
    EmpiricalNormalizer,
    FastTD3Actor,
    FastTD3Critic,
    FastTD3ReplayBuffer,
    NStepAccumulator,
    symexp as ft_symexp,
    twohot_symlog_encode,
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

    def test_fasttd3_symlog_twohot_and_zero_init(self):
        critic=FastTD3Critic(7,3,num_atoms=101,v_min=-10.,v_max=10.)
        actor=FastTD3Actor(5,3,hidden_dims=(32,32))
        with torch.no_grad():
            q1,q2=critic.q_values(torch.randn(16,7),torch.randn(16,3))
            torch.testing.assert_close(q1,torch.zeros(16,1),atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(q2,torch.zeros(16,1),atol=1e-6,rtol=1e-6)
            acts,pre=actor.forward_with_pre_tanh(torch.randn(16,5))
            self.assertLess(float(acts.abs().max()),0.05)
            self.assertLess(float(pre.abs().max()),0.05)

        targets=torch.tensor([0.0,1.5,-3.2,100.0,-100.0])
        probs,sat=twohot_symlog_encode(targets,critic.support)
        torch.testing.assert_close(probs.sum(-1),torch.ones(len(targets)),atol=1e-5,rtol=1e-5)
        self.assertEqual(float(sat),0.0)
        decoded=ft_symexp((probs*critic.support).sum(-1))
        z_rec=(probs*critic.support).sum(-1)
        torch.testing.assert_close(ft_symexp(z_rec),targets,atol=2e-2,rtol=2e-2)

    def test_fasttd3_nstep_and_replay_buffer(self):
        gamma=0.99
        acc=NStepAccumulator(n_step=3,num_envs=2,obs_dim=2,state_dim=2,act_dim=1,gamma=gamma,device='cpu')
        # Step 0: both envs active
        o0=torch.tensor([[1.,1.],[10.,10.]]);s0=o0.clone();a0=torch.tensor([[0.1],[0.2]]);r0=torch.tensor([1.0,2.0])
        no0=torch.tensor([[2.,2.],[11.,11.]]);ns0=no0.clone()
        self.assertIsNone(acc.step(o0,s0,a0,r0,no0,ns0,torch.tensor([False,False]),torch.tensor([0.,0.]),torch.tensor([False,False])))
        # Step 1: env 1 terminates (done=True, terminated=1.0), env 0 continues
        o1=no0;s1=ns0;a1=torch.tensor([[0.3],[0.4]]);r1=torch.tensor([3.0,4.0])
        no1=torch.tensor([[3.,3.],[99.,99.]]);ns1=no1.clone()
        em1=acc.step(o1,s1,a1,r1,no1,ns1,torch.tensor([False,True]),torch.tensor([0.,1.]),torch.tensor([False,False]))
        self.assertIsNotNone(em1)
        eo,eno,es,ens,ea,er,et,ed=em1
        self.assertEqual(eo.shape[0],2) # env 1 flushed 2 entries (j=0 and j=1)
        torch.testing.assert_close(er,torch.tensor([2.0+gamma*4.0,4.0]))
        torch.testing.assert_close(ed,torch.tensor([gamma**2,gamma**1]))
        torch.testing.assert_close(et,torch.tensor([1.0,1.0]))
        # Step 2: env 1 has prev_done=True (teleport frame skipped!), env 0 continues -> hits n_step=3
        o2=no1;s2=ns1;a2=torch.tensor([[0.5],[0.6]]);r2=torch.tensor([5.0,100.0])
        no2=torch.tensor([[4.,4.],[12.,12.]]);ns2=no2.clone()
        em2=acc.step(o2,s2,a2,r2,no2,ns2,torch.tensor([False,False]),torch.tensor([0.,0.]),torch.tensor([False,True]))
        self.assertIsNotNone(em2)
        eo2,eno2,_,_,_,er2,et2,ed2=em2
        self.assertEqual(eo2.shape[0],1) # only env 0 emitted
        torch.testing.assert_close(eo2[0],torch.tensor([1.,1.]))
        torch.testing.assert_close(eno2[0],torch.tensor([4.,4.]))
        torch.testing.assert_close(er2[0],torch.tensor(1.0+gamma*3.0+(gamma**2)*5.0))
        self.assertEqual(float(et2[0]),0.0)
        torch.testing.assert_close(ed2[0],torch.tensor(gamma**3))

        buf=FastTD3ReplayBuffer(capacity=4,obs_dim=5,state_dim=7,act_dim=3,device='cpu')
        def make_batch(vals):
            n=len(vals);v=torch.tensor(vals,dtype=torch.float32)
            return (v[:,None].repeat(1,5),v[:,None].repeat(1,5)+1.,v[:,None].repeat(1,7)+2.,
                    v[:,None].repeat(1,7)+3.,torch.tanh(v[:,None].repeat(1,3)*0.1),v,torch.zeros(n),torch.full((n,),gamma**3))
        buf.add(*make_batch([1.,2.,3.]))
        buf.add(*make_batch([4.,5.]))
        self.assertEqual((buf.size,buf.write_idx,buf.total_added),(4,1,5))
        sample=buf.sample(6)
        self.assertEqual(sample['discounts'].shape,(6,))

        norm=EmpiricalNormalizer((5,),clip=5.0)
        out_n=norm(torch.randn(16,5)*3.0+10.0,update=True)
        actor=FastTD3Actor(5,3,hidden_dims=(32,32))
        critic=FastTD3Critic(7,3,num_atoms=101,v_min=-10.,v_max=10.)
        act,pre=actor.forward_with_pre_tanh(out_n)
        q1_l,q2_l=critic(torch.randn(16,7),act.detach())
        q1_v,q2_v=critic.q_values(torch.randn(16,7),act)
        loss=q1_l.square().mean()+q2_l.square().mean()-0.5*(q1_v+q2_v).mean()+1e-3*pre.square().mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in actor.parameters() if param.grad is not None))
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in critic.parameters() if param.grad is not None))


    def test_cpo_actor_loss_masks_sign_and_overflow(self):
        n = 8
        old_neglogp = torch.zeros(n)
        cur_neglogp = nn.Parameter(torch.full((n,), 2.0))
        adv = torch.tensor([1.0, -1.0, 100.0, 0.5, 1.0, 1.0, 1.0, 1.0])
        leader_on = torch.tensor([True, False, False, False, False, False, False, False])
        off_pol = torch.tensor([False, True, False, False, False, False, False, False])
        awac = torch.tensor([False, False, True, True, False, False, False, False])
        foll_on = torch.tensor([False, False, False, False, True, True, False, False])
        # last 2 rows all False -> zero loss and zero grad
        with torch.cuda.amp.autocast(enabled=False):
            loss, info = actor_loss_cpo(
                old_neglogp,
                cur_neglogp,
                adv,
                True,
                0.1,
                off_pol,
                awac,
                leader_on,
                foll_on,
                lambda_awac=0.2,
                lambda_ppo=0.0,
                awac_max=100.0,
                awac_alpha=1.0,
                awac_beta=0.001,
                awac_gamma=1.0,
                enable_w=False,
            )
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(float(loss[6]), 0.0)
        self.assertEqual(float(loss[7]), 0.0)
        # On awac rows: minimizing loss reduces action_neglogp (= maximizes log pi)
        # Row 2 has adv=100.0 -> exp(500) clamped to awac_max=100.0 -> grad = 0.001 * 100.0 = 0.1
        loss.sum().backward()
        self.assertAlmostEqual(float(cur_neglogp.grad[2]), 0.1, places=5)
        self.assertGreater(float(cur_neglogp.grad[3]), 0.0)
        self.assertEqual(float(cur_neglogp.grad[6]), 0.0)
        self.assertEqual(float(cur_neglogp.grad[7]), 0.0)
        self.assertAlmostEqual(float(info["awac_clipped_frac"]), 0.5, places=5)

    def test_cpo_augment_batch_asymmetric_states_and_masks(self):
        agent = object.__new__(CPOAgent)
        agent.num_actors = 6
        agent.intr_coef_block_size = 2
        agent.horizon_length = 2
        agent.gamma = 0.99
        agent.config = {"off_policy_ratio": 1.0}
        agent.multi_gpu = False
        agent.intr_reward_coef_embd = torch.tensor(
            [[50.0], [50.0], [25.0], [25.0], [0.0], [0.0]], dtype=torch.float32
        )
        agent.intr_reward_coef = torch.tensor([0.1, 0.1, 0.05, 0.05, 0.0, 0.0], dtype=torch.float32)

        # orig_len = 6 * 2 = 12 rows (block_len = 2 * 2 = 4)
        obs_body = torch.arange(12 * 3, dtype=torch.float32).reshape(12, 3)
        state_body = torch.arange(12 * 4, dtype=torch.float32).reshape(12, 4) + 100.0
        emb_flat = agent.intr_reward_coef_embd.repeat_interleave(2, dim=0)
        batch_dict = {
            "obses": torch.cat([obs_body, emb_flat], dim=-1),
            "states": torch.cat([state_body, emb_flat], dim=-1),
            "actions": torch.arange(12 * 2, dtype=torch.float32).reshape(12, 2),
            "neglogpacs": torch.arange(12, dtype=torch.float32),
            "dones": torch.zeros(12),
            "mus": torch.zeros(12, 2),
            "sigmas": torch.ones(12, 2),
            "values": torch.zeros(12, 1),
            "returns": torch.ones(12, 1),
            "played_frames": 12,
            "step_time": 0.1,
        }
        extras = {
            "rewards": torch.arange(2 * 6, dtype=torch.float32).reshape(2, 6, 1),
            "obs": batch_dict["obses"].reshape(6, 2, 4).transpose(0, 1).clone(),
            "states": batch_dict["states"].reshape(6, 2, 5).transpose(0, 1).clone(),
            "last_obs": {
                "obs": torch.cat([torch.arange(6 * 3, dtype=torch.float32).reshape(6, 3), agent.intr_reward_coef_embd], dim=-1),
                "states": torch.cat([torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4) + 50.0, agent.intr_reward_coef_embd], dim=-1),
            },
            "dones": torch.zeros(2, 6),
            "last_dones": torch.zeros(6),
            "mb_intr_rewards": None,
        }
        extras_obs_before = extras["obs"].clone()
        extras_states_before = extras["states"].clone()
        agent.get_values = lambda inp, rnn_states=None: torch.ones(len(inp["obs"]), 1)

        out = agent.augment_batch_for_mixed_expl(batch_dict, extras, repeat_idxs=[0, 0, 1])
        # Copy 0: 12 rows (8 follower_on + 4 leader_on)
        # Copy 1: 8 awac rows (first 2 blocks = 8 rows)
        # Copy 2: 4 off_policy rows (block 0 of roll 1 -> leader evaluates follower 0)
        self.assertEqual(len(out["obses"]), 24)
        self.assertEqual(len(out["states"]), 24)
        m_f = out["follower_online_mask"]
        m_l = out["leader_online_mask"]
        m_a = out["awac_mask"]
        m_o = out["off_policy_mask"]
        self.assertTrue(bool(((m_f.int() + m_l.int() + m_a.int() + m_o.int()) == 1).all()))
        self.assertEqual((int(m_f.sum()), int(m_l.sum()), int(m_a.sum()), int(m_o.sum())), (8, 4, 8, 4))
        # On awac_mask, body comes from leader (rows 8:12), embd comes from followers (50, 25)
        leader_obs_body = obs_body[8:12].repeat(2, 1)
        leader_state_body = state_body[8:12].repeat(2, 1)
        torch.testing.assert_close(out["obses"][m_a, :-1], leader_obs_body)
        torch.testing.assert_close(out["states"][m_a, :-1], leader_state_body)
        torch.testing.assert_close(out["obses"][m_a, -1], torch.tensor([50., 50., 50., 50., 25., 25., 25., 25.]))
        torch.testing.assert_close(out["states"][m_a, -1], torch.tensor([50., 50., 50., 50., 25., 25., 25., 25.]))
        # On off_policy_mask, embd must be leader (0.0)
        torch.testing.assert_close(out["obses"][m_o, -1], torch.zeros(4))
        torch.testing.assert_close(out["states"][m_o, -1], torch.zeros(4))
        # Extras must not be mutated
        torch.testing.assert_close(extras["obs"], extras_obs_before)
        torch.testing.assert_close(extras["states"], extras_states_before)

    def test_cpo_central_value_masks_out_awac(self):
        cv = object.__new__(CPOCentralValue)
        nn.Module.__init__(cv)
        cv.multi_gpu = False
        cv.seq_length = 1
        cv.e_clip = 0.2
        cv.clip_value = False
        cv.truncate_grads = False
        cv.grad_norm = 1.0
        lin = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(lin.weight)

        class DummyModel(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer
            def forward(self, d):
                return {"values": self.layer(d["obs"])}

        cv.model = DummyModel(lin)
        cv.optimizer = torch.optim.SGD(cv.model.parameters(), lr=0.1)
        cv._preproc_obs = lambda x: x
        # Only rows 2, 3 are masked out (critic_mask=False); they carry huge returns
        batch = {
            "obs": torch.ones(4, 4),
            "old_values": torch.zeros(4, 1),
            "returns": torch.tensor([[0.0], [0.0], [1e4], [1e4]]),
            "actions": torch.zeros(4, 2),
            "dones": torch.zeros(4),
            "critic_mask": torch.tensor([True, True, False, False]),
        }
        loss = cv.calc_gradients(batch)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        torch.testing.assert_close(lin.weight, torch.zeros_like(lin.weight))

    def test_flashsac_modules_zero_init_cbvp_and_logprob(self):
        torch.manual_seed(0)
        norm = RMSNorm(16)
        x = torch.randn(8, 16) * 5.0
        y = norm(x)
        self.assertEqual(y.shape, (8, 16))
        self.assertTrue(torch.isfinite(y).all())

        blk = InvertedResidualBlock(16, expansion=2)
        h = blk(torch.randn(12, 16))
        self.assertEqual(h.shape, (12, 16))
        self.assertTrue(torch.isfinite(h).all())

        actor = FlashSACActor(obs_dim=10, act_dim=4, hidden_dim=32, num_blocks=2, expansion=2)
        critic = FlashSACCritic(state_dim=14, act_dim=4, num_atoms=101, v_min=-10.0, v_max=10.0, hidden_dim=32, num_blocks=2, expansion=2)
        actor.eval()
        critic.eval()
        with torch.no_grad():
            q1, q2 = critic.q_values(torch.randn(16, 14), torch.randn(16, 4))
            torch.testing.assert_close(q1, torch.zeros(16, 1), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(q2, torch.zeros(16, 1), atol=1e-6, rtol=1e-6)
            act, logp, mean = actor.sample_and_log_prob(torch.randn(16, 10), deterministic=True)
            self.assertEqual(act.shape, (16, 4))
            self.assertEqual(logp.shape, (16, 1))
            self.assertTrue(bool((act.abs() <= 1.0).all()))
            self.assertTrue(torch.isfinite(logp).all())
            self.assertLess(float(act.abs().max()), 0.05)

        # Verify extreme pre-tanh mean values remain finite in log_prob and CBVP backward passes
        actor.train()
        critic.train()
        obs_b = torch.randn(32, 10) * 100.0
        st_b = torch.randn(32, 14)
        nst_b = torch.randn(32, 14)
        a_b, lp_b, pre_b = actor.sample_and_log_prob(obs_b, deterministic=False)
        self.assertTrue(torch.isfinite(lp_b).all())
        states_cb = torch.cat([st_b, nst_b], dim=0)
        acts_cb = torch.cat([a_b.detach(), a_b.detach()], dim=0)
        l1_cb, l2_cb = critic(states_cb, acts_cb)
        targets = torch.linspace(-50.0, 50.0, 32)
        tprobs, _ = twohot_symlog_encode(targets, critic.support)
        qf_loss = -(tprobs * torch.nn.functional.log_softmax(l1_cb[:32], dim=-1)).sum(-1).mean() - (
            tprobs * torch.nn.functional.log_softmax(l2_cb[:32], dim=-1)
        ).sum(-1).mean()
        qf_loss.backward()
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in critic.parameters() if param.grad is not None))

        q1_pi, q2_pi = critic.q_values(st_b, a_b)
        act_loss = (0.05 * lp_b - torch.minimum(q1_pi, q2_pi)).mean() + 1e-4 * pre_b.square().mean()
        act_loss.backward()
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in actor.parameters() if param.grad is not None))

    def test_combined_variant_sets(self):
        for v in [
            "mlp_relaxed_horizon",
            "twohot_mixed_reset_relaxed",
            "twohot_mixed_reset_horizon",
            "twohot_mixed_reset_relaxed_horizon",
            "mlp_flashsac",
        ]:
            self.assertIn(v, VARIANTS)
        self.assertIn("mlp_relaxed_horizon", RELAXED_PPO_VARIANTS)
        self.assertIn("mlp_relaxed_horizon", HORIZON_GAMMA_VARIANTS)
        self.assertNotIn("mlp_relaxed_horizon", TWOHOT_VARIANTS)
        self.assertIn("twohot_mixed_reset_relaxed_horizon", TWOHOT_VARIANTS)
        self.assertIn("twohot_mixed_reset_relaxed_horizon", MIXED_RESET_VARIANTS)
        self.assertIn("twohot_mixed_reset_relaxed_horizon", RELAXED_PPO_VARIANTS)
        self.assertIn("twohot_mixed_reset_relaxed_horizon", HORIZON_GAMMA_VARIANTS)

    def test_fasttd3_v3_variant_sets(self):
        self.assertIn("mlp_fasttd3_v3", VARIANTS)
        self.assertIn("mlp_fasttd3_v3", MIXED_RESET_VARIANTS)
        self.assertNotIn("mlp_fasttd3_v3", TWOHOT_VARIANTS)
        self.assertNotIn("mlp_fasttd3_v3", RELAXED_PPO_VARIANTS)
        self.assertNotIn("mlp_fasttd3_v3", HORIZON_GAMMA_VARIANTS)

    def test_fasttd3_separate_variant_sets(self):
        for v in ("mlp_fasttd3_mixed_reset", "mlp_fasttd3_gamma995", "mlp_fasttd3_utd"):
            self.assertIn(v, VARIANTS)
            self.assertIn(v, FASTTD3_VARIANTS)
            self.assertNotIn(v, TWOHOT_VARIANTS)
            self.assertNotIn(v, RELAXED_PPO_VARIANTS)
            self.assertNotIn(v, HORIZON_GAMMA_VARIANTS)
        self.assertIn("mlp_fasttd3_mixed_reset", MIXED_RESET_VARIANTS)
        self.assertNotIn("mlp_fasttd3_gamma995", MIXED_RESET_VARIANTS)
        self.assertNotIn("mlp_fasttd3_utd", MIXED_RESET_VARIANTS)

    def test_so3_fk_world_model_and_reward_reconstruction(self):
        torch.manual_seed(7)
        q_xyzw = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.70710678, 0.70710678]])
        R = quat_xyzw_to_rotmat(q_xyzw)
        self.assertEqual(R.shape, (2, 3, 3))
        torch.testing.assert_close(R @ R.transpose(-1, -2), torch.eye(3).expand(2, 3, 3), atol=1e-5, rtol=1e-5)
        ang = rotmat_geodesic_deg(R[0], R[1])
        self.assertAlmostEqual(float(ang), 90.0, places=3)

        rv = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 3.14159265 / 2.0]])
        R_rv = rotvec_to_rotmat(rv)
        torch.testing.assert_close(R_rv[0], torch.eye(3), atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(rotmat_geodesic_deg(R_rv[1], R[1])), 0.0, places=3)

        root = Path(__file__).resolve().parents[1]
        urdf = root / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
        import xml.etree.ElementTree as ET
        dof_names = [j.attrib["name"] for j in ET.parse(urdf).getroot().findall("joint") if j.attrib["type"] != "fixed"]
        self.assertEqual(len(dof_names), 29)
        ft_links = ["left_index_DP", "left_middle_DP", "left_ring_DP", "left_thumb_DP", "left_pinky_DP"]
        fk = LeftSharpaKukaFK(urdf, dof_names, ft_links, [[0.02, 0.002, 0.0]] * 5)

        q = torch.zeros((4, 29), requires_grad=True)
        ft = fk(q)
        self.assertEqual(ft.shape, (4, 5, 3))
        self.assertTrue(torch.isfinite(ft).all())
        ft.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())

        wm = PhysicsWorldModel(fk=fk, hidden_dim=64, num_blocks=2)
        st = {
            "q": torch.zeros(4, 29),
            "q_dot": torch.zeros(4, 29),
            "p_obj": torch.tensor([[0.0, 0.0, 0.70]] * 4),
            "r_obj": torch.eye(3).expand(4, 3, 3).clone(),
            "v_obj": torch.zeros(4, 3),
            "w_obj": torch.zeros(4, 3),
        }
        q_min = torch.full((29,), -3.0)
        q_max = torch.full((29,), 3.0)
        nxt, deltas, dlog = wm.step_state(
            st, torch.zeros(4, 29), torch.ones(4, 3), torch.full((4,), 0.38), q_min, q_max
        )
        # Zero-initialized residual head -> exact identity dynamics on step 0
        torch.testing.assert_close(nxt["p_obj"], st["p_obj"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(nxt["q"], st["q"], atol=1e-6, rtol=1e-6)
        self.assertEqual(dlog.shape, (4,))

        hist = {
            "lifted_object": torch.zeros(4, dtype=torch.bool),
            "closest_ft": torch.full((4, 5), -1.0),
            "closest_kpt": torch.full((4,), -1.0),
            "near_goal_steps": torch.zeros(4, dtype=torch.long),
            "success_tolerance": torch.full((4,), 0.075),
        }
        scales = {
            "distance_delta_rew_scale": 50.0,
            "lifting_rew_scale": 3.0,
            "lifting_bonus": 300.0,
            "lifting_bonus_threshold": 0.15,
            "keypoint_rew_scale": 100.0,
            "kuka_actions_penalty_scale": 0.001,
            "hand_actions_penalty_scale": 0.001,
            "object_lin_vel_penalty_scale": 0.0,
            "object_ang_vel_penalty_scale": 0.0,
            "reach_goal_bonus": 1000.0,
            "success_steps": 10.0,
            "keypoint_scale": 1.5,
            "finger_rew_coeffs": torch.ones(5),
        }
        rew, next_hist = reconstruct_step_reward(
            nxt["q_dot"],
            torch.tensor([[0.0, 0.0, 0.85]] * 4),
            nxt["r_obj"],
            nxt["v_obj"],
            nxt["w_obj"],
            nxt["ft_pos"],
            hist,
            torch.tensor([[0.0, 0.0, 0.85]] * 4),
            torch.eye(3).expand(4, 3, 3),
            torch.full((4,), 0.63),
            torch.zeros(4, 4, 3),
            scales,
        )
        self.assertTrue(bool(next_hist["lifted_object"].all()))
        self.assertGreater(float(rew.min()), 350.0)  # lift_bonus (300) + reach_goal_bonus/10 (100)
        self.assertIn("mlp_relaxed_horizon_wm", VARIANTS)
        self.assertIn("mlp_relaxed_horizon_wm", WORLD_MODEL_VARIANTS)
        self.assertIn("mlp_relaxed_horizon_wm", RELAXED_PPO_VARIANTS)
        self.assertIn("mlp_relaxed_horizon_wm", HORIZON_GAMMA_VARIANTS)

    def test_bptt_components_and_actor_update_gradients(self):
        import tempfile, xml.etree.ElementTree as ET

        torch.manual_seed(123)
        # 1. rotmat_to_quat_xyzw round-trip across all Shepperd branches + finite grads
        axes_angles = torch.tensor(
            [
                [0.1, -0.2, 0.3],
                [3.14, 0.0, 0.0],
                [0.0, 3.14, 0.0],
                [0.0, 0.0, 3.14],
                [-1.1, 2.2, -0.7],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        R = rotvec_to_rotmat(axes_angles)
        q_xyzw = rotmat_to_quat_xyzw(R)
        R_rt = quat_xyzw_to_rotmat(q_xyzw)
        torch.testing.assert_close(R_rt, R, atol=1e-4, rtol=1e-4)
        (q_xyzw[:, 0] + 2.0 * q_xyzw[:, 1] - 0.5 * q_xyzw[:, 2]).sum().backward()
        self.assertTrue(torch.isfinite(axes_angles.grad).all())
        self.assertGreater(float(axes_angles.grad.abs().sum()), 0.0)

        w_ang = rotmat_delta_to_angvel(torch.eye(3).expand(2, 3, 3), R[:2].detach(), dt=0.05)
        self.assertEqual(w_ang.shape, (2, 3))
        self.assertTrue(torch.isfinite(w_ang).all())

        # 2. LeftSharpaKukaFK.forward_with_palm shapes & gradients
        root = Path(__file__).resolve().parents[1]
        urdf = root / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
        dof_names = [j.attrib["name"] for j in ET.parse(urdf).getroot().findall("joint") if j.attrib["type"] != "fixed"]
        ft_links = ["left_index_DP", "left_middle_DP", "left_ring_DP", "left_thumb_DP", "left_pinky_DP"]
        fk = LeftSharpaKukaFK(urdf, dof_names, ft_links, [[0.02, 0.002, 0.0]] * 5)
        q_fk = torch.randn(3, 29, requires_grad=True)
        ft_p, palm_p, palm_r, palm_q = fk.forward_with_palm(q_fk)
        self.assertEqual(ft_p.shape, (3, 5, 3))
        self.assertEqual(palm_p.shape, (3, 3))
        self.assertEqual(palm_r.shape, (3, 3, 3))
        self.assertEqual(palm_q.shape, (3, 4))
        (palm_p.sum() + palm_q.sum()).backward()
        self.assertTrue(torch.isfinite(q_fk.grad).all())
        self.assertGreater(float(q_fk.grad[:, :7].abs().sum()), 0.0)

        # 3. compute_cur_targets relative/absolute + grads wrt actions
        q_min = torch.full((29,), -2.0)
        q_max = torch.full((29,), 2.0)
        q0 = torch.full((4, 29), 0.1)
        prev_t = torch.full((4, 29), -0.2)
        for use_rel in (True, False):
            act = torch.zeros(4, 29, requires_grad=True)
            ct = compute_cur_targets(act, q0, prev_t, q_min, q_max, use_rel, 1.5, 0.05, 0.1, 0.1)
            base = q0[:, :7] if use_rel else prev_t[:, :7]
            torch.testing.assert_close(ct[:, :7], 0.1 * base + 0.9 * prev_t[:, :7], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(ct[:, 7:], 0.1 * torch.zeros(4, 22) + 0.9 * prev_t[:, 7:], atol=1e-6, rtol=1e-6)
            ct.sum().backward()
            self.assertGreater(float(act.grad.abs().min()), 0.0)

        # 4. reconstruct_surrogate_reward differentiable wrt p_obj, r_obj, ft_pos
        qd_s = torch.zeros(4, 29, requires_grad=True)
        p_s = torch.tensor([[0.0, 0.0, 0.72]] * 4, requires_grad=True)
        rv_s = torch.tensor([[0.2, -0.1, 0.3]] * 4, requires_grad=True)
        r_s = rotvec_to_rotmat(rv_s)
        ft_s = torch.zeros(4, 5, 3, requires_grad=True)
        hist_s = {
            "lifted_soft": torch.full((4,), 0.2),
            "closest_ft": torch.full((4, 5), 1.0),
            "closest_kpt": torch.full((4,), 2.0),
            "near_goal_steps": torch.zeros(4, dtype=torch.long),
            "success_tolerance": torch.full((4,), 0.075),
        }
        scales_s = {
            "distance_delta_rew_scale": 50.0,
            "lifting_rew_scale": 3.0,
            "lifting_bonus": 300.0,
            "lifting_bonus_threshold": 0.15,
            "keypoint_rew_scale": 100.0,
            "kuka_actions_penalty_scale": 0.001,
            "hand_actions_penalty_scale": 0.001,
            "object_lin_vel_penalty_scale": 0.0,
            "object_ang_vel_penalty_scale": 0.0,
            "reach_goal_bonus": 1000.0,
            "success_steps": 10.0,
            "keypoint_scale": 1.5,
            "finger_rew_coeffs": torch.ones(4, 5),
        }
        rew_s, _ = reconstruct_surrogate_reward(
            qd_s,
            p_s,
            r_s,
            torch.zeros(4, 3),
            torch.zeros(4, 3),
            ft_s,
            hist_s,
            torch.tensor([[0.0, 0.0, 0.85]] * 4),
            torch.eye(3).expand(4, 3, 3),
            torch.full((4,), 0.63),
            torch.eye(3, 3).unsqueeze(0).expand(4, 3, 3)[:, :4],
            scales_s,
        )
        rew_s.sum().backward()
        for t in (p_s, rv_s, ft_s):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertGreater(float(t.grad.abs().sum()), 0.0)

        # 5. End-to-end mock BPTT update updates actor only, leaves WM and critic frozen
        obs_list = ["joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "object_rot", "fingertip_pos_rel_palm", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales"]
        state_list = ["joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "palm_vel", "object_rot", "object_vel", "fingertip_pos_rel_palm", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales", "closest_keypoint_max_dist", "closest_fingertip_dist", "lifted_object", "progress", "successes", "reward"]

        class DummyEnv:
            num_envs = 8
            device = torch.device("cpu")
            joint_names = dof_names
            fingertips = ft_links
            fingertip_offsets = torch.tensor([[[0.02, 0.002, 0.0]] * 5])
            palm_offset = [0.0, -0.02, 0.16]
            arm_hand_dof_lower_limits = q_min
            arm_hand_dof_upper_limits = q_max
            use_relative_control = False
            hand_dof_speed_scale = 1.5
            dt = 0.05
            control_dt = 0.05
            arm_moving_average = 0.1
            hand_moving_average = 0.1
            clamp_abs_observations = 10.0
            object_keypoint_offsets_fixed_size = torch.zeros(8, 4, 3)
            finger_rew_coeffs = torch.ones(8, 5)
            distance_delta_rew_scale = 50.0
            lifting_rew_scale = 3.0
            lifting_bonus = 300.0
            lifting_bonus_threshold = 0.15
            keypoint_rew_scale = 100.0
            kuka_actions_penalty_scale = 0.001
            hand_actions_penalty_scale = 0.001
            object_lin_vel_penalty_scale = 0.0
            object_ang_vel_penalty_scale = 0.0
            reach_goal_bonus = 1000.0
            success_steps = 10.0
            keypoint_scale = 1.5
            cfg = {"env": {"asset": {"robot": "urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"}}}
            _wm_env_ids = torch.arange(8)
            _wm_num_envs = 8

        DummyEnv.obs_list = obs_list
        DummyEnv.state_list = state_list

        with tempfile.TemporaryDirectory() as tmpd:
            trainer = WorldModelTrainer(
                DummyEnv(),
                horizon_length=4,
                experiment_dir=Path(tmpd),
                save_frequency=1,
                bptt_cfg=dict(enabled=True, horizon=2, batch_size=4, steps_per_epoch=1, lr=1e-2, kl_coef=0.5, grad_clip=0.5, warmup_epochs=1, max_wm_val_loss=1e9),
            )
            trainer.last_val_loss = 0.1

            class MockA2CNet(nn.Module):
                def __init__(self, in_dim, is_actor):
                    super().__init__()
                    self.fc = nn.Linear(in_dim, 64)
                    self.head = nn.Linear(64, 29 if is_actor else 1)
                    self.logstd = nn.Parameter(torch.zeros(29))
                def forward(self, d):
                    h = torch.tanh(self.fc(d["obs"]))
                    if self.head.out_features == 29:
                        return self.head(h), self.logstd.unsqueeze(0).expand(h.shape[0], -1), None, None
                    return self.head(h), None

            class MockNetWrapper(nn.Module):
                def __init__(self, in_dim, is_actor):
                    super().__init__()
                    self.normalize_input = True
                    self.normalize_value = not is_actor
                    self.running_mean_std = RunningMeanStd((in_dim,))
                    if self.normalize_value:
                        self.value_mean_std = RunningMeanStd((1,))
                    self.a2c_network = MockA2CNet(in_dim, is_actor)

            class MockAgent:
                intr_reward_coef_embd = None
                model = MockNetWrapper(140, is_actor=True)
                central_value_net = type("CV", (), {"model": MockNetWrapper(162, is_actor=False)})()

            agent = MockAgent()
            win = {
                "q": torch.zeros(4, 8, 29),
                "q_dot": torch.zeros(4, 8, 29),
                "p_obj": torch.tensor([0.0, 0.0, 0.70]).expand(4, 8, 3).clone(),
                "q_obj": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(4, 8, 4).clone(),
                "v_obj": torch.zeros(4, 8, 3),
                "w_obj": torch.zeros(4, 8, 3),
                "prev_targets": torch.zeros(4, 8, 29),
                "palm_pos": torch.zeros(4, 8, 3),
                "palm_rot": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(4, 8, 4).clone(),
                "palm_vel": torch.zeros(4, 8, 6),
                "obj_scales": torch.ones(4, 8, 3),
                "obj_scales_obs": torch.ones(4, 8, 3),
                "kpt_offsets_obs": torch.zeros(4, 8, 4, 3),
                "table_z": torch.full((4, 8), 0.38),
                "obj_init_z": torch.full((4, 8), 0.63),
                "goal_pose": torch.tensor([0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 1.0]).expand(4, 8, 7).clone(),
                "tol": torch.full((4,), 0.075),
                "pre_lifted": torch.zeros(4, 8, dtype=torch.bool),
                "pre_closest_ft": torch.full((4, 8, 5), 0.2),
                "pre_closest_kpt": torch.full((4, 8), 0.2),
                "pre_near_steps": torch.zeros(4, 8, dtype=torch.long),
                "pre_progress": torch.ones(4, 8),
                "pre_successes": torch.zeros(4, 8),
                "pre_rew": torch.zeros(4, 8),
                "next_done": torch.zeros(4, 8, dtype=torch.bool),
                "next_goal_reset": torch.zeros(4, 8, dtype=torch.bool),
            }
            wm_before = [p.detach().clone() for p in trainer.model.parameters()]
            cv_before = [p.detach().clone() for p in agent.central_value_net.model.parameters()]
            actor_before = [p.detach().clone() for p in agent.model.a2c_network.parameters()]
            logged = {}
            writer = type("W", (), {"add_scalar": lambda self_, k, v, f: logged.__setitem__(k, v)})()

            trainer.bptt_actor_update(agent, win, epoch=2, frame=100, writer=writer)
            self.assertEqual(logged.get("bptt/active"), 1.0)
            self.assertGreater(logged.get("bptt/grad_norm", 0.0), 0.0)
            self.assertLess(abs(logged.get("bptt/imag_return", 0.0)), 1.0)  # 0.01x reward_scale matches critic units
            for b, a in zip(wm_before, trainer.model.parameters()):
                torch.testing.assert_close(b, a)
                self.assertTrue(a.requires_grad)
            for b, a in zip(cv_before, agent.central_value_net.model.parameters()):
                torch.testing.assert_close(b, a)
                self.assertTrue(a.requires_grad)
            self.assertTrue(any((b - a).abs().max().item() > 0.0 for b, a in zip(actor_before, agent.model.a2c_network.parameters())))

        for bptt_v in ("mlp_relaxed_horizon_bptt", "mlp_relaxed_horizon_bptt_h1", "mlp_relaxed_horizon_bptt_h2", "mlp_relaxed_horizon_bptt_h4"):
            self.assertIn(bptt_v, VARIANTS)
            self.assertIn(bptt_v, BPTT_VARIANTS)
            self.assertIn(bptt_v, WORLD_MODEL_VARIANTS)
            self.assertIn(bptt_v, RELAXED_PPO_VARIANTS)
            self.assertIn(bptt_v, HORIZON_GAMMA_VARIANTS)

    def test_twohot_cpo_central_value_masks_out_awac_and_variant_sets(self):
        v = "twohot_mixed_reset_relaxed_horizon_cpo"
        for grp in (VARIANTS, TWOHOT_VARIANTS, MIXED_RESET_VARIANTS, RELAXED_PPO_VARIANTS, HORIZON_GAMMA_VARIANTS, CPO_VARIANTS):
            self.assertIn(v, grp)
        self.assertNotIn(v, WORLD_MODEL_VARIANTS)
        self.assertNotIn(v, BPTT_VARIANTS)

        class DummyTwoHotModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Linear(4, 255)
                self.codec = TwoHot()

            def forward(self, d):
                logits = self.net(d["obs"])
                return dict(logits=logits, values=self.codec.decode(logits), rnn_states=None)

        torch.manual_seed(0)
        m1 = DummyTwoHotModel()
        m2 = copy.deepcopy(m1)
        for m, bad_ret in ((m1, 1e4), (m2, -1e4)):
            cv = object.__new__(CPOCentralValue)
            nn.Module.__init__(cv)
            cv.multi_gpu = False
            cv.seq_length = 1
            cv.truncate_grads = False
            cv.model = m
            cv.optimizer = torch.optim.SGD(m.parameters(), lr=0.1)
            cv._preproc_obs = lambda x: x
            batch = {
                "obs": torch.ones(4, 4),
                "old_values": torch.zeros(4, 1),
                "returns": torch.zeros(4, 1),
                "raw_returns": torch.tensor([[1.5], [2.5], [bad_ret], [bad_ret]]),
                "actions": torch.zeros(4, 2),
                "dones": torch.zeros(4),
                "critic_mask": torch.tensor([True, True, False, False]),
            }
            loss = cv.calc_gradients(batch)
            self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(m1.net.weight, m2.net.weight)
        torch.testing.assert_close(m1.net.bias, m2.net.bias)

if __name__=='__main__':unittest.main()
