"""Verify full official pool generation, physical DR task, and MLP update."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import hashlib


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    tmp=a.out/'tmp';tmp.mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(tmp);tempfile.tempdir=None
    import isaacgym
    import torch
    from omegaconf import OmegaConf
    from train_full_mlp_sapg import configurations
    from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
    from isaacgymenvs.tasks.simtoolreal.object_size_distributions import OBJECT_SIZE_DISTRIBUTIONS
    import isaacgymenvs
    from isaacgymenvs.utils.utils import set_seed
    root=Path(__file__).resolve().parents[1]
    cfg,reference,proof,_=configurations(a.out/'production_config')
    # Generate the complete official geometry pool, independent of GPU count.
    holder=SimToolReal.__new__(SimToolReal)
    holder.cfg=OmegaConf.to_container(cfg.task,resolve=True)
    holder.object_base_size=holder.cfg['env']['objectBaseSize']
    files,scales,vhacds=holder._handle_head_primitives(str(a.out/'full_asset_pool'))
    counts=Counter()
    pool=[]
    for f in files:
        f=Path(f)
        category=next(t for t in proof['tool_types'] if '_'+t+'_handle_head_' in f.name)
        counts[category]+=1
        pool.append(dict(name=f.name,category=category,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    expected=Counter(d.type for d in OBJECT_SIZE_DISTRIBUTIONS if d.type in proof['tool_types'])
    assert counts==Counter({k:v*100 for k,v in expected.items()})
    assert len(files)==len(scales)==len(vhacds)
    # Physics smoke retains all six categories and DR, with one sample per
    # shape distribution to avoid loading the full pool on the debug GPU.
    smoke,_,_,_=configurations(a.out/'physical_config',smoke=True)
    set_seed(0)
    env=isaacgymenvs.make(0,smoke.task.name,96,'cuda:0','cuda:0',-1,True,
        multi_gpu=False,virtual_screen_capture=False,force_render=False,cfg=smoke)
    try:
        env.reset()
        floor=env.object_init_state[:,2]-.05+env.lifting_bonus_threshold
        initial_reset_margin=float((env.goal_states[:,2]-floor).min())
        # Full native reset samples goals before table/object height reset.
        # With randomized table heights, that goal uses the preceding height.
        # Verify the original sampler itself against the current height here;
        # do not change training reset order or impose a new task constraint.
        env._reset_target(torch.arange(env.num_envs,device=env.device),is_first_goal=True)
        initial_goals=env.goal_states[:,2].clone()
        assert float((initial_goals-floor).min())>=-1e-6
        assert len(env.object_asset_files)==sum(expected.values())
        with torch.no_grad():
            for _ in range(32):
                _,reward,done,_=env.step(torch.zeros(96,env.num_actions,device=env.device))
                assert torch.isfinite(reward).all() and torch.isfinite(env.obs_buf).all()
        error=float((torch.norm(env.fingertip_pos_offset-env.object_pos[:,None,:],dim=-1)-env.curr_fingertip_distances).abs().max())
        assert error<1e-6
        ckpts=list(a.checkpoint_root.rglob('*ep_2*.pth'));assert ckpts
        path=max(ckpts,key=lambda p:p.stat().st_mtime)
        c=torch.load(path,map_location='cpu');c=c.get(0,c)
        assert c['epoch']>=2 and c['optimizer']['state']
        assert not any('rnn' in k or 'layer_norm' in k for k in c['model'])
        assert c.get('rnn_states') is None or all(s is None for s in c['rnn_states'])
        assert tuple(c['model']['a2c_network.actor_mlp.0.weight'].shape)==(1024,172)
        assert tuple(c['model']['a2c_network.sigma'].shape)==(6,29)
        for state in [c['model'],c['assymetric_vf_nets']]:
            assert all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v))
        report=dict(status='passed',official_reference_proof=proof,full_pool_count=len(files),
            full_pool_counts=dict(counts),physical_pool_count=len(env.object_asset_files),
            fingertip_distance_max_error=error,native_goal_sampler_height_floor_verified=True,
            initial_reset_goal_margin_against_updated_height=initial_reset_margin,
            actor_obs=env.num_obs,critic_obs=env.num_states,actions=env.num_actions,
            checkpoint=str(path),checkpoint_epoch=int(c['epoch']),all_parameters_finite=True,
            actor_optimizer_parameter_states=len(c['optimizer']['state']),actor_is_feedforward=True,
            source_sha256={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in [
                'isaacgymenvs/launch_training.py','isaacgymenvs/tasks/simtoolreal/env.py',
                'isaacgymenvs/cfg/task/SimToolReal.yaml','isaacgymenvs/cfg/train/SimToolRealLSTMAsymmetricPPO.yaml']})
        (a.out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
        (a.out/'asset_manifest.json').write_text(json.dumps(pool,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
    finally:env.gym.destroy_sim(env.sim)


if __name__=='__main__':main()
