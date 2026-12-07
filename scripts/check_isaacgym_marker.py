"""Check original task geometry/reset semantics and an optional trained checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint-root',type=Path)
    a=p.parse_args()
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    tmp=a.out/'tmp';tmp.mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(tmp);tempfile.tempdir=None
    # Isaac Gym requires being imported before torch.
    import isaacgym
    from isaacgym import gymtorch
    import torch
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    import isaacgymenvs
    from isaacgymenvs.utils.utils import set_seed
    root=Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root/'isaacgymenvs/cfg'),version_base='1.1'):
        cfg=compose(config_name='config',overrides=['task=SimToolRealMarker',
            'train=SimToolRealMarkerSAPG','task.env.numEnvs=96','headless=true','force_render=false'])
        original=compose(config_name='config',overrides=['task=SimToolRealLSTMAsymmetric',
            'train=SimToolRealLSTMAsymmetricPPO','task.env.numEnvs=96','headless=true','force_render=false'])
    original_env=OmegaConf.to_container(original.task.env,resolve=True)
    marker_env=OmegaConf.to_container(cfg.task.env,resolve=True)
    reset_keys=['resetPositionNoiseX','resetPositionNoiseY','resetPositionNoiseZ',
        'randomizeObjectRotation','resetDofPosRandomIntervalFingers','resetDofPosRandomIntervalArm',
        'resetDofVelRandomInterval','tableResetZ','tableResetZRange','tableObjectZOffset',
        'useFixedInitObjectPose','objectStartPose','goalSamplingType','targetVolumeMins','targetVolumeMaxs',
        'successTolerance','targetSuccessTolerance','evalSuccessTolerance','successSteps']
    assert all(marker_env[k]==original_env[k] for k in reset_keys),'Original reset/goal contract changed'
    changed={k:dict(original=original_env.get(k),marker=v) for k,v in marker_env.items() if original_env.get(k)!=v}
    set_seed(42)
    env=isaacgymenvs.make(42,cfg.task.name,96,'cuda:0','cuda:0',-1,True,
                         multi_gpu=False,virtual_screen_capture=False,force_render=False,cfg=cfg)
    try:
        env.reset()
        with torch.no_grad():
            for _ in range(16):
                obs,reward,done,info=env.step(torch.zeros(96,env.num_actions,device=env.device))
                assert torch.isfinite(reward).all() and torch.isfinite(env.obs_buf).all()
        reference=torch.norm(env.fingertip_pos_offset-env.object_pos[:,None,:],dim=-1)
        fingertip_error=float((reference-env.curr_fingertip_distances).abs().max())
        assert fingertip_error<1e-6,'Reward geometry does not use actual fingertip offset'
        floor=env.object_init_state[:,2]-.05+env.lifting_bonus_threshold
        goal_margin=float((env.goal_states[:,2]-floor).min())
        assert goal_margin>=-1e-6,'Initial goals violate original lift-height floor'
        xy_std=env.object_pos[:,:2].std(dim=0)
        assert bool((xy_std>.01).all()),'Task reset was unexpectedly fixed'
        assert len(env.object_asset_files)==1,'Expected one fixed marker geometry'
        report=dict(status='passed',backend='Isaac Gym Preview 4',torch=torch.__version__,
            original_env_class=type(env).__module__+'.'+type(env).__name__,
            num_envs=env.num_envs,actor_obs=env.num_obs,critic_obs=env.num_states,actions=env.num_actions,
            fingertip_distance_max_error=fingertip_error,minimum_goal_height_margin=goal_margin,
            object_xy_std=xy_std.tolist(),asset_files=[Path(f).name for f in env.object_asset_files],
            object_scales=env.object_asset_scales,object_masses=env.object_rb_masses.detach().cpu().tolist(),
            reset_and_goal_contract_preserved=True,changed_env_fields=changed)
        report['source_sha256']={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in [
            'isaacgymenvs/tasks/simtoolreal/env.py','isaacgymenvs/utils/observation_action_utils_sharpa.py',
            'isaacgymenvs/cfg/task/SimToolReal.yaml','isaacgymenvs/cfg/task/SimToolRealMarker.yaml',
            'isaacgymenvs/cfg/train/SimToolRealMarkerSAPG.yaml']}
        if a.checkpoint_root:
            paths=list(a.checkpoint_root.rglob('*ep_2*.pth'))
            assert paths,'Two-epoch training checkpoint missing'
            checkpoint=max(paths,key=lambda f:f.stat().st_mtime)
            c=torch.load(checkpoint,map_location='cpu');c=c.get(0,c)
            assert c['epoch']>=2
            assert all(torch.isfinite(v).all() for v in c['model'].values() if torch.is_tensor(v))
            assert all(torch.isfinite(v).all() for v in c['assymetric_vf_nets'].values() if torch.is_tensor(v))
            assert c['optimizer']['state'],'Actor optimizer never updated'
            assert tuple(c['model']['a2c_network.sigma'].shape)==(6,29)
            report['checkpoint']=str(checkpoint)
            report['checkpoint_epoch']=int(c['epoch'])
            report['actor_optimizer_parameter_states']=len(c['optimizer']['state'])
            report['all_actor_critic_parameters_finite']=True
        (a.out/'validation.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
        print(json.dumps(report,indent=2,default=str),flush=True)
    finally:
        env.gym.destroy_sim(env.sim)


if __name__=='__main__':main()
