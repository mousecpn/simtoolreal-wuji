"""Verify the MLP experiment changes only the actor recurrence and run name."""
import argparse
from pathlib import Path
import json
import hashlib


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    a=p.parse_args()
    # Imported first for native Isaac Gym/PyTorch compatibility.
    import isaacgym
    import isaacgymenvs
    from isaacgymenvs.utils.utils import set_seed
    import torch
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    from rl_games.algos_torch.model_builder import ModelBuilder
    root=Path(__file__).resolve().parents[1]
    common=['task=SimToolRealMarker','train=SimToolRealMarkerSAPG','task.env.numEnvs=24576',
            'headless=true','force_render=false','capture_video=false','wandb_activate=false','seed=42']
    with initialize_config_dir(config_dir=str(root/'isaacgymenvs/cfg'),version_base='1.1'):
        original=OmegaConf.to_container(compose(config_name='config',overrides=common),resolve=True)
        mlp=OmegaConf.to_container(compose(config_name='config',overrides=common+[
            '~train.params.network.rnn','train.params.config.name=0_gym_marker_mlp_sapg']),resolve=True)
    import copy
    expected=copy.deepcopy(original)
    removed=expected['train']['params']['network'].pop('rnn')
    expected['train']['params']['config']['name']='0_gym_marker_mlp_sapg'
    expected['wandb_name']='0_gym_marker_mlp_sapg'
    assert mlp==expected,'Unexpected configuration difference beyond actor recurrence and experiment name'
    assert original['task']==mlp['task']
    assert original['train']['params']['config']['central_value_config']==mlp['train']['params']['config']['central_value_config']
    cfg=mlp['train']['params']
    actor=ModelBuilder().load(cfg).build(dict(actions_num=29,input_shape=(141,),num_seqs=1,
        value_size=1,normalize_input=True,normalize_value=True,type='extra_param',
        coef_ids=torch.linspace(50.,0.,6),coef_id_idx=140))
    assert not actor.is_rnn() and actor.get_default_rnn_state() is None
    paths=list(a.checkpoint_root.rglob('*ep_2*.pth'))
    assert paths,'No epoch-2 training checkpoint'
    path=max(paths,key=lambda p:p.stat().st_mtime)
    c=torch.load(path,map_location='cpu');c=c.get(0,c)
    actor.load_state_dict(c['model'],strict=True)
    assert not any('rnn' in k or 'layer_norm' in k for k in c['model'])
    assert tuple(c['model']['a2c_network.actor_mlp.0.weight'].shape)==(1024,172)
    assert tuple(c['model']['a2c_network.sigma'].shape)==(6,29)
    assert c['epoch']>=2 and c['optimizer']['state']
    for state in [c['model'],c['assymetric_vf_nets']]:
        assert all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v))
    critic_cfg=cfg['config']['central_value_config']['network']
    critic=ModelBuilder().load(dict(model=dict(name='central_value'),network=critic_cfg)).build(
        dict(actions_num=29,input_shape=(163,),num_seqs=1,value_size=1,normalize_input=True,
             normalize_value=True,type='extra_param',coef_ids=torch.linspace(50.,0.,6),coef_id_idx=162))
    critic_state={k[6:]:v
                  for k,v in c['assymetric_vf_nets'].items() if k.startswith('model.')}
    critic.load_state_dict(critic_state,strict=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='passed',only_changes=['remove actor LSTM and its LayerNorm','experiment name'],
        original_rnn=removed,task_config_identical=True,critic_config_identical=True,
        original_training_hyperparameters_identical=True,mlp_units=cfg['network']['mlp']['units'],
        activation=cfg['network']['mlp']['activation'],actor_is_rnn=actor.is_rnn(),
        actor_parameters=sum(p.numel() for p in actor.parameters()),
        critic_parameters=sum(p.numel() for p in critic.parameters()),
        checkpoint=str(path),checkpoint_epoch=int(c['epoch']),
        finite_parameters=True,actor_optimizer_parameter_states=len(c['optimizer']['state']),
        task_source_sha256=hashlib.sha256((root/'isaacgymenvs/tasks/simtoolreal/env.py').read_bytes()).hexdigest())
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
