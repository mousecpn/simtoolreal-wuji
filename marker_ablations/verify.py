"""Validate a real ablation training checkpoint and compare effective configs."""
import argparse,json,copy,hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variant',choices=['simbav2','twohot','twohot_10','twohot_mixed_reset'],required=True)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();run=args.run.resolve()
    import isaacgym
    import isaacgymenvs
    import torch
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    from rl_games.algos_torch import model_builder
    from .simbav2 import SimbaBuilder,HyperDense
    from .twohot import TwoHotBuilder,TwoHotModel,TwoHotModel10
    root=Path(__file__).resolve().parents[1]
    torch.set_num_threads(4)
    model_builder.register_network('marker_simbav2',SimbaBuilder)
    model_builder.register_network('marker_twohot',TwoHotBuilder)
    model_builder.register_model('marker_twohot_value',TwoHotModel)
    model_builder.register_model('marker_twohot_value_10',TwoHotModel10)
    actual=OmegaConf.to_container(OmegaConf.load(run/'.hydra/config.yaml'),resolve=True)
    with initialize_config_dir(config_dir=str(root/'isaacgymenvs/cfg'),version_base='1.1'):
        baseline=OmegaConf.to_container(compose(config_name='config',overrides=[
            'task=SimToolRealMarker','train=SimToolRealMarkerSAPG','~train.params.network.rnn']),resolve=True)
    assert actual['task']==dict(baseline['task'],env=dict(baseline['task']['env'],numEnvs=actual['task']['env']['numEnvs']))
    # Compare parameter dictionaries, removing only deliberate architectural,
    # budget, run-name and smoke-batch differences.
    ac=copy.deepcopy(actual['train']['params']);bc=copy.deepcopy(baseline['train']['params'])
    ac['config'].pop('marker_variant')
    ac['config'].pop('train_dir',None)
    for field in ['name','max_epochs','save_frequency','expl_coef_block_size','minibatch_size','num_actors']:
        ac['config'][field]=bc['config'][field]
    ac['config']['central_value_config']['minibatch_size']=bc['config']['central_value_config']['minibatch_size']
    if args.variant=='simbav2':
        assert ac['network']['name']=='marker_simbav2'
        assert ac['config']['central_value_config']['network']['name']=='marker_simbav2'
        ac['network']['name']=bc['network']['name']
        ac['config']['central_value_config']['network']['name']=bc['config']['central_value_config']['network']['name']
    else:
        assert ac['network']==bc['network'],'Two-hot changed the actor network'
        assert ac['config']['central_value_config']['network']['name']=='marker_twohot'
        expected_model='marker_twohot_value_10' if args.variant=='twohot_10' else 'marker_twohot_value'
        assert ac['config']['central_value_config'].pop('model')==dict(name=expected_model)
        ac['config']['central_value_config']['network']['name']=bc['config']['central_value_config']['network']['name']
    assert ac==bc,'Unexpected change in training hyperparameters'
    params=actual['train']['params']
    kw=dict(actions_num=29,num_seqs=1,value_size=1,normalize_input=True,normalize_value=True,
            type='extra_param',coef_ids=torch.linspace(50.,0.,6))
    actor=model_builder.ModelBuilder().load(params).build(dict(kw,input_shape=(141,),coef_id_idx=140))
    central=params['config']['central_value_config']
    critic=model_builder.ModelBuilder().load(dict(model=central.get('model',dict(name='central_value')),
        network=central['network'])).build(dict(kw,input_shape=(163,),coef_id_idx=162))
    paths=list(run.rglob('*ep_2*.pth'))
    assert paths,'No epoch-2 checkpoint'
    path=max(paths,key=lambda p:p.stat().st_mtime)
    c=torch.load(path,map_location='cpu');c=c.get(0,c)
    actor.load_state_dict(c['model'],strict=True)
    critic.load_state_dict({k[6:]:v for k,v in c['assymetric_vf_nets'].items() if k.startswith('model.')},strict=True)
    assert c['epoch']>=2 and c['optimizer']['state']
    assert not actor.is_rnn() and not critic.is_rnn()
    for model in [actor,critic]:
        assert all(torch.isfinite(v).all() for v in model.state_dict().values() if torch.is_tensor(v))
    actor.eval();critic.eval()
    with torch.no_grad():
        actor_out=actor(dict(obs=torch.cat([torch.randn(6,140),torch.linspace(50.,0.,6)[:,None]],-1),is_train=False))
        critic_out=critic(dict(obs=torch.cat([torch.randn(6,162),torch.linspace(50.,0.,6)[:,None]],-1),is_train=False))
    assert actor_out['mus'].shape==(6,29) and critic_out['values'].shape==(6,1)
    assert torch.isfinite(actor_out['mus']).all() and torch.isfinite(critic_out['values']).all()
    maximum_norm_error=0.
    if args.variant=='simbav2':
        for model in [actor,critic]:
            for layer in model.modules():
                if isinstance(layer,HyperDense):
                    maximum_norm_error=max(maximum_norm_error,float((layer.weight.norm(dim=1)-1).abs().max()))
        assert maximum_norm_error<2e-6,'Post-update normalization was not enforced'
        assert not hasattr(critic,'codec'),'Simba architecture ablation also changed critic objective'
    else:
        assert critic_out['logits'].shape==(6,255)
        expected_low=-10.0 if args.variant=='twohot_10' else -20.0
        expected_high=10.0 if args.variant=='twohot_10' else 20.0
        assert float(critic.codec.support[0])==expected_low and float(critic.codec.support[-1])==expected_high
        torch.testing.assert_close(critic_out['values'],critic.codec.decode(critic_out['logits']))
        assert not any(isinstance(m,HyperDense) for m in actor.modules())
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    summaries=list(run.glob('models/*/summaries'))
    e=EventAccumulator(str(summaries[0]),size_guidance={'scalars':0});e.Reload()
    loss=e.Scalars('losses/cval_loss')
    assert loss and all(torch.isfinite(torch.tensor(x.value)) for x in loss)
    report=dict(status='passed',variant=args.variant,checkpoint=str(path),checkpoint_epoch=int(c['epoch']),
        actor_parameters=sum(p.numel() for p in actor.parameters()),
        critic_parameters=sum(p.numel() for p in critic.parameters()),
        task_and_remaining_hyperparameters_match_mlp=True,critic_losses=[x.value for x in loss],
        max_hyper_weight_norm_error=maximum_norm_error,
        native_task_source_sha256=hashlib.sha256((root/'isaacgymenvs/tasks/simtoolreal/env.py').read_bytes()).hexdigest())
    if args.variant in ('twohot','twohot_10','twohot_mixed_reset'):
        sats=e.Scalars('twohot/target_saturation_fraction')
        assert sats and max(x.value for x in sats)==0.
        report['max_target_saturation_fraction']=max(x.value for x in sats)
        report['support_low']=float(critic.codec.support[0])
        report['support_high']=float(critic.codec.support[-1])
    if args.variant=='twohot_mixed_reset':
        buf_sz=e.Scalars('mixed_reset/buffer_size/frame')
        inhand_frac=e.Scalars('mixed_reset/active_inhand_fraction/frame')
        assert buf_sz and all(torch.isfinite(torch.tensor(x.value)) for x in buf_sz)
        assert inhand_frac and all(torch.isfinite(torch.tensor(x.value)) for x in inhand_frac)
        report['mixed_reset_buffer_size_last']=buf_sz[-1].value
        report['mixed_reset_inhand_fraction_last']=inhand_frac[-1].value
    (run/'ablation_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
