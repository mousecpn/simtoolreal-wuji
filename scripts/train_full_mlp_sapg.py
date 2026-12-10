"""Run the official launcher defaults, changing only the actor to feedforward."""
import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
from unittest.mock import patch


def configurations(out,smoke=False):
    # Isaac Gym must precede torch (also imported by Hydra resolvers).
    import isaacgym
    import isaacgymenvs
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    from isaacgymenvs.launch_training import LaunchTrainingArgs,launch_training
    root=Path(__file__).resolve().parents[1]
    # Capture the command from the unmodified official launcher; do not execute
    # its shell command or use its default third-party W&B account.
    with patch('subprocess.run') as run,contextlib.redirect_stdout(io.StringIO()):
        launch_training(LaunchTrainingArgs(custom_experiment_name='full_mlp_sapg',wandb_activate=False))
    official=shlex.split(run.call_args.args[0])[3:]
    with initialize_config_dir(config_dir=str(root/'isaacgymenvs/cfg'),version_base='1.1'):
        reference=OmegaConf.to_container(compose(config_name='config',overrides=official),resolve=True)
        only_model=OmegaConf.to_container(compose(config_name='config',overrides=official+[
            '~train.params.network.rnn']),resolve=True)
    expected=copy.deepcopy(reference)
    removed=expected['train']['params']['network'].pop('rnn')
    assert expected==only_model,'Official configuration differs beyond actor recurrence'
    assert only_model['task']==reference['task']
    # These runtime overrides change logging/output and disable unused cameras,
    # not dynamics, observations, actions, rewards or training hyperparameters.
    runtime=['~train.params.network.rnn','experiment=0_gym_full_mlp_sapg',
        'force_render=false','capture_video=false','task.env.enableCameraSensors=false',
        'task.env.capture_video=false','task.env.capture_viewer=false',
        'hydra.job.chdir=true','hydra.output_subdir=.hydra',
        'hydra.run.dir='+str(out),'+train.params.config.train_dir='+str(out/'models')]
    if smoke:
        runtime+=['task.env.numEnvs=96','task.env.numAssetsPerType=1',
            'train.params.config.max_epochs=2','train.params.config.save_frequency=1',
            'train.params.config.expl_coef_block_size=16',
            'train.params.config.minibatch_size=1536',
            'train.params.config.central_value_config.minibatch_size=1536']
    with initialize_config_dir(config_dir=str(root/'isaacgymenvs/cfg'),version_base='1.1'):
        cfg=compose(config_name='config',overrides=official+runtime)
    resolved=OmegaConf.to_container(cfg,resolve=True)
    e=resolved['task']['env'];t=resolved['train']['params']
    assert 'rnn' not in t['network'] and 'rnn' not in t['config']['central_value_config']['network']
    assert e['handleHeadTypes']==reference['task']['env']['handleHeadTypes']
    assert len(e['handleHeadTypes'])==6
    assert e['useObsDelay'] and e['useActionDelay'] and e['useObjectStateDelayNoise']
    assert e['forceScale']==20 and e['torqueScale']==2
    assert e['objectScaleNoiseMultiplierRange']==[.9,1.1] and e['forceConsecutiveNearGoalSteps']
    assert resolved['seed']==0 and e['evalSuccessTolerance'] is None
    if not smoke:
        assert e['numEnvs']==24576 and e['numAssetsPerType']==100
        assert t['config']['max_epochs']==1000000
        assert t['config']['save_frequency']==3000
        assert t['config']['expl_coef_block_size']==4096
    proof=dict(official_launcher_sha256=hashlib.sha256((root/'isaacgymenvs/launch_training.py').read_bytes()).hexdigest(),
        original_rnn=removed,official_config_identical_except_actor_rnn=True,
        runtime_overrides=runtime,smoke=smoke,seed=resolved['seed'],
        num_envs=e['numEnvs'],num_assets_per_distribution=e['numAssetsPerType'],
        tool_types=e['handleHeadTypes'],epochs=t['config']['max_epochs'],
        actor_units=t['network']['mlp']['units'],activation=t['network']['mlp']['activation'])
    return cfg,reference,proof,official+runtime


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'launch.json').exists():p.error('Use a fresh output directory')
    tmp=a.out/'tmp';tmp.mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(tmp);tempfile.tempdir=None
    from omegaconf import OmegaConf
    cfg,reference,proof,overrides=configurations(a.out,a.smoke)
    command=[sys.executable,'-u','-m','isaacgymenvs.train']+overrides
    proof['command']=command
    (a.out/'launch.json').write_text(json.dumps(proof,indent=2)+'\n')
    (a.out/'official_reference.json').write_text(json.dumps(reference,indent=2)+'\n')
    (a.out/'resolved_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
    print(json.dumps(proof,indent=2),flush=True)
    if not a.prepare_only:os.execv(sys.executable,command)


if __name__=='__main__':main()
