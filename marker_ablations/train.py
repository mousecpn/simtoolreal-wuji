"""Run original Isaac Gym marker SAPG with one explicitly selected ablation."""
import argparse
from pathlib import Path
import sys,json


def setup(variant):
    from rl_games.algos_torch import model_builder
    from .simbav2 import SimbaBuilder
    from .twohot import TwoHotBuilder,TwoHotModel,TwoHotModel10
    from .agents import AblationAgent
    from rl_games import torch_runner
    model_builder.register_network('marker_simbav2',SimbaBuilder)
    model_builder.register_network('marker_twohot',TwoHotBuilder)
    model_builder.register_model('marker_twohot_value',TwoHotModel)
    model_builder.register_model('marker_twohot_value_10',TwoHotModel10)
    if variant=='twohot_mixed_reset':
        import isaacgymenvs.tasks
        from .mixed_reset import SimToolRealMixedReset
        isaacgymenvs.tasks.isaacgym_task_map['SimToolReal']=SimToolRealMixedReset
    native_runner=torch_runner.Runner
    class VariantRunner(native_runner):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.algo_factory.register_builder('a2c_continuous',lambda **kw:AblationAgent(**kw))
    torch_runner.Runner=VariantRunner


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=['simbav2','twohot','twohot_10','twohot_mixed_reset'],required=True)
    args,hydra_args=parser.parse_known_args()
    # Required by the original Preview 4 runtime.
    import isaacgym
    import isaacgymenvs
    from hydra import main as hydra_main
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf
    setup(args.variant)
    common=['task=SimToolRealMarker','train=SimToolRealMarkerSAPG','~train.params.network.rnn',
        'train.params.config.name=0_marker_'+args.variant,'+train.params.config.marker_variant='+args.variant,
        'train.params.config.max_epochs=5000','train.params.config.save_frequency=1000']
    if args.variant=='simbav2':
        common+=['train.params.network.name=marker_simbav2',
                 'train.params.config.central_value_config.network.name=marker_simbav2']
    elif args.variant=='twohot_10':
        common+=['train.params.config.central_value_config.network.name=marker_twohot',
                 '+train.params.config.central_value_config.model.name=marker_twohot_value_10']
    else:
        common+=['train.params.config.central_value_config.network.name=marker_twohot',
                 '+train.params.config.central_value_config.model.name=marker_twohot_value']
    sys.argv=[sys.argv[0]]+common+hydra_args
    config_dir=Path(__file__).resolve().parents[1]/'isaacgymenvs/cfg'
    @hydra_main(version_base='1.1',config_path=str(config_dir),config_name='config')
    def launch(cfg):
        assert not cfg.pbt.enabled and not cfg.multi_gpu
        assert cfg.train.params.config.marker_variant==args.variant
        assert 'rnn' not in cfg.train.params.network
        from isaacgymenvs.train import launch_rlg_hydra
        out=Path(HydraConfig.get().runtime.output_dir)
        meta=dict(variant=args.variant,
            epochs=cfg.train.params.config.max_epochs,num_envs=cfg.task.env.numEnvs,
            native_task='marker_ablations.mixed_reset.SimToolRealMixedReset' if args.variant=='twohot_mixed_reset' else 'isaacgymenvs.tasks.simtoolreal.env.SimToolReal',
            critic='scalar native loss' if args.variant=='simbav2' else ('symlog two-hot cross-entropy, 255 bins [-10,10]' if args.variant=='twohot_10' else 'symlog two-hot cross-entropy, 255 bins [-20,20]'),
            official_simbav2_commit='86899c277cdc697b2b02d827243de1ea93f20a1d')
        if args.variant=='twohot_mixed_reset':
            meta['mixed_reset']=dict(prob=0.4,capacity=8192,min_buffer_size=256,min_stable_steps=15)
        (out/'variant.json').write_text(json.dumps(meta,indent=2)+'\n')
        launch_rlg_hydra(cfg)
    launch()


if __name__=='__main__':main()
