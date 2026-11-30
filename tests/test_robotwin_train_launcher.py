"""Exercise the shell launch contract without starting training or using GPUs."""
import os
from pathlib import Path
import shlex
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'script/run_robotwin_train.sh'


def environment(**overrides):
    env = os.environ.copy()
    for key in ('MASTER_ADDR', 'MASTER_PORT', 'WORLD_SIZE', 'RANK',
                'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'NPROC_PER_NODE', 'RUN_NAME',
                'ZERO_WAM_RUNS_ROOT', 'MODEL_PATH', 'WANDB_PROJECT', 'WANDB_API_KEY_FILE'):
        env.pop(key, None)
    env.update(overrides)
    return env


def invoke(args=(), *, env=None, cwd='/tmp'):
    return subprocess.run(['bash', str(LAUNCHER), *args], env=env or environment(),
                          cwd=cwd, text=True, capture_output=True)


@pytest.mark.parametrize('variant_args,config,dataset,icl', [
    (['no_icl'], 'robotwin_train', 'robotwin:1.0', '--no-use-icl'),
    (['icl'], 'robotwin_icl_train', 'robotwin_icl:1.0', '--use-icl'),
    ([], 'robotwin_icl_train', 'robotwin_icl:1.0', '--use-icl'),
])
def test_local_variants_from_another_directory(variant_args, config, dataset, icl):
    result = invoke([*variant_args, '--local', '--dry-run'])
    assert result.returncode == 0, result.stderr
    args = shlex.split(result.stdout)
    assert '--standalone' in args and '--nproc_per_node=2' in args
    assert args[args.index('--config-name') + 1] == config
    assert args[args.index('--datasets') + 1] == dataset
    assert icl in args


def test_local_offload_and_dlc_flags_pass_through():
    local = invoke(['icl', '--local', '--dry-run', '--offload-optimizer-state', '--disable-wandb'])
    assert local.returncode == 0, local.stderr
    local_args = shlex.split(local.stdout)
    assert '--offload-optimizer-state' in local_args
    assert '--disable-wandb' in local_args

    dlc_env = environment(
        MASTER_ADDR='127.0.0.1', MASTER_PORT='29500',
        WORLD_SIZE='2', RANK='0', NPROC_PER_NODE='8',
    )
    dlc = invoke(
        ['icl', '--dlc', '--dry-run', '--batch-size', '1',
         '--gradient-accumulation-steps', '4', '--disable-wandb'],
        env=dlc_env,
    )
    assert dlc.returncode == 0, dlc.stderr
    dlc_args = shlex.split(dlc.stdout)
    assert '--nnodes=2' in dlc_args and '--nproc_per_node=8' in dlc_args
    assert dlc_args[dlc_args.index('--gradient-accumulation-steps') + 1] == '4'
    assert '--disable-wandb' in dlc_args
    assert '--offload-optimizer-state' not in dlc_args


@pytest.mark.parametrize('args,extra', [
    (['progress', '--local'], {}),
    (['progress_mcp', '--local'], {}),
    (['icl'], {'WORLD_SIZE': '2'}),
    (['icl', '--dlc'], {}),
    (['icl', '--local'], {'LOCAL_RANK': '0'}),
    (['icl', '--local'], {'NPROC_PER_NODE': '0'}),
    (['icl', '--local', '--num-steps', '0'], {}),
])
def test_invalid_or_nested_launch_is_rejected(args, extra):
    result = invoke([*args, '--dry-run'], env=environment(**extra))
    assert result.returncode != 0
