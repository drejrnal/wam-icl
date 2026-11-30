# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from copy import deepcopy
import os
from pathlib import Path

from easydict import EasyDict

from .va_robotwin_cfg import va_robotwin_cfg
from .zerowam_train_config import zerowam_train_cfg

va_robotwin_train_cfg = EasyDict(__name__='Config: VA robotwin train')
va_robotwin_train_cfg.update(va_robotwin_cfg)
va_robotwin_train_cfg.update(zerowam_train_cfg)

cfg = va_robotwin_train_cfg
root = Path('/mnt/oss_models/va_wam_icl/zero-wam')
cfg.model_path = os.environ.get('MODEL_PATH', str(root))
cfg.default_dataset = 'robotwin:1.0'
cfg.dataset_path = '/mnt/oss_models/va_wam_icl/downloads/robotwin-clean-and-aug-lerobot-datasets/lerobot_robotwin_eef_clean_50'
cfg.robot_latent_path = str(root / 'robotwin_latents/robotwin_clean')
cfg.human_latent_path = ''
cfg.icl_manifest_path = str(Path(cfg.robot_latent_path) / 'training/train.json')
cfg.validation_manifest_path = str(Path(cfg.robot_latent_path) / 'training/validation.json')
cfg.strict_manifest = True
cfg.load_robotwin_stats_from_dataset = False
cfg.action_stats_path = va_robotwin_cfg.action_stats_path
cfg.norm_stat = deepcopy(va_robotwin_cfg.norm_stat)
# Keep the seven zero-shot evaluation tasks out of every Robotwin training run.
# Released task directories may append a dataset variant after a hyphen.
cfg.excluded_task_names = [
    'place_object_scale',
    'stamp_seal',
    'open_microwave',
    'move_stapler_pad',
    'place_bread_basket',
    'place_empty_cup',
    'stack_blocks_three',
]
cfg.expected_num_train_tasks = 43
cfg.empty_emb_path = va_robotwin_cfg.empty_text_emb_path
cfg.save_root = os.environ.get('ZERO_WAM_SAVE_ROOT', str(root / 'runs/robotwin_train'))

# Base no-ICL condition (enable_mcp=True is inherited from zerowam_train_cfg).
cfg.use_icl = False
cfg.drop_icl = 1.0
cfg.cfg_prob = cfg.droptext_target

# Runtime & logging
cfg.init_worker = 1
cfg.load_worker = 4
cfg.save_interval = 1000
cfg.gc_interval = 50
cfg.validation_interval = 500
cfg.validation_max_batches = 0  # all 215 held-out episodes, excluding sampler padding
cfg.validation_seed = 1729
cfg.export_transformer = True
cfg.save_final = True
cfg.seed = 42
cfg.enable_wandb = False
cfg.wandb_project = 'zero-wam-with-robot-demonstration'
cfg.wandb_api_key_file = '/mnt/workspace/mxy/secrets/wandb_api_key'
# Only synchronize gradients on the final microbatch of each accumulation window.
cfg.sync_each_microbatch = False
# Keep optimizer moments on GPU when sharded across multi-GPU runs.
cfg.offload_optimizer_state = False

# Optimizer & schedule
cfg.learning_rate = 1e-5
cfg.beta1 = 0.9
cfg.beta2 = 0.95
cfg.weight_decay = 0.01
cfg.warmup_steps = 200
cfg.max_norm = 1.0
cfg.skip_step_grad_norm_multiplier = 20.0
cfg.batch_size = 1
cfg.gradient_accumulation_steps = 4
cfg.num_steps = 5000
