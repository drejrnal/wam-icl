"""Prepared local robot-video post-training; neural settings inherited unchanged."""
from copy import deepcopy
from pathlib import Path
from .va_robotwin_train_cfg import va_robotwin_train_cfg
from .va_robotwin_cfg import va_robotwin_cfg

va_robotwin_robot_demo_train_cfg = deepcopy(va_robotwin_train_cfg)
cfg = va_robotwin_robot_demo_train_cfg
root = Path('/mnt/oss_models/va_wam_icl/zero-wam')
cfg.model_path = str(root)
cfg.dataset_path = '/mnt/oss_models/va_wam_icl/downloads/robotwin-clean-and-aug-lerobot-datasets/lerobot_robotwin_eef_clean_50'
cfg.robot_latent_path = str(root / 'robotwin_latents/robotwin_clean')
cfg.human_latent_path = str(root / 'robotwin_demo/icl_demo_train')
cfg.icl_manifest_path = str(Path(cfg.robot_latent_path) / 'training/train.json')
cfg.validation_manifest_path = str(Path(cfg.robot_latent_path) / 'training/validation.json')
cfg.strict_manifest = True
cfg.load_robotwin_stats_from_dataset = False
cfg.action_stats_path = va_robotwin_cfg.action_stats_path
cfg.norm_stat = deepcopy(va_robotwin_cfg.norm_stat)
cfg.save_root = str(root / 'runs/robotwin_robot_demo_train')
cfg.load_worker = 0
cfg.learning_rate = 1e-5
cfg.gradient_accumulation_steps = 4
cfg.validation_interval = 500
cfg.validation_max_batches = 0  # all 215 held-out episodes, excluding sampler padding
cfg.validation_seed = 1729
cfg.export_transformer = True
cfg.use_icl = True
cfg.seed = 42
cfg.enable_wandb = True
cfg.wandb_project = 'zero-wam-with-robot-demonstration'
cfg.wandb_api_key_file = '/mnt/workspace/mxy/secrets/wandb_api_key'

# Synchronize each microbatch to retain sharded gradients during accumulation.
cfg.sync_each_microbatch = True
# Preserve full-length clips on two 96-GiB devices. Moment precision and the
# fused GPU AdamW update stay unchanged; CPU storage is used between updates.
cfg.offload_optimizer_state = True
