"""Robotwin ICL training configuration; inherits base no-ICL settings."""
from copy import deepcopy
from pathlib import Path

from .va_robotwin_train_cfg import va_robotwin_train_cfg
from .zerowam_train_config import zerowam_train_cfg

va_robotwin_icl_train_cfg = deepcopy(va_robotwin_train_cfg)
cfg = va_robotwin_icl_train_cfg
root = Path('/mnt/oss_models/va_wam_icl/zero-wam')
cfg.default_dataset = 'robotwin_icl:1.0'
cfg.use_icl = True
cfg.drop_icl = zerowam_train_cfg.drop_icl
cfg.human_latent_path = str(root / 'robotwin_demo/icl_demo_train')
cfg.save_root = str(root / 'runs/robotwin_icl_train')
