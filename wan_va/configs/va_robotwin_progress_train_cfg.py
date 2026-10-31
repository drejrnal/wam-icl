"""Full three-camera Robotwin trajectories with head-only demo progress flow."""
import os
from copy import deepcopy
from pathlib import Path
from .va_robotwin_robot_demo_train_cfg import va_robotwin_robot_demo_train_cfg

va_robotwin_progress_train_cfg = deepcopy(va_robotwin_robot_demo_train_cfg)
cfg = va_robotwin_progress_train_cfg
root = Path('/mnt/oss_models/va_wam_icl/zero-wam')
prepared = root / 'robotwin_progress_threeview_v1'
cfg.model_path = os.environ.get('MODEL_PATH', str(root))
cfg.default_dataset = 'robotwin_progress:1.0'
cfg.robot_latent_path = str(prepared / 'query_latents')
cfg.human_latent_path = str(root / 'robotwin_progress_head_v1/demo_latents')
cfg.icl_manifest_path = str(prepared / 'training/train.json')
cfg.validation_manifest_path = str(prepared / 'training/validation.json')
cfg.threeview_progress = True
cfg.enable_dataset_index_cache = False  # frozen manifest and original episode lengths
cfg.excluded_task_names = ['dump_bin_bigbin', 'open_microwave', 'place_bread_basket',
                           'place_empty_cup', 'place_object_scale', 'stack_blocks_three', 'stamp_seal']
cfg.expected_num_train_tasks = 43
cfg.enable_mcp = False
cfg.enable_progress = True
cfg.progress_loss_weight = 1.0
# Fresh progress modules produce finite norms above the legacy MCP skip threshold.
# Keep max_norm=1 clipping and non-finite rejection; allow finite clipped updates.
cfg.skip_step_grad_norm_multiplier = 0.0
cfg.progress_condition_noise_std = 0.0  # normalized [-1,1] units, fixed for the run
cfg.progress_snr_shift = 1.0
cfg.progress_num_inference_steps = 20
cfg.icl_fps = 12.5
cfg.icl_guidance_scale = 1.0  # full-demo conditioning is present in every training sample
cfg.drop_icl = 0.0
cfg.use_icl = True
cfg.noisy_img_prob = 0.0  # progress sees real observed history
cfg.frame_chunk_size = 2
cfg.attn_window = 64
cfg.save_root = str(root / 'runs/robotwin_progress_threeview_train')
cfg.run_name = 'robotwin_progress_threeview_train'
cfg.enable_wandb = False
cfg.save_final = True
