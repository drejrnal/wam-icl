# Project Agent Guidelines

## Documentation
- Training tactics, hardware profiles, and canonical launch commands live in `docs/TRAIN.md`. Consult it before modifying training configs or constructing launch commands.
- network architecture docs live in `docs/architecture/`:
  - `docs/architecture/00_base_zerowam_icl.md`: Baseline Zero-WAM ICL architecture (`WanICLTransformer3DModel`), attention/masking rules, inference lifecycle, and verified RoboTwin baseline validation metrics.
  - `docs/architecture/01_stage1_timestep_correspondence_v2r.md`: Stage-1 upgrade specification for the timestep-based Vid2Robot correspondence awareness module (`Vid2RobotCrossAttention`) on top of the baseline.

## Configuration Hierarchy
- Keep configs concise by inheriting shared entries via `deepcopy`:
  `va_robotwin_cfg` + `zerowam_train_cfg` (`enable_mcp=True`) → `wan_va/configs/va_robotwin_train_cfg.py` (no-ICL base) → `wan_va/configs/va_robotwin_icl_train_cfg.py` (ICL).
- Prefer CLI flags (`wan_va/train.py` / `script/run_robotwin_train.sh`) over editing config files for per-run or hardware-specific overrides.

## Training Hardware Rules
- **2-PPU local node (`PPU-ZW810E 96 GiB`):** Use `--local`, and pass `--offload-optimizer-state` when needed for VRAM headroom.
- **16-PPU / 32-PPU Aliyun DLC:**
  - Keep `offload_optimizer_state=False` (default; do not enable CPU offload).
  - Target global batch size **64** with `--batch-size 1`: use `--gradient-accumulation-steps 4` for 16 PPUs and `--gradient-accumulation-steps 2` for 32 PPUs.
  - **Always disable W&B (`--disable-wandb`)** on Aliyun DLC (W&B does not work on that platform).
- Preserve `load_worker=4` and `sync_each_microbatch=False` defaults for throughput; remember `load_worker` and `world_size` must match when resuming a checkpoint.
