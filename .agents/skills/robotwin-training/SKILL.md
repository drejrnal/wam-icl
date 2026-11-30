---
name: robotwin-training
description: >-
  Runbook for configuring, dry-running, and launching Robotwin ICL / no-ICL
  training on 2-PPU local nodes or 16/32-PPU Aliyun DLC clusters. Use when the
  user asks to launch training, construct DLC commands, tune training memory or
  batch size, or debug training config and resume issues.
---

# Robotwin Training Runbook

Always consult [docs/TRAIN.md](../../../docs/TRAIN.md) as the single source of truth for full launch commands, config defaults, and checkpoint/resume rules.

## Quick Decision Checklist

1. **Select variant:** `icl` (`robotwin_icl_train` / `robotwin_icl:1.0`) or `no_icl` (`robotwin_train` / `robotwin:1.0`). Do not introduce progress variants on this branch.
2. **Match hardware profile (`batch_size=1`):**
   - **2-PPU local (`--local`):** Pass `--offload-optimizer-state` when full clips + MCP need VRAM headroom on 96 GiB PPUs.
   - **16-PPU Aliyun DLC (`--dlc`):** `--gradient-accumulation-steps 4` (global BS = 64), keep `offload_optimizer_state=False`, **pass `--disable-wandb`**.
   - **32-PPU Aliyun DLC (`--dlc`):** `--gradient-accumulation-steps 2` (global BS = 64), keep `offload_optimizer_state=False`, **pass `--disable-wandb`**.
3. **Never enable W&B on Aliyun DLC:** W&B does not work on DLC; monitor `<save_root>/train_metrics.jsonl` and `<save_root>/validation.jsonl`.
4. **Verify before running:**
   - Dry-run the launcher: `bash script/run_robotwin_train.sh <variant> --local --dry-run ...` (or with placeholder DLC env vars for `--dlc`).
   - After config/launcher edits, run `python -m pytest tests/test_robotwin_train_launcher.py tests/test_training_alignment.py -q`.
