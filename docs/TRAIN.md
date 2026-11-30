# Robotwin Training Guide & Tactics

This document is the canonical reference for Robotwin post-training configuration, hardware-specific tuning, and launch commands on this branch.

---

## 1. Configuration Hierarchy

Configs are plain Python `EasyDict` objects composed via `deepcopy` so child configs only override what differs:

```text
va_robotwin_cfg + zerowam_train_cfg (enable_mcp=True, MCP hyperparameters)
  └── wan_va/configs/va_robotwin_train_cfg.py      # no-ICL base: shared paths, optimizer, runtime defaults
        └── wan_va/configs/va_robotwin_icl_train_cfg.py  # ICL: use_icl=True, drop_icl=0.1, human_latent_path
```

Registered in `wan_va/configs/__init__.py`:
- `VA_CONFIGS`: `robotwin_train`, `robotwin_icl_train`
- `TRAIN_DATASET_CONFIGS`: `robotwin`, `robotwin_icl`

**Principle:** Keep config files minimal and environment-agnostic; override per-run or hardware-specific settings (steps, gradient accumulation, optimizer offload, W&B) through CLI flags rather than editing config files.

---

## 2. Performance & Memory Tactics

Shared defaults in `wan_va/configs/va_robotwin_train_cfg.py` (inherited by `va_robotwin_icl_train_cfg.py`):

| Setting | Default | Rationale |
|---|---:|---|
| `enable_mcp` | `True` | Always train video, action, and MCP branches together (inherited from `zerowam_train_config.py`). |
| `load_worker` | `4` | Async CPU DataLoader workers per rank so `.pth` latent I/O overlaps with GPU compute. |
| `sync_each_microbatch` | `False` | Only synchronize FSDP gradients on the final microbatch of each accumulation window. |
| `offload_optimizer_state` | `False` | Keep sharded FP32 AdamW moments on GPU for multi-node DLC runs (avoids host↔device copy overhead). |
| `enable_wandb` | `False` | Safe default for offline clusters; local metrics are always written to `train_metrics.jsonl` and `validation.jsonl`. |
| `learning_rate` | `1e-5` | Post-training LR (`warmup_steps=200`, `max_norm=1.0`, `weight_decay=0.01`). |

### Hardware Profiles

Effective global batch size formula:
`global_batch_size = world_size × batch_size × gradient_accumulation_steps`

| Environment | PPUs | `batch_size` | `gradient_accumulation_steps` | Global BS | `offload_optimizer_state` | W&B |
|---|---:|---:|---:|---:|---|---|
| Local node (`PPU-ZW810E 96 GiB`) | 2 | `1` | `1` (or `4` for eff. BS 8) | 2 (or 8) | **`True` via `--offload-optimizer-state`** when needed for 96 GiB headroom | Optional (`--enable-wandb` / `--disable-wandb`) |
| Aliyun DLC (16 PPUs, e.g. 2×8) | 16 | `1` | **`4`** | **64** | **`False`** (config default; no offload needed) | **Disabled (`--disable-wandb`)** |
| Aliyun DLC (32 PPUs, e.g. 4×8) | 32 | `1` | **`2`** | **64** | **`False`** (config default; no offload needed) | **Disabled (`--disable-wandb`)** |

> **Aliyun DLC notes:**
> - **Always disable W&B (`--disable-wandb`)** on Aliyun DLC—W&B does not work in that environment. Monitor training via `<save_root>/train_metrics.jsonl` and `<save_root>/validation.jsonl`.
> - DLC supplies node-level `MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, `RANK`, and `NPROC_PER_NODE`. `script/run_robotwin_train.sh` translates them into `torchrun` flags and unsets node-level `RANK`/`WORLD_SIZE`/`LOCAL_WORLD_SIZE` before spawning workers.
> - Do not invoke `script/run_robotwin_train.sh` from inside an existing `torchrun` worker (`LOCAL_RANK` must be unset).

---

## 3. Canonical Training Commands

All commands run from the repository root via `script/run_robotwin_train.sh`.
- First positional argument selects the variant: `icl` (default) or `no_icl`.
- Add `--dry-run` to print the resolved `torchrun` command without starting training.

### 3.1 Local 2-PPU Node

Use `--offload-optimizer-state` on 2×96 GiB PPUs when full-length clips + MCP exceed VRAM without offloading:

```bash
# ICL on 2 local PPUs (with optimizer moment CPU offload)
RUN_NAME=robotwin_icl_local_2ppu \
NPROC_PER_NODE=2 \
bash script/run_robotwin_train.sh icl --local \
  --num-steps 20 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --offload-optimizer-state \
  --disable-wandb

# No-ICL baseline on 2 local PPUs
RUN_NAME=robotwin_no_icl_local_2ppu \
NPROC_PER_NODE=2 \
bash script/run_robotwin_train.sh no_icl --local \
  --num-steps 20 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --offload-optimizer-state \
  --disable-wandb
```

*(Omit `--offload-optimizer-state` on 2 PPUs if your run fits comfortably within 96 GiB and you want faster optimizer steps.)*

### 3.2 Aliyun DLC — 16 PPUs (Global Batch Size = 64)

`16 PPUs × batch_size 1 × gradient_accumulation_steps 4 = 64`; `offload_optimizer_state` stays `False`:

```bash
# ICL (16 PPUs, BS=64)
RUN_NAME=robotwin_icl_dlc_16ppu_bs64 \
bash script/run_robotwin_train.sh icl --dlc \
  --num-steps 2500 \
  --batch-size 1 \
  --gradient-accumulation-steps 4 \
  --save-interval 500 \
  --validation-interval 500 \
  --validation-max-batches 0 \
  --disable-wandb

# No-ICL (16 PPUs, BS=64)
RUN_NAME=robotwin_no_icl_dlc_16ppu_bs64 \
bash script/run_robotwin_train.sh no_icl --dlc \
  --num-steps 2500 \
  --batch-size 1 \
  --gradient-accumulation-steps 4 \
  --save-interval 500 \
  --validation-interval 500 \
  --validation-max-batches 0 \
  --disable-wandb
```

### 3.3 Aliyun DLC — 32 PPUs (Global Batch Size = 64)

`32 PPUs × batch_size 1 × gradient_accumulation_steps 2 = 64`; `offload_optimizer_state` stays `False`:

```bash
# ICL (32 PPUs, BS=64)
RUN_NAME=robotwin_icl_dlc_32ppu_bs64 \
bash script/run_robotwin_train.sh icl --dlc \
  --num-steps 2500 \
  --batch-size 1 \
  --gradient-accumulation-steps 2 \
  --save-interval 500 \
  --validation-interval 500 \
  --validation-max-batches 0 \
  --disable-wandb

# No-ICL (32 PPUs, BS=64)
RUN_NAME=robotwin_no_icl_dlc_32ppu_bs64 \
bash script/run_robotwin_train.sh no_icl --dlc \
  --num-steps 2500 \
  --batch-size 1 \
  --gradient-accumulation-steps 2 \
  --save-interval 500 \
  --validation-interval 500 \
  --validation-max-batches 0 \
  --disable-wandb
```

---

## 4. Checkpointing & Resume Gotchas

Enforced in `wan_va/training_runtime.py`:
- **Strict resume contract:** Resuming with `--resume-from <checkpoint_dir>` requires the same `world_size`, `load_worker`, query manifest checksums (`data_signature`), and optimizer/sampling settings (`learning_rate`, `warmup_steps`, `beta1`, `beta2`, `weight_decay`, `gradient_accumulation_steps`, `batch_size`, `drop_icl`, `droptext_target`, `frame_chunk_size`, `attn_window`, `use_icl`, `seed`).
- **RNG determinism on resume:** `load_worker=4` overlaps I/O with training but worker-prefetch RNG is not bit-exact across resume boundaries; set `--load-worker 0` only when exact post-resume dropout replay is required.
- **Verification before launch:** Run with `--dry-run` (and `python -m pytest tests/test_robotwin_train_launcher.py tests/test_training_alignment.py -q` after config/script edits) before submitting multi-node DLC jobs.
