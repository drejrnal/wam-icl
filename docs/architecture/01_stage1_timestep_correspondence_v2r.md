# Level 1 (Upgrade): Stage-1 Timestep-Based Correspondence Awareness Module (`Vid2RobotCrossAttention`)

- **Hierarchy Level:** `01` (Incremental Upgrade over [00_base_zerowam_icl.md](./00_base_zerowam_icl.md))
- **Status:** Design Locked — Ready for Implementation & Validation-Loss Verification
- **Baseline Comparison Checkpoint:** `/mnt/oss_models/va_wam_icl/zero-wam/runs/robotwin_icl_dlc_32ppu_bs64_20261130/checkpoints/checkpoint_step_2500`
- **Planned Future Level:** `02_stage2_learned_alignment_tcc.md` (Vid2Robot Path-2 auxiliary temporal alignment / learned alignment for cross-embodiment or speed-mismatched human demonstrations)

> **Purpose for AI Agents:** Read [00_base_zerowam_icl.md](./00_base_zerowam_icl.md) first for the unmodified Zero-WAM ICL architecture. This document specifies **only the architectural delta, locked hyperparameters, causal masking rules, inference caching protocol, and experiment plan** for Stage 1.

---

## 1. Motivation & Stage-1 Simplifying Assumptions

### 1.1 Vid2Robot Policy Path Adapted to Zero-WAM
Vid2Robot uses two training paths:
1. **Policy Path (used in both training & inference):** Cross-attends **robot observations seen so far** ($Q$) against the **full demonstration video** ($K, V$) to extract stage-aligned guidance, which then conditions downstream generation.
2. **Alignment Path (training-only auxiliary loss, e.g., TCC):** Aligns complete robot and demo videos when execution speeds or embodiments differ.

For **Stage 1**, we test whether the **Policy-Path cross-attention signal** directly improves Zero-WAM's video prediction (and downstream validation loss) **without Path 2 yet**, under the verified RoboTwin same-task robot-demo condition:
- Target robot latents (`robotwin_clean`): `50 fps` stride `4` = `12.5 fps` $\xrightarrow{\div 4\text{ VAE}}$ **`~3.125` latent fps** (`0.32 s` / latent frame), full episodes starting at `frame 0`.
- Paired robot demo latents (`robotwin_demo/icl_demo_train`): `icl_fps = 12` $\xrightarrow{\div 4\text{ VAE}}$ **`3.0` latent fps** (`0.33 s` / latent frame), full episodes starting at `frame 0`.
- Therefore, latent frame index $f$ naturally aligns robot progress and demo progress ~1-to-1 in physical stage, allowing **1D frame-index temporal stage embeddings** `PE(f)` to guide correspondence identically in both training and online inference (where total future rollout length $F_q$ is unknown).

### 1.3 Why This Adds Signal Beyond Native Zero-WAM `attn1`
Native `attn1` already lets target video attend to `icl_hs` (`00_base_zerowam_icl.md` §4.1), but `Vid2RobotCrossAttention` resolves three structural limitations:
1. **Clean-Observation Query vs. Noisy Diffusion Query:** At early denoising steps ($\sigma \to 1$), `target_noisy_hs` is mostly Gaussian noise and cannot visually match demo frames on its own. Stage 1 queries the full demo using **clean robot observations seen so far**, producing sharp stage-aligned guidance $Z_{\text{obs}}$ even at denoising step 0.
2. **Cross-View / 3D-RoPE Decoupling:** Native `attn1` mixes 3-camera robot patches (`7×27 = 189`/frame) with `h_shift = 24` single-camera demo patches (`10×15 = 150`/frame) under one shared 3D-RoPE softmax. Per-frame Spatial Perceiver pooling maps both into view-agnostic $M$-slot semantic summaries with explicit 1D stage embeddings.
3. **Static Caching Across 50 Inference Denoising Steps:** Clean observations and the full demo do not change while denoising a chunk, so $Z_{\text{obs}}$ (`F_obs × 16` tokens) is computed **once per chunk** and cached; each of the 50 denoising steps runs only a lightweight Stage-2 readout.

---

## 2. Architecture Delta Inside `WanICLTransformerBlock`

`Vid2RobotCrossAttention` is attached to **8 strided mid-to-deep backbone layers** `v2r_layers = (3, 7, 11, 15, 19, 23, 27, 29)` and runs **in parallel with `attn1`**, adding its gated residual directly into `attn_latent` right before Zero-WAM's AdaLN gate `latent_mod[2]`:

```mermaid
flowchart LR
    subgraph Stage1["Stage 1: Per-Frame Compression & Obs-to-Demo Alignment (Static / Cached at Infer)"]
        O_in["Clean Obs Tokens: F_obs x 189 x 3072"] --> O_perc["SpatialFramePerceiver (189 -> 16, d_v=1024) + 1D Stage PE"]
        O_perc --> O_self["Causal Obs Self-Attn (f_kv <= f_q)"]
        D_in["Full Demo Tokens: F_d x 150 x 3072"] --> D_perc["SpatialFramePerceiver (150 -> 16, d_v=1024) + 1D Stage PE"]
        O_self -->|"Q (F_obs x 16)"| CA1["Obs-to-Demo Cross-Attn (+ soft stage bias)"]
        D_perc -->|"K, V (F_d x 16)"| CA1
        CA1 --> Z_obs["Aligned Progress Tokens Z_obs: 1 x (F_obs*16) x 1024"]
    end

    subgraph Stage2["Stage 2: Causal Readout & Fusion into attn1 (Full Spatial Resolution)"]
        NormL["norm_latent: 1 x L_latent x 3072"] -->|"attn1 (existing)"| Attn1Out["attn_latent: 1 x L_latent x 3072"]
        NormL -->|"Target Video Q"| CA2["Causal Readout Cross-Attn (Q=norm_latent, K/V=Z_obs)"]
        Z_obs --> CA2
        CA2 --> OutProj["to_out: Linear(1024 -> 3072, standard init)"]
        OutProj --> Gate["Multiply by tanh(alpha), alpha init = 0"]
        Gate --> Add["attn_latent += v2r_latent (target video only; +0 for icl_hs / drop_icl / CFG seq 1)"]
        Attn1Out --> Add
        Add --> AdaLN["hs_latent += attn_latent * latent_mod[2]"]
    end
```

---

## 3. Locked Design Specification & Hyperparameters

| Hyperparameter / Design Choice | Locked Default | CLI Flag | Rationale |
|---|---|---|---|
| Enable toggle | `False` (opt-in) | `--enable-vid2robot` / `--no-enable-vid2robot` | Preserves 100% backward compatibility with baseline checkpoints & tests |
| Target layers | `(3, 7, 11, 15, 19, 23, 27, 29)` | *(model config `v2r_layers`)* | 8 strided semantic layers (aligns with MCP layers `[3, 11, 19, 29]`), low VRAM/FLOP overhead |
| Per-frame compressed tokens ($M$) | **`16`** | `--v2r-num-latents 16` | Spatial-only compression (`189 → 16` robot, `150 → 16` demo); keeps exact VAE latent frame count $F_{\text{obs}}, F_d$ |
| Bottleneck dimension ($d_v$) & heads | `1024` / `8` heads (`128` head dim) | `--v2r-dim 1024`, `--v2r-heads 8` | Compact parameter footprint (~60–80M total across 8 blocks) while matching `128` head dim |
| Readout target | **`attn_latent` only** (`v2r_inject_action = False`) | `--v2r-inject-action` (optional) | Isolates video-prediction improvement first; 1-flag ablation for direct action readout later |
| Backbone freezing | Full fine-tune (`False`) | `--v2r-freeze-backbone` (optional) | Enables isolated validation-loss verification of the new module alone before full fine-tuning |

### 3.1 Spatial Perceiver Compressor (`SpatialFramePerceiver`)
Compresses spatial patches **within each latent frame independently** (folding the frame axis $F$ into the batch axis so all frames run in parallel; temporal frame count is preserved):
```python
# x: [1, F, N_patches, 3072]   (N_patches = 189 for robot, 150 for demo)
kv = proj_in(x) + spatial_pos_emb        # [F, N_patches, 1024]  (2D spatial patch PE)
q  = learned_latents.expand(F, -1, -1)   # [F, 16, 1024]         (16 learnable query slots/frame)
z  = CrossAttn(Q=q, K=kv, V=kv)          # [F, 16, 1024]
z  = z + mlp(norm(z))                    # [F, 16, 1024]
z  = z + stage_pos_emb(frame_ids)        # [1, F * 16, 1024]     (1D sinusoidal frame-index PE)
```
Stage-1 `Obs-to-Demo Cross-Attention` optionally adds a learnable soft temporal stage-distance bias $-\lambda |f_{\text{obs}} - f_{\text{demo}}|$ ($\lambda \ge 0$, initialized to `0.0`) on attention logits so the model blends stage alignment with visual appearance matching.

### 3.2 Fusion Into `attn1` & Gradient-Safe Zero Initialization
Inside `WanICLTransformerBlock.forward` (`wan_va/modules/icl_model.py:544-560`):
```python
attn_latent, attn_action = self.attn1(
    norm_latent, norm_action, hs_pad, None, rotary_emb, update_cache, cache_name
)

if self.v2r_attn is not None:
    v2r_latent, v2r_action = self.v2r_attn(norm_latent, norm_action, v2r_meta, ...)
    if v2r_latent is not None:
        attn_latent = attn_latent + v2r_latent
    if v2r_action is not None:  # only when --v2r-inject-action is enabled
        attn_action = attn_action + v2r_action

if hs_latent is not None:
    hs_latent = (hs_latent.float() + attn_latent.float() * latent_mod[2]).to(hs_latent.dtype)
```
- **Flamingo-style gating:**
  $$\text{v2r\_latent} = \tanh(\alpha) \odot W_{\text{out}}\big(\text{ReadoutCrossAttn}(Q, K, V)\big)$$
  - **`W_out` uses standard (non-zero) initialization**, and **only $\alpha \in \mathbb{R}^{1 \times 1 \times 3072}$ is initialized to `0`**.
  - **Critical invariant:** Do **not** zero-initialize both $W_{\text{out}}$ and $\alpha$ simultaneously (which creates a zero-gradient saddle point on step 1). Zero-initializing only $\alpha$ guarantees **bit-exact step-0 equivalence** to pretrained Zero-WAM while giving $\alpha$ a non-zero gradient immediately on step 1.
- **Sharing `latent_mod[2]`:** Placing `+ v2r_latent` before `* latent_mod[2]` provides noise-level-aware AdaLN scaling for free and shares `norm_latent` scale with `attn1`.

### 3.3 Leak-Free Causal Mask (Exact Train == Inference Parity)
To prevent ground-truth leakage on frame `0`'s training MSE loss while ensuring Chunk `0` still receives Vid2Robot guidance from the clean initial observation (`self.init_latent`):
- **Clean observation tokens** (`target_clean_hs`) at frame $f_q$: attend to $Z_{f_{\text{obs}}}$ where $f_{\text{obs}} \le f_q$.
- **Noisy target video tokens** (`target_noisy_hs`) at chunk $k_q$, frame $f_q$ (chunk size $c$): attend to $Z_{f_{\text{obs}}}$ where:
  $$\big(k_q = 0 \;\land\; f_q > 0 \;\land\; f_{\text{obs}} = 0\big) \;\lor\; \big(k_q \ge 1 \;\land\; f_{\text{obs}} < k_q \cdot c\big)$$
  - When $k_q = 0, f_q = 0$: visible set is $\emptyset$ $\implies$ `0` output (**zero training leakage** on frame `0`).
  - When $k_q = 0, f_q \ge 1$: sees only $Z_0$ (clean frame `0` $\equiv$ `self.init_latent` at inference).
  - When $k_q \ge 1$: sees all completed past observation chunks $0 \dots k_q - 1$ (within `window_size`).
- **Demo & CFG masking:** `icl_hs` tokens, `drop_icl` batches (`icl is None`), and unconditional CFG branch (`seq_id = 1` under `use_icl_cfg`) receive **`+ 0`** so `ICL_CFG` automatically amplifies the Vid2Robot guidance signal.

### 3.4 Streaming Inference Caching Protocol
1. **`_cache_icl_context` (`reset = True`):** Runs the full demo through all 30 blocks; each `v2r_attn` layer compresses and caches `D` (`[1, F_d * 16, 1024]`).
2. **Chunk 0 (`_infer_icl`, `chunk_idx == 0`):** Frame `0` of `latent_input` is clean `self.init_latent` (`t = 0`). On denoising step 0, `v2r_attn` extracts clean frame `0`, computes and caches `Z_0` (`[1, 16, 1024]`), and reuses it across denoising steps `1..49` for frame $f_q \ge 1$.
3. **Post-execution (`_compute_icl_kv_cache`):** When real observation frames pass through the Transformer (`OBSERVATION_CACHE_TYPE = 0`), `v2r_attn` compresses the new clean frames, updates its causal obs cache (`O`), and appends the new aligned `Z_obs` slices.
4. **`clear_cache` / `clear_prediction_cache`:** Clears/prunes `v2r_attn` caches in lockstep with `attn1` (`ICL` demo cache persists across chunks; window pruning matches `attn_window`).

---

## 4. Planned File-Level Implementation Map

| File | Action | Summary |
|---|---|---|
| `wan_va/modules/vid2robot_attn.py` | **[NEW]** | `SinusoidalStagePosEmbed`, `SpatialFramePerceiver`, `Vid2RobotCrossAttention` (Stage 1 + Stage 2 + streaming caches) |
| `wan_va/modules/icl_model.py` | **[MODIFY]** | Register `enable_vid2robot` & `v2r_*` config args; attach `block.v2r_attn` on `v2r_layers`; fuse into `attn_latent` (and optional `attn_action`); wire `forward_train`, `_forward_stream`, and cache clearing |
| `wan_va/modules/utils.py` | **[MODIFY]** | Allow `load_transformer` to load pretrained base/checkpoint weights cleanly while freshly initializing only `v2r_attn.*` keys when `enable_vid2robot=True` |
| `wan_va/distributed/fsdp.py` | **[MODIFY]** | Wrap `block.v2r_attn` with `fully_shard` in `shard_model` when present |
| `wan_va/train.py` & `wan_va/training_runtime.py` | **[MODIFY]** | Add CLI flags (`--enable-vid2robot`, `--v2r-num-latents`, `--v2r-dim`, `--v2r-heads`, `--v2r-inject-action`, `--v2r-freeze-backbone`), backbone freezing logic, and `_resume_contract()` keys |
| `wan_va/wan_va_server.py` | **[MODIFY]** | Pass `is_initial_chunk = (self.chunk_idx == 0)` in `_prepare_icl_stream` / `_infer_icl` for Chunk-0 `Z_0` bootstrap |
| `tests/test_vid2robot_attn.py` | **[NEW]** | Unit tests: step-0 exact equivalence, strict zero-leakage perturbation test, `forward_train` $\leftrightarrow$ streaming cache parity, `drop_icl`/`use_icl_cfg` zero-masking, non-zero step-1 gate gradient |

---

## 5. Verification & Experiment Plan

### 5.1 Automated Verification
```bash
python -m pytest tests/test_vid2robot_attn.py tests/test_robotwin_train_launcher.py tests/test_training_alignment.py -q
```

### 5.2 Phase-1 Isolated Signal Check (`--v2r-freeze-backbone`)
Initialize from `/mnt/oss_models/va_wam_icl/zero-wam/runs/robotwin_icl_dlc_32ppu_bs64_20261130/checkpoints/checkpoint_step_2500` (baseline `video_loss = 0.195018`, `action_loss = 0.002602` on 215 held-out episodes) with `--enable-vid2robot --v2r-num-latents 16 --v2r-freeze-backbone`:
- At step 0, validation loss must match the baseline (`0.195018` / `0.002602`) due to zero-init $\tanh(\alpha)$.
- Monitor whether training **only** `v2r_attn` reduces validation `video_loss` (and downstream `action_loss`) below the 2500-step ICL baseline.

### 5.3 Phase-2 Full Fine-Tuning & Action-Injection Ablation
Following `docs/TRAIN.md` hardware profiles (`--local` + `--offload-optimizer-state` on 2×96 GiB PPUs; `--dlc` + `--disable-wandb` + global BS 64 on 16/32 PPUs):
1. Compare full fine-tune `icl --enable-vid2robot --v2r-num-latents 16` against baseline `robotwin_icl_dlc_32ppu_bs64_20261130` (`video_loss`, `action_loss`, `mcp_losses`, and RoboTwin rollout success rate).
2. Run 1-flag ablation adding `--v2r-inject-action` to test direct Vid2Robot conditioning on `attn_action`.
