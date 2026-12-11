# Level 0 (Baseline): Zero-WAM ICL Network Architecture (`WanICLTransformer3DModel`)

- **Hierarchy Level:** `00` (Baseline — Current Active Model)
- **Status:** Implemented & Active in training (`wan_va/train.py`) and RoboTwin inference (`wan_va/wan_va_server.py`)
- **Primary Implementation:** `wan_va/modules/icl_model.py` (with shared embeddings/RoPE in `wan_va/modules/model.py`)

> **Purpose for AI Agents:** This document is the canonical baseline reference for the Zero-WAM ICL architecture. Higher-numbered files in `docs/architecture/` record incremental architectural upgrades as deltas on top of this document.

---

## 1. End-to-End Architecture Overview

`WanICLTransformer3DModel` is a 30-layer **Dual-Expert (MoE) DiT / Flow-Matching Transformer** operating over precomputed Wan 3D-VAE video latents, normalized robot actions, and frozen UMT5-XXL language instruction embeddings. During training, it uses **Temporal-Forcing** (`batch_size = 1` per rank on full variable-length episodes) plus **Multi-Chunk Prediction (MCP)** auxiliary future-video heads.

```mermaid
flowchart TD
    subgraph Inputs["Raw Modality Inputs (RoboTwin ICL)"]
        V_tgt["Target Video Latents: B x 48 x Fq x 14 x 54 (3 views, 189 patches/frame)"]
        V_icl["ICL Demo Video Latents: B x 48 x Fd x 20 x 30 (cam_high, 150 patches/frame)"]
        A_tgt["Target Actions: B x 30 x Fq x 16 x 1 (16 active EEF ch, 16 tokens/frame)"]
        T_emb["Frozen UMT5 Text: B x 512 x 4096 (Target) + B x 512 x 4096 (Demo)"]
        T_step["Diffusion Timesteps: video t_v, action t_a"]
    end

    subgraph Adapters["Upfront Modality Adapters (All Aligned to Dim = 3072)"]
        P_mlp["patch_embedding_mlp: Linear(192 -> 3072)"]
        A_mlp["action_embedder: Linear(30 -> 3072)"]
        Txt_mlp["condition_embedder.text_embedder: PixArtAlphaTextProjection(4096 -> 3072 -> 3072)"]
        Time_v["condition_embedder (video AdaLN: 6 x 3072)"]
        Time_a["condition_embedder_action (action AdaLN: 6 x 3072)"]
    end

    V_tgt --> P_mlp
    V_icl --> P_mlp
    A_tgt --> A_mlp
    T_emb --> Txt_mlp
    T_step --> Time_v
    T_step --> Time_a

    subgraph Backbone["30 x WanICLTransformerBlock (MoE Video + Action Experts)"]
        Attn1["attn1: Joint Multimodal Self-Attention (3D RoPE, KV-cached, AdaLN mod 0..2)"]
        Attn2["attn2: Cross-Attention to Text (Shared Text K/V, No RoPE, No AdaLN, No Cache)"]
        FFN["ffn (Video) / action_ffn (Action): 3072 -> 14336 -> 3072 (AdaLN mod 3..5)"]
        Attn1 --> Attn2 --> FFN
    end

    P_mlp --> Attn1
    A_mlp --> Attn1
    Time_v -.-> Attn1
    Time_a -.-> Attn1
    Txt_mlp -->|"Read-only encoder_hidden_states (all 30 layers)"| Attn2

    subgraph Heads["Output Heads & Training-Only Auxiliary Branches"]
        V_out["norm_out + proj_out(3072 -> 192) -> Target Video Velocity"]
        A_out["action_norm_out + action_proj_out(3072 -> 30) -> Target Action Velocity"]
        MCP["4 x MCP Blocks (Training Only, collects layers 3,11,19,29) -> Future Video Velocities"]
    end

    FFN --> V_out
    FFN --> A_out
    Backbone -->|"Layers 3, 11, 19, 29"| MCP
```

---

## 2. Verified Checkpoint Configuration

Verified from `/mnt/oss_models/va_wam_icl/zero-wam/runs/robotwin_icl_dlc_32ppu_bs64_20261130/checkpoints/checkpoint_step_2500/transformer/config.json` and `wan_va/modules/icl_model.py:603-676`:

| Parameter | Value | Notes |
|---|---|---|
| `_class_name` | `WanICLTransformer3DModel` | Active ICL model (`use_icl_model = True`) |
| `num_layers` | `30` | Backbone `WanICLTransformerBlock` count |
| `num_attention_heads` × `attention_head_dim` | `24 × 128 = 3072` | Shared attention `inner_dim` |
| `action_inner_dim` | `3072` | Matches `inner_dim` (AdaLN `condition_embedder_action` expects `inner_dim * 6`) |
| `ffn_dim` / `action_ffn_dim` | `14336` / `14336` | Separate MoE FFN weights for video and action |
| `in_channels` / `out_channels` | `48` / `48` | Wan 3D-VAE latent channel count |
| `patch_size` | `(1, 2, 2)` | Video patch dim = `48 × 1 × 2 × 2 = 192` |
| `action_dim` | `30` | 16 active RoboTwin EEF channels (`0..6, 28, 7..13, 29`) |
| `text_dim` | `4096` | Frozen UMT5-XXL hidden dimension |
| `attn_moe` / `fully_share` | `True` / `False` | Separate video/action experts required by released checkpoints |
| `attn_window` | `64` | Sliding temporal frame-ID window (`[4, 64]` sampled during training) |
| `enable_mcp` | `True` | `num_mcp_modules = 4`, `mcp_blocks_per_group = 1`, `mcp_hidden_collect_layers = [3, 11, 19, 29]` |

---

## 3. Input Streams, Token Counts, and Dimension Alignment

Raw input dimensions differ across all modalities (`192` video patch, `30` action, `4096` text), and upfront adapters align every stream to **`3072`** before entering the Transformer blocks:

| Stream | Raw Input Shape | Pre-Adapter Layout & Sampling Rate | Upfront Adapter | Post-Adapter Dim | Tokens / Latent Frame |
|---|---|---|---|---:|---:|
| **Target Video** (`target_noisy_hs`, `target_clean_hs`) | `[1, 48, Fq, 14, 54]` | 3 views (`cam_high`, `cam_left_wrist`, `cam_right_wrist`) each `224×288` $\to$ VAE `14×18` stitched along width; `50 fps` stride `4` = `12.5 fps` $\xrightarrow{\div 4\text{ VAE}}$ `~3.125` latent fps (`~9–12` latent frames) | `patch_embedding_mlp`: `Linear(192, 3072)` (`icl_model.py:643`) *(legacy `patch_embedding` Conv3d kept unused for checkpoint compatibility)* | `3072` | `7 × 27 = 189` (`63` per view) |
| **ICL Demo Video** (`icl_hs`, optional) | `[1, 48, Fd, 20, 30]` | Single `cam_high` view `320×480` $\to$ VAE `20×30`; `icl_fps = 12` $\xrightarrow{\div 4\text{ VAE}}$ `3.0` latent fps (`~9–12` latent frames); RoPE `h_shift = 24`, `timesteps = 0` | Shared `patch_embedding_mlp`: `Linear(192, 3072)` | `3072` | `10 × 15 = 150` |
| **Target Action** (`action_noisy_hs`, `action_clean_hs`) | `[1, 30, Fq, 16, 1]` | 16 active RoboTwin relative EEF dims mapped into 30 channels; 16 action steps per latent frame (`actions_mask` masks loss) | `action_embedder`: `Linear(30, 3072)` (`icl_model.py:651-653`) | `3072` | `16` |
| **Text Embeddings** (`target_text_emb`, `icl_text_emb`) | `[1, 512, 4096]` (or `[1, 1024, 4096]` with ICL) | Frozen `UMT5EncoderModel`, post-truncated to actual length & zero-padded to `512` tokens (`wan_va_server.py:120-165`); offline-cached during training | `condition_embedder.text_embedder`: `PixArtAlphaTextProjection(4096 → 3072 → 3072)` (`model.py:222-224`) | `3072` | `512` per prompt (context-only) |
| **Alignment Padding** (`hs_pad`) | `[1, P, 3072]` | Zero-padded to next multiple of `128` for FlexAttention kernels; all metadata IDs = `-1` | — | `3072` | `128 - (L % 128)` |

> **Subtlety:** `self.condition_embedder_action = deepcopy(self.condition_embedder)` (`icl_model.py:661`) is used only for action AdaLN timestep embeddings; `condition_embedder_action.text_embedder` is never called. Both video and action cross-attend to `self.condition_embedder.text_embedder(text_emb)`.
> **Proprioception / State:** There is no separate state token stream; `observation.state` is only used during action pre/post-processing (`wan_va/dataset/robotwin_action.py`).

---

## 4. Inside `WanICLTransformerBlock` (`attn1`, `attn2`, `ffn`)

Every backbone block (`icl_model.py:437-594`) executes three sub-layers in order:

```text
hs_latent, hs_action
  ├─► (1) AdaLN norm1 (shift, scale) ─► attn1 (Joint Self-Attention, 3D RoPE, KV-cached) ─► + gate * out
  ├─► (2) Affine FP32LayerNorm norm2 (NO AdaLN) ─► attn2 (Text Cross-Attention, NO RoPE, NO Cache) ─► + out
  └─► (3) AdaLN norm3 (shift, scale) ─► ffn / action_ffn ─► + gate * out
```

### 4.1 `attn1` — Joint Multimodal Self-Attention (`WanICLAttention`, `cross_attention_dim_head = None`)
- **MoE projections (`icl_model.py:271-291`):**
  - Video stream: `to_q`, `to_k`, `to_v`, `to_out`, `norm_q`, `norm_k` (`RMSNorm(3072)`).
  - Action stream: `action_to_q`, `action_to_k`, `action_to_v`, `action_to_out`, `action_norm_q`, `action_norm_k`.
  - All streams are concatenated into one FlexAttention call: `[target_noisy_v, target_clean_v, icl_demo_v, action_noisy, action_clean, pad]`.
- **3D RoPE (`WanRotaryPosEmbed`):** Applied to `query` and `key`. ICL demo tokens have spatial height offset `h_shift = 24` (`icl_rope_h = 24`) to avoid colliding with target video coordinates.
- **Temporal-Forcing Chunk IDs (`icl_model.py:1070-1075`):**
  - `target_frame_ids = (target_grid[0] // chunk_size) * 2` (even: `0, 2, 4, ...`)
  - `action_frame_ids = (action_grid[0] // chunk_size) * 2 + 1` (odd: `1, 3, 5, ...`)
  - Because `2k < 2k + 1`, noisy actions of chunk $k$ attend to clean video of the **same chunk $k$**.
- **Training Visibility Matrix (`ICLAttentionBackend.build_training_self_mask`, `icl_model.py:106-186`):**

| Query Stream | Can Attend To in `attn1` | Blocked From |
|---|---|---|
| **Target Clean Video** (`noise=1, type=0, icl=0`) | Clean target tokens with `kv_frame <= q_frame` (in window) + **Full ICL Demo** (no window limit) | All noisy tokens |
| **Target Noisy Video** (`noise=0, type=0, icl=0`) | Clean target tokens with `kv_frame < q_frame` (in window) + same-chunk noisy (`kv_frame == q_frame`) + **Full ICL Demo** | Clean tokens of same/future chunk (`>= q_frame`) |
| **ICL Demo Video** (`noise=1, type=0, icl=1`) | **ICL Demo only** (bidirectional within demo) | All target video & action tokens |
| **Target Clean Action** (`noise=1, type=1, icl=0`) | Clean target tokens with `kv_frame <= q_frame` (in window) | All noisy tokens + **ICL Demo** |
| **Target Noisy Action** (`noise=0, type=1, icl=0`) | Clean target tokens with `kv_frame < q_frame` (incl. same-chunk clean video $2k < 2k+1$) + same-chunk noisy | Clean tokens `>= q_frame` + **ICL Demo** |

### 4.2 `attn2` — Text Cross-Attention (`WanICLAttention`, `cross_attention_dim_head = 128`)
- **MoE queries & outputs, shared text K/V (`icl_model.py:282-295, 325-350`):**
  - Video queries: `norm_q(to_q(hs_latent))` $\to$ `to_out`.
  - Action queries: `action_norm_q(action_to_q(hs_action))` $\to$ `action_to_out`.
  - Text keys/values (shared): `norm_k(to_k(encoder_hidden_states))`, `to_v(encoder_hidden_states)` (`action_to_k/v/norm_k` are aliases to `to_k/v/norm_k` for checkpoint state-dict compatibility).
- **No AdaLN, no RoPE, no KV caching:** Uses affine `FP32LayerNorm` (`norm2` / `action_norm2`) and unweighted residual addition (`hs += cross_out`).
- **Sequence Isolation Mask (`ICLAttentionBackend.build_cross_mask`, `icl_model.py:188-209`):**
  - Enforces `query_seq_ids[q_idx] == encoder_seq_ids[kv_idx]`.
  - Target video (noisy & clean), target action (noisy & clean), and MCP branches (`cross_seq_id = 0`) attend **only** to `target_text_emb` (`encoder_seq_id = 0`).
  - ICL demo video (`cross_seq_id = 1`) attends **only** to `icl_text_emb` (`encoder_seq_id = 1`).
  - Alignment padding (`-1`) attends to nothing.
- **Cross-Layer Propagation into `attn1`:** Although `attn1` never receives `text_emb` directly, from layer $l \ge 1$ onward its hidden states carry text conditioning accumulated by layers $0 \dots l-1$'s `attn2` (and cached K/V during inference).

---

## 5. Multi-Chunk Prediction (MCP) Auxiliary Heads

Defined in `icl_model.py:678-718, 872-1002` (training-only; dropped at inference via `disable_mcp = True`):
- Collects `[target_noisy, target_clean]` video hidden states from backbone layers `[3, 11, 19, 29]`, fuses them with `mcp_mlp_hidden` (`4 * 3072 → 3072 → 3072`), and runs **4 independent 1-block `WanICLTransformerBlock` modules** predicting shifted future video chunks at chunk offsets `[1, 3, 5, 7]` (`future_chunk_stride = 2`).
- Each MCP block pairs fused future noisy video + clean video + backbone `hs_action` (no ICL demo) and cross-attends to `target_text_emb` (`cross_seq_id = 0`).

---

## 6. Training Pipeline & Regularization

Implemented in `wan_va/train.py`, `wan_va/training_runtime.py`, and `wan_va/configs/zerowam_train_config.py`:
- **Frozen encoders / Full Transformer fine-tuning:** VAE and UMT5 are frozen (precomputed on disk); all Transformer parameters are trained (`requires_grad_(True)`) with FSDP2 (`wan_va/distributed/fsdp.py`), BF16 mixed precision, and FP32 AdamW (`lr = 1e-5`, `betas = (0.9, 0.95)`, `weight_decay = 0.01`, `warmup_steps = 200`, `max_norm = 1.0`).
- **Rectified Flow-Matching Objective (`train.py:621-728`):**
  $$x_\sigma = (1 - \sigma) x + \sigma \epsilon, \qquad v^* = \epsilon - x$$
  $$\mathcal{L} = \mathcal{L}_{\text{video}} + \mathcal{L}_{\text{action}} + 0.5\,\mathcal{L}_{\text{MCP1}} + 0.25\,\mathcal{L}_{\text{MCP2}} + 0.15\,\mathcal{L}_{\text{MCP3}} + 0.1\,\mathcal{L}_{\text{MCP4}}$$
  - SNR shifts: video `5.0`, action `1.0`, MCP `10.0`.
  - `video_loss_reweight = True` (Gaussian bell timestep weights), `action_loss_reweight = False` (masked by `actions_mask`).
  - No auxiliary text/contrastive loss: language instruction following is learned purely by backpropagating video, action, and MCP velocity losses through `attn2` and `text_embedder`.
- **Conditioning Dropout & Noise Perturbation:**
  - `droptext_target = 0.4`: replaces `target_text_emb` with `wan_va/assets/empty_text_emb.pt` (disabled in validation: `cfg_prob = 0.0`).
  - `drop_icl = 0.1`: drops both `icl_latents` and `icl_text_emb` together (enables `ICL_CFG` and forces target instruction following without demo; `1.0` in `no_icl` runs).
  - `noisy_img_prob = 0.5`: adds random diffusion noise (`[0, 1]`) to `target_clean` video condition; condition action (`0.0`) and ICL demo (`t = 0`) stay clean.
- **Data Pairing (`script/prepare_robotwin_training.py`):**
  - 43 training RoboTwin tasks (`1,935` train pairs, `215` held-out validation pairs; 7 zero-shot evaluation tasks excluded), pairing each full robot episode with a distinct same-task robot demonstration from `robotwin_demo/icl_demo_train`.

---

## 7. Streaming Inference Lifecycle (`VA_Server`)

In `wan_va/wan_va_server.py` + `evaluation/robotwin/eval_policy_client_openpi.py`, `VA_Server.infer(obs)` is the single WebSocket RPC entry point driven in 3 phases per episode:

1. **Episode Start (`reset = True`, `eval_policy_client_openpi.py:653-657` $\to$ `wan_va_server.py:1162-1176`):**
   - Calls `_reset()` $\to$ `_reset_icl()` $\to$ `_cache_icl_context()`.
   - Clears old caches, encodes target `prompt` with UMT5, and runs the full ICL demonstration once through all 30 blocks (`update_cache = 1`, `text_emb = icl_text_emb`) to store persistent `ICL_CACHE_TYPE = 2` K/V entries in every block's `attn1`.
   - **CFG Note (`wan_va_server.py` `resolve_icl_conditioning`):** `use_icl` (demo cache) and `use_target_text` (real `prompt` vs `empty_text_emb`, default `True`) are explicit booleans. `use_icl_cfg = use_icl and icl_guidance_scale > 1.0` (`ICL_CFG = 5`) and `target_text_cfg_active = (not use_icl_cfg) and use_target_text and target_text_guidance_scale > 1.0` (`TARGET_TEXT_CFG = 1`) are mutually exclusive for video (actions never use CFG). Negative scales are rejected; disable target prompt conditioning explicitly via `use_target_text = False` (`USE_TARGET_TEXT=0`).
2. **Chunk Generation (`reset = False, compute_kv_cache = False`, `wan_va_server.py:753-863`):**
   - Runs `50` video denoising steps (at `chunk_idx == 0`, frame `0` is clamped to clean `self.init_latent` at `t = 0`), caching the predicted video chunk (`PREDICTION_CACHE_TYPE = 1`) on the final `t = 0` pass.
   - Runs `50` action denoising steps (`mode = "forward_action_only"`, reading cached video K/V), returning the post-processed action chunk.
3. **Post-Execution Observation Update (`compute_kv_cache = True`, `wan_va_server.py:865-901`):**
   - Drops temporary `PREDICTION_CACHE_TYPE` entries, encodes the real executed camera observations, and appends clean video + action K/V as `OBSERVATION_CACHE_TYPE = 0` while preserving persistent `ICL_CACHE_TYPE = 2` entries for the entire episode (`clear_prediction_cache`, `icl_model.py:748-762`).

### 7.1 Conditioning & CFG Truth Table (`resolve_icl_conditioning`)

All video-stream conditioning combinations are controlled by four orthogonal parameters (`use_icl` / `USE_ICL`, `icl_guidance_scale` / `ICL_CFG`, `use_target_text` / `USE_TARGET_TEXT`, and `target_text_guidance_scale` / `TARGET_TEXT_CFG`; both guidance scales must be $\ge 0$):

**Dual-Branch CFG Combinations** ($v = v_{\text{uncond}} + s \cdot (v_{\text{cond}} - v_{\text{uncond}})$):

| `use_icl` | `icl_guidance_scale` (`ICL_CFG`) | `use_target_text` | `target_text_guidance_scale` (`TARGET_TEXT_CFG`) | Active CFG (scale $s$) | Branch 0 ($v_{\text{cond}}$, `seq_id = 0`) | Branch 1 ($v_{\text{uncond}}$, `seq_id = 1`) |
|---|---|---|---|---|---|---|
| `True` | `> 1.0` | `True` | `>= 0` | ICL CFG (`ICL_CFG`) | Demo + prompt | No demo + prompt |
| `True` | `> 1.0` | `False` | `>= 0` | ICL CFG (`ICL_CFG`) | Demo + empty text | No demo + empty text |
| `True` | `<= 1.0` | `True` | `> 1.0` | Text CFG (`TARGET_TEXT_CFG`) | Demo + prompt | No demo + empty text |
| `False` | any (`>= 0`) | `True` | `> 1.0` | Text CFG (`TARGET_TEXT_CFG`) | No demo + prompt | No demo + empty text |

**Single-Branch Combinations (No CFG, `seq_id = 0` only):**

| `use_icl` | `icl_guidance_scale` (`ICL_CFG`) | `use_target_text` | `target_text_guidance_scale` (`TARGET_TEXT_CFG`) | Single Branch (`seq_id = 0`) |
|---|---|---|---|---|
| `True` | `<= 1.0` | `True` | `<= 1.0` | Demo + prompt |
| `True` | `<= 1.0` | `False` | `>= 0` | Demo + empty text |
| `False` | any (`>= 0`) | `True` | `<= 1.0` | No demo + prompt |
| `False` | any (`>= 0`) | `False` | `>= 0` | No demo + empty text |

> **Note:** When `use_icl = True`, `icl_guidance_scale <= 1.0`, `use_target_text = True`, and `target_text_guidance_scale > 1.0`, Branch 1 (`seq_id = 1`) cannot attend to the persistent ICL cache (`seq_id = 0`), so Text CFG effectively drops both demo and prompt in the unconditional branch. Actions always run single-branch (`seq_id = 0`, no CFG).

---

## 8. Verified Baseline Reference Metrics (RoboTwin ICL)

Baseline run without Vid2Robot correspondence module:
- **Run directory:** `/mnt/oss_models/va_wam_icl/zero-wam/runs/robotwin_icl_dlc_32ppu_bs64_20261130`
- **Reference checkpoint:** `/mnt/oss_models/va_wam_icl/zero-wam/runs/robotwin_icl_dlc_32ppu_bs64_20261130/checkpoints/checkpoint_step_2500`
- **Validation set:** 215 held-out RoboTwin episodes (`validation.jsonl`, `drop_icl = 0.0`, `cfg_prob = 0.0`, `frame_chunk_size = 2`, `attn_window = 64`):

| Step | Episodes | `video_loss` | `action_loss` | `mcp_depth_1` | `mcp_depth_2` | `mcp_depth_3` | `mcp_depth_4` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 215 | `0.203217` | `0.003106` | `0.317969` | `0.340473` | `0.210193` | `0.154069` |
| 1000 | 215 | `0.198866` | `0.002912` | `0.311717` | `0.333941` | `0.205839` | `0.150198` |
| 1500 | 215 | `0.196692` | `0.002706` | `0.307962` | `0.330045` | `0.203804` | `0.148680` |
| 2000 | 215 | `0.195466` | `0.002649` | `0.305351` | `0.326974` | `0.201693` | `0.146832` |
| **2500** | **215** | **`0.195018`** | **`0.002602`** | **`0.303719`** | **`0.324740`** | **`0.199901`** | **`0.145934`** |

---

## 9. Source File Map

| Component | File Path |
|---|---|
| Active ICL Transformer (`WanICLTransformer3DModel`, `WanICLTransformerBlock`, `WanICLAttention`, `ICLAttentionBackend`) | `wan_va/modules/icl_model.py` |
| Shared Embeddings & RoPE (`WanTimeTextImageEmbedding`, `WanRotaryPosEmbed`) + legacy non-ICL model | `wan_va/modules/model.py` |
| Model loaders & streaming VAE wrapper | `wan_va/modules/utils.py` |
| Training loop, noise/dropout prep, flow-matching loss, CLI | `wan_va/train.py` |
| Validation loop, DCP checkpoints, BF16 safetensors export, resume contract | `wan_va/training_runtime.py` |
| FSDP2 sharding & activation checkpointing | `wan_va/distributed/fsdp.py` |
| Inference server (`VA_Server`, UMT5 encoding, ICL caching, CFG) | `wan_va/wan_va_server.py` |
| RoboTwin evaluation client (`reset=True` / rollout / `compute_kv_cache=True`) | `evaluation/robotwin/eval_policy_client_openpi.py` |
| Paired ICL latent dataset & manifest loader | `wan_va/dataset/icl_lerobot_latent_dataset.py`, `wan_va/dataset/lerobot_latent_dataset.py` |
| Training configs & launcher | `wan_va/configs/va_robotwin_train_cfg.py`, `wan_va/configs/va_robotwin_icl_train_cfg.py`, `script/run_robotwin_train.sh` |
