"""Continuous progress flow supervision at real observation boundaries."""
import torch


def materialize_gradient_norm(total_norm):
    """FSDP2 returns a partial norm; decisions/logs need the global scalar."""
    from torch.distributed.tensor import DTensor
    return total_norm.full_tensor() if isinstance(total_norm, DTensor) else total_norm


def masked_mean(values, mask):
    """Average only valid scalar elements (including broadcast channels)."""
    mask = torch.broadcast_to(mask.to(device=values.device, dtype=torch.bool), values.shape)
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def observation_boundaries(num_frames, chunk_size, device=None):
    """Match deployment: frame 0 is observed; each later chunk sees start-1.

    Include the final observation as an extra progress-only target when needed.
    Deduplicate the initial boundary for single-frame chunks.
    """
    if num_frames < 1 or chunk_size < 1:
        raise ValueError('Progress requires positive frame and chunk counts')
    starts = torch.arange(0, num_frames, chunk_size, device=device)
    current = (starts - 1).clamp_min(0)
    boundaries, inverse = torch.unique_consecutive(current, return_inverse=True)
    mapping = inverse[torch.arange(num_frames, device=device) // chunk_size]
    if boundaries[-1] != num_frames - 1:
        boundaries = torch.cat([boundaries, boundaries.new_tensor([num_frames - 1])])
    return boundaries, mapping


def prepare_progress(batch, chunk_size, scheduler, condition_noise_std=0.0):
    """Noisy scalar branch + teacher-forced video condition; keep them separate."""
    progress = batch['progress'].float()
    if progress.ndim != 2 or not torch.isfinite(progress).all():
        raise ValueError('Expected finite progress labels [batch, latent_frames]')
    if torch.any((progress < 0) | (progress > 1)):
        raise ValueError('Progress labels must lie in [0, 1]')
    boundaries, mapping = observation_boundaries(progress.shape[1], chunk_size, progress.device)
    clean = (2 * progress[:, boundaries] - 1).unsqueeze(-1)
    noise = torch.randn_like(clean)
    ids = torch.randint(scheduler.num_train_timesteps, (clean.shape[1],))
    timesteps = scheduler.timesteps[ids].to(progress.device)
    noisy = scheduler.add_noise(clean, noise, timesteps, t_dim=1)
    condition = clean.clone()
    if condition_noise_std < 0:
        raise ValueError('progress_condition_noise_std must be nonnegative')
    if condition_noise_std:
        condition = (condition + torch.randn_like(condition) * condition_noise_std).clamp(-1, 1)
    return {
        'noisy_progress': noisy,
        'timesteps': timesteps[None].expand(clean.shape[0], -1),
        'targets': noise - clean,
        'clean_progress': clean,
        'condition': condition,
        'valid_mask': batch['progress_mask'][:, boundaries].bool(),
        'boundary_latent_indices': boundaries,
        'frame_to_boundary': mapping,
    }


def progress_flow_loss(prediction, stream):
    valid = stream['valid_mask'].unsqueeze(-1)
    loss = masked_mean((prediction.float() - stream['targets'].float()).square(), valid)
    # This is a training-noise reconstruction diagnostic, not sampled rollout MAE.
    reconstructed = stream['noisy_progress'].float() - stream['timesteps'].unsqueeze(-1) / 1000 * prediction.float()
    error = (reconstructed.clamp(-1, 1) - stream['clean_progress']).abs() / 2
    return loss, masked_mean(error, valid)
