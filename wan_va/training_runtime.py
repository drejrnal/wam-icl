"""Validation and resumable state for native Zero-WAM training."""
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions, get_state_dict, set_state_dict, get_model_state_dict,
)
from torch.utils.data import DataLoader, DistributedSampler

from .dataset import MultiICLLeRobotLatentDataset, MixedICLLeRobotLatentDataset
from .utils import logger


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])


class TrainingRuntime:
    @torch.no_grad()
    def _move_optimizer_moments(self, to_cpu):
        # Only storage location changes. FP32 moments return to the parameter's
        # device before the same fused AdamW update; scalar step counters stay put.
        if not getattr(self.config, 'offload_optimizer_state', False):
            return
        for parameter, state in self.optimizer.state.items():
            for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                if name in state:
                    state[name] = state[name].to('cpu' if to_cpu else parameter.device)

    def setup_validation(self):
        self.validation_loader = None
        if int(getattr(self.config, 'validation_interval', 0)) <= 0:
            return
        sources = []
        for source in self.config.dataset_sources:
            path = getattr(source['config'], 'validation_manifest_path', '')
            if not path:
                continue
            source = deepcopy(source)
            source['config'].icl_manifest_path = path
            source['config'].cfg_prob = 0.0
            sources.append(source)
        if not sources:
            return
        dataset = (MultiICLLeRobotLatentDataset(sources[0]['config']) if len(sources)==1
                   else MixedICLLeRobotLatentDataset(sources))
        sampler = DistributedSampler(dataset, num_replicas=self.config.world_size,
                                     rank=self.config.rank, shuffle=False, drop_last=False)
        self.validation_loader = DataLoader(dataset, batch_size=1, sampler=sampler,
                                            num_workers=0, generator=torch.Generator().manual_seed(1729))

    @torch.no_grad()
    def validate(self):
        if self.validation_loader is None:
            return
        saved_rng = rng_state()
        keys = ['drop_icl', 'frame_chunk_size', 'attn_window']
        progress_enabled = getattr(self, 'enable_progress', False)
        if progress_enabled:
            keys.append('progress_condition_noise_std')
        previous = {k:self.config[k] for k in keys}
        was_training = self.transformer.training
        self.config.update(drop_icl=0.0 if getattr(self.config, 'use_icl', True) else 1.0,
                           frame_chunk_size=2, attn_window=64)
        if progress_enabled:
            self.config.progress_condition_noise_std = 0.0
        self.transformer.eval()
        totals = torch.zeros(3 + (2 if progress_enabled else 0) + (self.config.num_mcp_modules if self.enable_mcp else 0), device=self.device, dtype=torch.float64)
        try:
            for batch_idx, batch in enumerate(self.validation_loader):
                limit = int(getattr(self.config, 'validation_max_batches', 0))
                if limit and batch_idx >= limit:
                    break
                global_idx = batch_idx*self.config.world_size+self.config.rank
                seed = int(getattr(self.config, 'validation_seed', 1729)) + global_idx
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed(seed)
                inputs = self._prepare_input_dict(self.convert_input_format(batch))
                output = self.transformer(inputs, train_mode=True)
                video, action, mcp = self.compute_loss(inputs, output)
                extra = [self.progress_loss, self.progress_denoising_mae] if progress_enabled else []
                values = torch.stack([video, action, *mcp, *extra]).double() * self.gradient_accumulation_steps
                if not torch.isfinite(values).all():
                    raise FloatingPointError('Non-finite validation loss')
                # Padded distributed samples execute the same collectives but do
                # not contribute to the episode average.
                if global_idx < len(self.validation_loader.dataset):
                    totals[:-1] += values
                    totals[-1] += 1
                if batch_idx == 0 and self.config.rank == 0:
                    folder = Path(self.config.save_root)/'validation'
                    folder.mkdir(parents=True, exist_ok=True)
                    torch.save({'step':self.step, 'sample_id':batch['icl_sample_id'],
                                'video_velocity':output[0].cpu(), 'action_velocity':output[1].cpu(),
                                'note':'Teacher-forced flow velocity diagnostic; not a free-running rollout.'},
                               folder/f'velocity_step_{self.step}.pt')
            dist.all_reduce(totals)
            metrics = (totals[:-1]/totals[-1].clamp_min(1)).cpu().tolist()
            result = {'step':self.step, 'episodes':int(totals[-1].item()),
                      'video_loss':metrics[0], 'action_loss':metrics[1], 'mcp_losses':metrics[2:] if self.enable_mcp else []}
            if progress_enabled:
                result.update(progress_flow_loss=metrics[2], progress_denoising_mae=metrics[3])
            if self.config.rank == 0:
                with (Path(self.config.save_root)/'validation.jsonl').open('a') as f:
                    f.write(json.dumps(result)+'\n')
                logger.info('Validation: %s', result)
                if getattr(self.config, 'enable_wandb', False):
                    values = {'validation/video_loss':metrics[0], 'validation/action_loss':metrics[1],
                              'validation/episodes':result['episodes']}
                    values.update({f'validation/mcp_depth_{i+1}':value for i,value in enumerate(result['mcp_losses'])})
                    if progress_enabled:
                        values.update({'validation/progress_flow_loss':metrics[2], 'validation/progress_denoising_mae':metrics[3]})
                    self.wandb.log(values, step=self.step, commit=False)
            return result
        finally:
            self.config.update(previous)
            self.transformer.train(was_training)
            restore_rng(saved_rng)

    def _data_signature(self):
        paths = [Path(s['config'].icl_manifest_path) for s in self.config.dataset_sources]
        return [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]

    def _resume_contract(self):
        keys = ['learning_rate', 'warmup_steps', 'beta1', 'beta2', 'weight_decay',
                'gradient_accumulation_steps', 'batch_size', 'drop_icl', 'droptext_target',
                'frame_chunk_size', 'attn_window', 'train_sample_limit', 'use_icl', 'seed']
        # Keep legacy contracts stable; progress runs additionally pin model and masks.
        if getattr(self.config, 'enable_progress', False):
            keys += ['enable_progress', 'enable_mcp', 'progress_loss_weight',
                     'progress_condition_noise_std', 'progress_snr_shift',
                     'noisy_img_prob', 'obs_cam_keys', 'icl_fps', 'train_sample_id',
                     'max_norm', 'skip_step_grad_norm_multiplier', 'snr_shift',
                     'action_snr_shift', 'video_loss_reweight', 'action_loss_reweight']
        return {key:getattr(self.config, key, None) for key in keys}

    def save_checkpoint(self):
        """DCP preserves FP32 master weights and optimizer; BF16 export is optional."""
        checkpoint = self.save_dir / f'checkpoint_step_{self.step}'
        checkpoint.mkdir(parents=True, exist_ok=True)
        if (checkpoint/'complete.json').exists():
            raise FileExistsError(f'Refusing to overwrite completed checkpoint {checkpoint}')
        saved_rng = rng_state()
        model, optimizer = get_state_dict(self.transformer, self.optimizer,
                                         options=StateDictOptions(cpu_offload=True))
        dcp.save({'model':model, 'optimizer':optimizer}, checkpoint_id=checkpoint/'distributed')
        del model, optimizer
        gc.collect()
        metadata = {'step':self.step, 'scheduler':self.lr_scheduler.state_dict(),
                    'rng':saved_rng, 'resume_contract':self._resume_contract(), 'epoch':self.train_loader.sampler.epoch,
                    'batch_offset':self.batch_offset, 'world_size':self.config.world_size,
                    'runtime_profile':getattr(self.config, 'runtime_profile', 'production'),
                    'load_worker':self.config.load_worker, 'data_signature':self._data_signature()}
        errors = [None] * self.config.world_size
        error = None
        try:
            torch.save(metadata, checkpoint/f'rank_{self.config.rank}.pt')
        except Exception as exc:
            error = repr(exc)
        dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError(f'Checkpoint metadata save failed: {errors}')
        if getattr(self.config, 'export_transformer', True):
            from .train import _prepare_safetensors_state_dict, _save_sharded_safetensors
            state = get_model_state_dict(self.transformer, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            error = None
            if self.config.rank == 0:
                try:
                    folder = checkpoint/'transformer'; folder.mkdir(exist_ok=True)
                    _save_sharded_safetensors(_prepare_safetensors_state_dict(state), folder)
                    config = dict(self.transformer.config); config.pop('_name_or_path', None)
                    (folder/'config.json').write_text(json.dumps(config, indent=2)+'\n')
                except Exception as exc:
                    error = repr(exc)
            del state
            errors = [error]
            dist.broadcast_object_list(errors, src=0)
            if errors[0]:
                raise RuntimeError(f'Transformer export failed: {errors[0]}')
        dist.barrier()
        errors = [None]
        if self.config.rank == 0:
            try:
                (checkpoint/'complete.json').write_text(json.dumps({'step':self.step,'world_size':self.config.world_size})+'\n')
            except Exception as exc:
                errors[0] = repr(exc)
        dist.broadcast_object_list(errors, src=0)
        if errors[0]:
            raise RuntimeError(f'Checkpoint completion marker failed: {errors[0]}')
        dist.barrier()
        restore_rng(saved_rng)
        logger.info('Saved resumable checkpoint %s', checkpoint)

    def _load_training_state(self, path):
        checkpoint = Path(path)
        if not (checkpoint/'complete.json').is_file():
            raise FileNotFoundError(f'Incomplete training checkpoint: {checkpoint}')
        metadata = torch.load(checkpoint/f'rank_{self.config.rank}.pt', map_location='cpu', weights_only=False)
        if metadata['resume_contract'] != self._resume_contract():
            raise ValueError('Resume requires unchanged optimizer and training sampling settings')
        if metadata['world_size'] != self.config.world_size or metadata['data_signature'] != self._data_signature():
            raise ValueError('Resume requires the same world size and query manifests')
        if metadata['runtime_profile'] != getattr(self.config, 'runtime_profile', 'production'):
            raise ValueError('Resume requires the same training profile')
        if metadata['load_worker'] != self.config.load_worker:
            raise ValueError('Resume requires the same loader worker count')
        model, optimizer = get_state_dict(self.transformer, self.optimizer)
        reader = dcp.FileSystemReader(checkpoint/'distributed')
        saved_layout = reader.read_metadata().planner_data
        # Adam creates state lazily. The native model has parameters unused by
        # this training route; fresh DCP placeholders must not invent entries
        # which were absent at save time. Keep strict loading for saved entries.
        saved_names = {path[2] for path in saved_layout.values()
                       if len(path) >= 4 and path[:2] == ('optimizer', 'state')}
        optimizer_names = list(optimizer['state'])
        optimizer['state'] = {name: value for name, value in optimizer['state'].items()
                              if name in saved_names}
        state = {'model':model, 'optimizer':optimizer}
        dcp.load(state, storage_reader=reader)
        for name in optimizer_names:
            state['optimizer']['state'].setdefault(name, {})
        set_state_dict(self.transformer, self.optimizer, model_state_dict=state['model'], optim_state_dict=state['optimizer'])
        self.lr_scheduler.load_state_dict(metadata['scheduler'])
        self.step = metadata['step']
        self.train_loader.sampler.set_epoch(metadata['epoch'])
        # With the prepared config (workers=0), restoring RNG after replay also
        # restores dataset dropout. Worker-prefetch RNG is not exactly resumable.
        self.train_loader_iter = iter(self.train_loader)
        for _ in range(metadata['batch_offset']):
            next(self.train_loader_iter)
        self.batch_offset = metadata['batch_offset']
        restore_rng(metadata['rng'])
        logger.info('Resumed optimizer, master weights, scheduler and step %d', self.step)
