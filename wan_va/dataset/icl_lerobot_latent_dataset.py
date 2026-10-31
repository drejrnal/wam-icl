# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""LeRobot latent dataset with one paired video ICL condition.

This loader supports one LeRobot sample and one paired human-video condition
per item.
"""

import json
import os
import re
from bisect import bisect_right
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch
from einops import rearrange
from tqdm import tqdm

from .lerobot_latent_dataset import (
    LatentLeRobotDataset,
    dataset_index_cache_path,
    dataset_index_fingerprint,
    dataset_video_keys,
    recursive_find_file,
)


_EPISODE_FILE_RE = re.compile(r"^(episode_\d{6})(?:_\d+_\d+)?(\.[^.]+)$")
ROBOTWIN_PROGRESS_CAMERAS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]


def _validate_progress_timeline(payload, label):
    """Validate the full 50 Hz episode sampled at 12.5 Hz, with its endpoint."""
    count = int(payload["original_frame_count"])
    frames = int(payload["latent_num_frames"])
    ids = torch.as_tensor(payload["frame_ids"], dtype=torch.long)
    padding = torch.as_tensor(payload["frame_padding_mask"], dtype=torch.bool)
    anchors = torch.as_tensor(payload["latent_anchor_frame_ids"], dtype=torch.long)
    if count < 2:
        raise ValueError(f"Progress requires at least two source frames: {label}")
    if ids.ndim != 1 or padding.shape != ids.shape or anchors.shape != (frames,):
        raise ValueError(f"Invalid timeline metadata shapes: {label}")
    if ids.numel() != (frames - 1) * 4 + 1 or not torch.equal(ids[::4], anchors):
        raise ValueError(f"Latent anchors do not match sampled frames: {label}")
    expected = list(range(0, count, 4))
    if expected[-1] != count - 1:
        expected.append(count - 1)
    real_count = len(expected)
    if (ids.numel() < real_count or
            not torch.equal(ids[:real_count], torch.tensor(expected)) or
            padding[:real_count].any() or not padding[real_count:].all() or
            not (ids[real_count:] == count - 1).all()):
        raise ValueError(f"Invalid full-episode sampling or endpoint padding: {label}")
    for field, expected_value in (("source_fps", 50), ("target_fps", 12.5),
                                  ("source_frame_stride", 4)):
        if field in payload and float(payload[field]) != expected_value:
            raise ValueError(f"Unexpected {field} in {label}")
    # A padded sampled frame can carry the first terminal latent anchor. Keep
    # that supervision; only repeated latent anchors are invalid.
    valid = torch.cat([torch.ones(1, dtype=torch.bool), anchors[1:] != anchors[:-1]])
    return anchors, padding, valid, count


def _normalize_path(value):
    return os.path.normpath(str(value or "")).replace("\\", "/")


def _video_key_without_view(value):
    parts = [part for part in _normalize_path(value).split("/") if part]
    if "videos" in parts:
        video_idx = parts.index("videos")
        if (
            len(parts) > video_idx + 3
            and parts[video_idx + 1].startswith("chunk-")
            and parts[video_idx + 3].startswith("episode_")
        ):
            parts = parts[: video_idx + 2] + parts[video_idx + 3 :]
    return "/".join(parts)


def _episode_key_without_interval(value):
    parts = _video_key_without_view(value).split("/")
    if not parts:
        return ""
    match = _EPISODE_FILE_RE.match(parts[-1])
    if match:
        parts[-1] = f"{match.group(1)}{match.group(2)}"
    return "/".join(parts)


def load_icl_manifest(path):
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    samples = payload.get("samples", []) if isinstance(payload, dict) else []
    exact_index = {}
    episode_index = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        status_info = sample.get("status_info") or {}
        robot_video = status_info.get("video_rel_path") or sample.get(
            "robot_video_path", ""
        )
        exact_key = _video_key_without_view(robot_video)
        episode_key = _episode_key_without_interval(robot_video)
        if exact_key:
            exact_index.setdefault(exact_key, sample)
        if episode_key:
            if payload.get('strict') and episode_key in episode_index:
                raise ValueError(f"Duplicate query episode in {path}: {episode_key}")
            episode_index.setdefault(episode_key, sample)
    if not episode_index:
        raise ValueError(f"No valid ICL pairs found in {path}")
    return exact_index, episode_index


def _task_latent_root(task_root, config=None):
    collection_root = getattr(config, "robot_latent_path", "") if config else ""
    if collection_root:
        return Path(collection_root) / Path(task_root).name / "latents"
    return Path(task_root) / "latents"


def _construct_icl_dataset(repo_id, config):
    if _is_excluded_task_root(repo_id, config):
        raise ValueError(
            f"Refusing to construct held-out training dataset: {Path(repo_id).name}"
        )
    return ICLLeRobotLatentDataset(
        repo_id=repo_id,
        latent_root=_task_latent_root(repo_id, config),
        config=config,
    )


def _is_excluded_task_root(dataset_root, config):
    root_name = Path(dataset_root).name
    return any(
        root_name == task_name or root_name.startswith(f"{task_name}-")
        for task_name in getattr(config, "excluded_task_names", [])
    )


def _partition_icl_repos(config):
    repo_list = sorted(
        Path(path).parents[1]
        for path in recursive_find_file(config.dataset_path, "info.json")
    )
    included = []
    excluded = []
    for dataset_root in repo_list:
        target = excluded if _is_excluded_task_root(dataset_root, config) else included
        target.append(dataset_root)
    return included, excluded


def _validate_training_repo_count(config, included, excluded):
    expected = getattr(config, "expected_num_train_tasks", None)
    if expected is not None and len(included) != int(expected):
        raise ValueError(
            f"Expected {expected} training task datasets under {config.dataset_path}, "
            f"found {len(included)} after excluding {len(excluded)} held-out datasets"
        )


def _icl_repo_list(config):
    included, excluded = _partition_icl_repos(config)
    _validate_training_repo_count(config, included, excluded)
    return included


def icl_dataset_indexes_ready(config):
    if getattr(config, 'threeview_progress', False):
        return True  # This mode constructs metas directly from the frozen pair manifest.
    if not getattr(config, "enable_dataset_index_cache", True):
        return False
    if getattr(config, "rebuild_dataset_index_cache", False):
        return False
    for dataset_root in _icl_repo_list(config):
        latent_root = _task_latent_root(dataset_root, config)
        fingerprint = dataset_index_fingerprint(
            dataset_root,
            latent_root,
            dataset_video_keys(dataset_root, config.obs_cam_keys),
        )
        cache_path = dataset_index_cache_path(dataset_root, fingerprint)
        try:
            with cache_path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return False
        cache_files = payload.get("hf_cache_files")
        if payload.get("fingerprint") != fingerprint:
            return False
        if not isinstance(payload.get("valid_metas"), list):
            return False
        if not cache_files or not all(Path(path).is_file() for path in cache_files):
            return False
    return True


class ICLLeRobotLatentDataset(LatentLeRobotDataset):
    """A single LeRobot task with manifest-selected ICL pairs."""

    def __init__(self, repo_id, latent_root, config):
        if _is_excluded_task_root(repo_id, config):
            raise ValueError(
                f"Refusing to load held-out training dataset: {Path(repo_id).name}"
            )
        self._icl_exact_index, self._icl_episode_index = load_icl_manifest(
            config.icl_manifest_path
        )
        self.human_latent_path = Path(config.human_latent_path)
        self.use_icl = bool(getattr(config, 'use_icl', True))
        self.strict_manifest = bool(getattr(config, 'strict_manifest', False))
        super().__init__(repo_id=repo_id, config=config, latent_root=latent_root)
        if self.strict_manifest:
            expected = {key for key in self._icl_episode_index if key.startswith(self.root.name + '/')}
            matched = {_episode_key_without_interval(self._candidate_keys(meta)[1])
                       for meta in self.new_metas if self._lookup_icl_sample(meta) is not None}
            if expected != matched:
                raise ValueError(f"Missing query latents in {self.root}: {sorted(expected - matched)}")
            for key in expected:
                sample = self._icl_episode_index[key]
                paths = [Path(sample['target_text_emb_path'])]
                if self.use_icl:
                    paths.extend([self._human_latent_candidate(sample), Path(sample['demo_text_emb_path'])])
                for path in paths:
                    if not path.is_file():
                        raise FileNotFoundError(path)
        self.new_metas = [
            meta
            for meta in self.new_metas
            if (
                (sample := self._lookup_icl_sample(meta)) is not None
                and (not self.use_icl or self._human_latent_candidate(sample).is_file())
            )
        ]
        if not self.new_metas:
            raise ValueError(f"No manifest-matched ICL samples found in {self.root}")

    def parse_meta(self, fingerprint=None, cache_payload=None):
        if not getattr(self.config, 'threeview_progress', False):
            return super().parse_meta(fingerprint, cache_payload)
        self.new_metas = []
        for key, sample in self._icl_episode_index.items():
            if not key.startswith(self.root.name + '/'):
                continue
            if (sample['camera_order'] != self.used_video_keys or
                    self.used_video_keys != ROBOTWIN_PROGRESS_CAMERAS):
                raise ValueError('Manifest camera order differs from configuration')
            for field in ('query_latent_paths', 'query_camera_valid'):
                if set(sample[field]) != set(self.used_video_keys):
                    raise ValueError(f'Missing or unexpected cameras in {field}')
            if not sample['query_camera_valid'][self.used_video_keys[0]]:
                raise ValueError('The head camera must be available')
            if sample.get('demonstration_camera') != self.used_video_keys[0]:
                raise ValueError('Progress training requires a head-only demonstration')
            episode = int(sample['query_episode'])
            length = int(self.meta.episodes[episode]['length'])
            meta = dict(episode_index=episode, start_frame=0, end_frame=length, icl=sample)
            if not self._check_meta(0, length, episode, meta):
                raise FileNotFoundError(f'Missing three-view cache: {sample["sample_id"]}')
            self.new_metas.append(meta)
        return False

    def _read_dataset_index_cache(self, fingerprint):
        if getattr(self.config, 'threeview_progress', False):
            return None  # Old index files can contain the discarded shared cutoff.
        return super()._read_dataset_index_cache(fingerprint)

    def load_hf_dataset(self):
        if not getattr(self.config, 'threeview_progress', False):
            return super().load_hf_dataset()
        if self.action_processor is not None:
            raise ValueError('Three-view progress data requires native Robotwin actions')
        # Read only the small action/state columns. No Arrow/index artifacts are
        # written into the frozen source collection or the preprocessed caches.
        import datasets
        import pyarrow as pa
        import pyarrow.parquet as pq

        tables = [
            pq.read_table(self.root / self.meta.get_data_file_path(episode),
                          columns=['action', 'observation.state'])
            for episode in self.episodes
        ]
        return datasets.Dataset(pa.concat_tables(tables))

    def _latent_file(self, meta, key):
        sample = self._lookup_icl_sample(meta)
        if sample and 'query_latent_paths' in sample:
            path = Path(sample['query_latent_paths'][key])
            if not path.is_absolute():
                raise ValueError('Per-camera latent paths must be absolute')
            return path
        return super()._latent_file(meta, key)

    def _task_name(self):
        return self.root.name

    def _candidate_keys(self, meta):
        source_video = meta.get("source_video_rel_path")
        if source_video:
            return [source_video], source_video
        episode_index = int(meta["episode_index"])
        chunk = self.meta.get_episode_chunk(episode_index)
        filename = f"episode_{episode_index:06d}.mp4"
        base = f"{self._task_name()}/videos/chunk-{chunk:03d}/{filename}"
        exact = []
        start = meta.get("start_frame")
        end = meta.get("end_frame")
        if start is not None and end is not None:
            exact.append(
                base.replace(
                    filename,
                    f"episode_{episode_index:06d}_{int(start)}_{int(end)}.mp4",
                )
            )
            if int(end) > int(start):
                exact.append(
                    base.replace(
                        filename,
                        f"episode_{episode_index:06d}_{int(start)}_{int(end) - 1}.mp4",
                    )
                )
        return exact, base

    def _lookup_icl_sample(self, meta):
        embedded_sample = meta.get("icl")
        if isinstance(embedded_sample, dict) and (
            embedded_sample.get("human_video_path") or embedded_sample.get("demo_latent_path")
        ):
            return embedded_sample
        exact_keys, episode_key = self._candidate_keys(meta)
        for key in exact_keys:
            sample = self._icl_exact_index.get(_video_key_without_view(key))
            if sample is not None:
                return sample
        return self._icl_episode_index.get(
            _episode_key_without_interval(episode_key)
        )

    def _human_latent_candidate(self, sample):
        if sample.get('demo_latent_path'):
            path = Path(sample['demo_latent_path'])
            if not path.is_absolute():
                raise ValueError('Explicit demo_latent_path must be absolute')
            return path
        human_video = _normalize_path(sample.get("human_video_path", ""))
        parts = [part for part in human_video.split("/") if part]
        run_index = next(
            (index for index, part in enumerate(parts) if part.startswith("run_")),
            None,
        )
        if run_index is None:
            raise ValueError(f"Invalid human_video_path in ICL manifest: {human_video}")
        relative = Path(*parts[run_index:]).with_suffix(".pth")
        return self.human_latent_path / relative

    def _human_latent_file(self, sample):
        latent_file = self._human_latent_candidate(sample)
        if not latent_file.is_file():
            raise FileNotFoundError(f"Missing paired human latent: {latent_file}")
        return latent_file

    @staticmethod
    def _load_human_latent(path, return_metadata=False):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        required = (
            "latent",
            "latent_num_frames",
            "latent_height",
            "latent_width",
            "text_emb",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise KeyError(f"Human latent {path} is missing keys: {missing}")
        latent = payload["latent"]
        frames = int(payload["latent_num_frames"])
        height = int(payload["latent_height"])
        width = int(payload["latent_width"])
        if latent.ndim == 2:
            latent = rearrange(latent, "(f h w) c -> c f h w", f=frames, h=height, w=width)
        elif latent.ndim == 4:
            if latent.shape[0] != 48:
                raise ValueError(f"Unsupported human latent layout in {path}: {latent.shape}")
        else:
            raise ValueError(f"Unsupported human latent rank in {path}: {latent.ndim}")
        if tuple(latent.shape[1:]) != (frames, height, width):
            raise ValueError(
                f"Human latent shape metadata mismatch in {path}: "
                f"tensor={tuple(latent.shape)}, metadata={(frames, height, width)}"
            )
        # Wan pth files already contain model-normalized latents.
        result = (latent.contiguous(), payload["text_emb"])
        return (*result, payload) if return_metadata else result

    @staticmethod
    def _load_instruction_embedding(path):
        embedding = torch.load(path, map_location='cpu', weights_only=True)
        if embedding.shape != (512, 4096) or not torch.isfinite(embedding).all():
            raise ValueError(f"Invalid native UMT5 instruction embedding: {path}")
        return embedding

    def _get_range_latent_data(self, meta):
        data = super()._get_range_latent_data(meta)
        sample = self._lookup_icl_sample(meta)
        if getattr(self.config, 'threeview_progress', False):
            head = self.used_video_keys[0]
            for key in self.used_video_keys:
                payload = {field[len(key) + 1:]: value for field, value in data.items()
                           if field.startswith(key + '.')}
                _validate_progress_timeline(payload, key)
                for field in ('frame_ids', 'frame_padding_mask', 'latent_anchor_frame_ids'):
                    if not torch.equal(torch.as_tensor(data[f'{head}.{field}']), torch.as_tensor(data[f'{key}.{field}'])):
                        raise ValueError(f'Unsynchronized {key}: {field}')
                if bool(data.get(f'{key}.camera_valid', True)) != sample['query_camera_valid'][key]:
                    raise ValueError(f'Camera validity disagrees with manifest: {key}')
                if int(payload['original_frame_count']) != meta['end_frame']:
                    raise ValueError('Cache and original episode length differ')
                shape = (int(payload['latent_num_frames']), 14, 18, 48)
                latent = payload['latent']
                if ((payload['latent_height'], payload['latent_width']) != (14, 18)
                        or latent.shape != (shape[0] * shape[1] * shape[2], shape[3])):
                    raise ValueError(f'Expected robot latent [F*14*18, 48]: {key}')
                if payload.get('camera') != key:
                    raise ValueError(f'Camera name disagrees with payload: {key}')
        if sample and sample.get('target_text_emb_path'):
            # Inject before the native text dropout, which still runs exactly once.
            data[f'{self.used_video_keys[0]}.local_instruction_emb'] = self._load_instruction_embedding(sample['target_text_emb_path'])
        return data

    def _cat_video_latents(self, data_dict):
        item = super()._cat_video_latents(data_dict)
        if not getattr(self.config, 'threeview_progress', False):
            return item
        head = self.used_video_keys[0]
        payload = {field[len(head) + 1:]: value for field, value in data_dict.items()
                   if field.startswith(head + '.')}
        anchors, padding, valid, count = _validate_progress_timeline(payload, head)
        cameras = torch.tensor([
            bool(data_dict.get(f'{key}.camera_valid', True))
            for key in self.used_video_keys
        ], dtype=torch.bool)
        frames, height, width, _ = item['latents'].shape
        if (height, width) != (14, 54):
            raise ValueError('Progress robot views must concatenate along width to 14x54')
        camera_columns = cameras.repeat_interleave(18)
        video_mask = valid[None, :, None, None] & camera_columns[None, None, None, :]
        video_mask = video_mask.expand(1, frames, height, width).clone()
        # Also sanitize placeholders before patch projection and loss computation.
        item['latents'] = item['latents'].masked_fill(~video_mask[0, ..., None], 0)
        item.update(
            video_mask=video_mask,
            camera_valid=cameras,
            frame_padding_mask=padding,
            latent_anchor_frame_ids=anchors,
            original_frame_count=count,
            progress=anchors.float() / (count - 1),
            progress_mask=valid,
        )
        return item

    def __getitem__(self, idx):
        idx %= len(self.new_metas)
        meta = self.new_metas[idx]
        sample = self._lookup_icl_sample(meta)
        if sample is None:
            raise RuntimeError("ICL manifest index changed after dataset initialization")
        item = super().__getitem__(idx)
        item['icl_sample_id'] = str(sample.get('sample_id', ''))
        if not self.use_icl:
            return item
        human_latent_file = self._human_latent_file(sample)
        progress_mode = getattr(self.config, 'threeview_progress', False)
        loaded_demo = self._load_human_latent(human_latent_file, return_metadata=progress_mode)
        icl_latents, icl_text_emb = loaded_demo[:2]
        if sample.get('demo_text_emb_path'):
            icl_text_emb = self._load_instruction_embedding(sample['demo_text_emb_path'])
        item.update(
            icl_latents=icl_latents,
            icl_text_emb=icl_text_emb,
            icl_sample_id=str(sample.get("sample_id", "")),
            icl_human_latent_path=str(human_latent_file),
        )
        if progress_mode:
            if icl_latents.shape[0] != 48 or tuple(icl_latents.shape[-2:]) != (20, 30):
                raise ValueError('Expected full head demonstration latent [48, F, 20, 30]')
            anchors, padding, valid, count = _validate_progress_timeline(
                loaded_demo[2], str(human_latent_file))
            item.update(
                icl_latent_anchor_frame_ids=anchors,
                icl_frame_padding_mask=padding,
                icl_original_frame_count=count,
                icl_video_mask=valid[None, :, None, None].expand(
                    1, icl_latents.shape[1], 20, 30).clone(),
            )
            item['query_id'] = str(sample['query_id'])
            item['demo_id'] = str(sample['demo_id'])
        return item


class MultiICLLeRobotLatentDataset(torch.utils.data.Dataset):
    def __init__(self, config, num_init_worker=None):
        repo_list, excluded_repo_list = _partition_icl_repos(config)
        _validate_training_repo_count(config, repo_list, excluded_repo_list)
        self.excluded_dataset_roots = excluded_repo_list
        if not repo_list:
            raise FileNotFoundError(
                f"No LeRobot datasets found under {config.dataset_path}"
            )
        if excluded_repo_list and getattr(config, "rank", 0) == 0:
            print(
                "Excluded held-out task datasets: "
                + ", ".join(path.name for path in excluded_repo_list),
                flush=True,
            )
        if num_init_worker is None:
            num_init_worker = getattr(config, "init_worker", 8)
        num_init_worker = min(max(int(num_init_worker), 1), len(repo_list))
        constructor = partial(_construct_icl_dataset, config=config)
        if num_init_worker == 1:
            iterator = map(constructor, repo_list)
            if getattr(config, "rank", 0) == 0:
                iterator = tqdm(
                    iterator, total=len(repo_list), desc="Loading ICL dataset indexes"
                )
            self._datasets = list(iterator)
        else:
            with Pool(num_init_worker) as pool:
                iterator = pool.imap(constructor, repo_list)
                if getattr(config, "rank", 0) == 0:
                    iterator = tqdm(
                        iterator,
                        total=len(repo_list),
                        desc="Loading ICL dataset indexes",
                    )
                self._datasets = list(iterator)
        self.index_cache_hits = sum(x.index_cache_hit for x in self._datasets)
        self.index_cache_misses = len(self._datasets) - self.index_cache_hits
        self.hf_cache_hits = sum(x.hf_cache_hit for x in self._datasets)
        self._offsets = []
        total = 0
        for dataset in self._datasets:
            self._offsets.append(total)
            total += len(dataset)
        self._length = total

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        if idx < 0:
            idx += self._length
        if not 0 <= idx < self._length:
            raise IndexError(idx)
        for dataset, offset in zip(reversed(self._datasets), reversed(self._offsets)):
            if idx >= offset:
                return dataset[idx - offset]
        raise IndexError(idx)


class MixedICLLeRobotLatentDataset(torch.utils.data.Dataset):
    """Flatten multiple independently configured ICL LeRobot collections."""

    def __init__(self, dataset_sources):
        if not dataset_sources:
            raise ValueError("At least one dataset source is required")

        self.dataset_names = []
        self.dataset_weights = []
        self.dataset_groups = []
        self.dataset_lengths = []
        self.dataset_offsets = []
        self._datasets = []
        self.excluded_dataset_roots = []
        total = 0
        for source in dataset_sources:
            name = source["name"]
            weight = float(source["weight"])
            dataset = MultiICLLeRobotLatentDataset(config=source["config"])
            length = len(dataset)
            if length <= 0:
                raise ValueError(f"Dataset {name!r} contains no valid samples")
            self.dataset_names.append(name)
            self.dataset_weights.append(weight)
            self.dataset_groups.append(dataset)
            self.dataset_lengths.append(length)
            self.dataset_offsets.append(total)
            self._datasets.extend(dataset._datasets)
            self.excluded_dataset_roots.extend(
                getattr(dataset, "excluded_dataset_roots", [])
            )
            total += length

        self._length = total
        self.index_cache_hits = sum(
            dataset.index_cache_hits for dataset in self.dataset_groups
        )
        self.index_cache_misses = sum(
            dataset.index_cache_misses for dataset in self.dataset_groups
        )
        self.hf_cache_hits = sum(
            dataset.hf_cache_hits for dataset in self.dataset_groups
        )

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        if idx < 0:
            idx += self._length
        if not 0 <= idx < self._length:
            raise IndexError(idx)
        dataset_id = bisect_right(self.dataset_offsets, idx) - 1
        return self.dataset_groups[dataset_id][
            idx - self.dataset_offsets[dataset_id]
        ]


__all__ = [
    "ICLLeRobotLatentDataset",
    "MixedICLLeRobotLatentDataset",
    "MultiICLLeRobotLatentDataset",
    "icl_dataset_indexes_ready",
    "load_icl_manifest",
]
