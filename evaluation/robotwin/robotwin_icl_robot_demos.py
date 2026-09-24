"""Select held-out robot demonstrations without importing the simulator."""
import hashlib
import json
from pathlib import Path
import random

MODEL_ROOT = Path('/mnt/oss_models/va_wam_icl/zero-wam')
DEFAULT_MANIFEST = MODEL_ROOT / 'robotwin_demo/icl_demo_train/manifest.json'
DEFAULT_TEXT_ROOT = MODEL_ROOT / 'robotwin_latents/robotwin_clean/training/text_embeddings'
DEFAULT_REPAIR_PLAN = MODEL_ROOT / 'runs/robotwin_clean/source_repair_plan.json'


def load_robot_demo_pool(manifest_path, text_root, repair_plan_path, task_name, verify_files=True):
    manifest_path = Path(manifest_path).expanduser().resolve()
    registry = json.loads(manifest_path.read_text())
    if task_name not in registry['held_out_tasks']:
        raise ValueError(f'{task_name!r} is not a held-out task in {manifest_path}')
    excluded = set(json.loads(Path(repair_plan_path).expanduser().read_text()))
    pool = []
    for row in registry['episodes']:
        if row['task'] != task_name or row['demo_id'] in excluded:
            continue
        if row['split'] != 'held_out_task':
            raise ValueError(f"Incorrect evaluation split for {row['demo_id']}")
        latent = Path(row['demo_latent_path'])
        if not latent.is_absolute():
            latent = manifest_path.parent / latent
        digest = hashlib.sha256(row['instruction'].encode()).hexdigest()
        text = Path(text_root).expanduser().resolve() / f'{digest}.pt'
        if verify_files:
            for path in (latent, text):
                if not path.is_file():
                    raise FileNotFoundError(path)
        pool.append({
            'demo_id': row['demo_id'], 'episode_index': int(row['episode_index']),
            'collection_seed': row.get('collection_seed'), 'instruction': row['instruction'],
            'icl_latent_path': str(latent), 'icl_text_emb_path': str(text),
        })
    if not pool:
        raise ValueError(f'No usable held-out robot demonstrations for {task_name}')
    return sorted(pool, key=lambda row: row['demo_id'])


def select_robot_demo(pool, task_name, seed, episode_idx, rollout_seed):
    # The rollout index is not a dataset episode ID, but avoid a same-numbered
    # episode as well as a known matching collection seed when available.
    candidates = [row for row in pool if row['episode_index'] != int(episode_idx)
                  and (row['collection_seed'] is None or int(row['collection_seed']) != int(rollout_seed))]
    if not candidates:
        raise ValueError(f'No independent demonstration available for {task_name}')
    digest = hashlib.sha256(f'{task_name}:{seed}:{episode_idx}:{rollout_seed}'.encode()).digest()
    return random.Random(int.from_bytes(digest, 'big')).choice(candidates)
