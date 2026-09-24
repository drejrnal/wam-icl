#!/usr/bin/env python3
"""Build native UMT5 instruction caches and episode-isolated training manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = Path('/mnt/oss_models/va_wam_icl/zero-wam')
DEMO = MODEL / 'robotwin_demo/icl_demo_train'
TARGET = MODEL / 'robotwin_latents/robotwin_clean'
OUTPUT = TARGET / 'training'
RUN = MODEL / 'runs/robotwin_data_preparation'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def embedding_path(text):
    return OUTPUT / 'text_embeddings' / (hashlib.sha256(text.encode()).hexdigest() + '.pt')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['text', 'manifest'], required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    registry = json.loads((DEMO / 'manifest.json').read_text())
    records = {r['demo_id']: r for r in registry['episodes']}
    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage == 'text':
        import torch
        from transformers import UMT5EncoderModel, T5TokenizerFast
        from wan_va.wan_va_server import VA_Server
        prompts = sorted({r['instruction'] for r in records.values()})
        OUTPUT.joinpath('text_embeddings').mkdir(parents=True, exist_ok=True)
        pending = []
        for prompt in prompts:
            path = embedding_path(prompt)
            if path.exists():
                tensor = torch.load(path, map_location='cpu', weights_only=True)
                if tensor.shape == (512, 4096) and torch.isfinite(tensor).all() and tensor.abs().sum() > 0:
                    continue
            pending.append(prompt)
        if pending:
            server = VA_Server.__new__(VA_Server)
            server.device = torch.device(args.device)
            server.dtype = torch.bfloat16
            server.tokenizer = T5TokenizerFast.from_pretrained(MODEL / 'tokenizer', local_files_only=True)
            server.text_encoder = UMT5EncoderModel.from_pretrained(MODEL / 'text_encoder', torch_dtype=torch.bfloat16, local_files_only=True).to(server.device).eval()
            with torch.inference_mode():
                for start in range(0, len(pending), args.batch_size):
                    batch = pending[start:start + args.batch_size]
                    embeddings = server._get_t5_prompt_embeds(batch).cpu()
                    for prompt, tensor in zip(batch, embeddings):
                        assert tensor.shape == (512, 4096) and torch.isfinite(tensor).all()
                        path = embedding_path(prompt)
                        torch.save(tensor.clone(), path)
                        assert torch.equal(torch.load(path, weights_only=True), tensor)
                    print(f'Encoded {min(start + len(batch), len(pending))}/{len(pending)} new instructions', flush=True)
        write_json(RUN / 'text_status.json', {'status':'complete', 'unique_instructions':len(prompts), 'shape':[512,4096], 'encoder':str(MODEL/'text_encoder'), 'implementation':'VA_Server._get_t5_prompt_embeds'})
        return
    assert json.loads((MODEL/'runs/robotwin_clean/status.json').read_text())['camera_latents'] == 7500
    plan = json.loads((DEMO/'pairing_plan.json').read_text())
    targets = json.loads((TARGET/'manifest.json').read_text())['records']
    targets_by_id = {}
    for record in targets:
        targets_by_id.setdefault(record['demo_id'], []).append(record)
    # Avoid selecting any source-damaged episode as an ICL demonstration. Its
    # valid target interval remains usable, with original timestamps/actions.
    repairs = json.loads((MODEL/'runs/robotwin_clean/source_repair_plan.json').read_text())
    bad_ids = set(repairs)
    samples_by_split = {}
    reselected = []
    for split in ['train', 'validation']:
        samples = []
        for pair in plan[split]:
            q = records[pair['query_id']]
            d = records[pair['demo_id']]
            if d['demo_id'] in bad_ids:
                pool = [r for r in records.values() if r['task']==q['task'] and r['split']=='train' and r['demo_id']!=q['demo_id'] and r['demo_id'] not in bad_ids]
                d = min(pool, key=lambda r:hashlib.sha256(f"pair:42:{q['demo_id']}:{r['episode_index']}".encode()).hexdigest())
                reselected.append({'query_id':q['demo_id'], 'old_demo_id':pair['demo_id'], 'new_demo_id':d['demo_id']})
            assert q['split']==split and d['split']=='train' and q['task']==d['task'] and q['demo_id']!=d['demo_id']
            for r in [q,d]:
                assert embedding_path(r['instruction']).is_file()
            cameras = targets_by_id[q['demo_id']]
            assert len(cameras)==3
            assert all((TARGET / r['target_latent_path']).is_file() for r in cameras)
            demo_path = DEMO / d['demo_latent_path']
            assert demo_path.is_file()
            samples.append({'sample_id':q['demo_id'], 'task':q['task'], 'split':split,
                'query_episode':q['episode_index'], 'demo_episode':d['episode_index'], 'demo_id':d['demo_id'],
                'robot_video_path':f"{Path(q['repo_id']).name}/videos/chunk-000/episode_{q['episode_index']:06d}.mp4",
                'demo_latent_path':str(demo_path), 'target_text_emb_path':str(embedding_path(q['instruction'])),
                'demo_text_emb_path':str(embedding_path(d['instruction'])),
                'target_instruction':q['instruction'], 'demo_instruction':d['instruction']})
        samples_by_split[split]=samples
        write_json(OUTPUT / f'{split}.json', {'schema_version':'zero_wam_robot_pairs_v1','strict':True,'samples':samples})
    train_ids={s['sample_id'] for s in samples_by_split['train']}
    val_ids={s['sample_id'] for s in samples_by_split['validation']}
    assert len(train_ids)==1935 and len(val_ids)==215 and train_ids.isdisjoint(val_ids)
    assert all(s['demo_id'] in train_ids for v in samples_by_split.values() for s in v)
    write_json(RUN/'manifest_status.json', {'status':'complete', 'train_queries':1935, 'validation_queries':215, 'training_tasks':43, 'held_out_episodes':350, 'reselected_pairs':reselected, 'excluded_damaged_demo_ids':sorted(bad_ids)})
    print('Training and validation manifests complete.', flush=True)

if __name__ == '__main__':
    main()
