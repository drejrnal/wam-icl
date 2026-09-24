#!/usr/bin/env python3
"""Resumable full-corpus robot ICL encoding, split registry, and reconstruction audit."""
import argparse
from copy import deepcopy
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
import time

from robotwin_data_utils import REPO_ROOT, MODEL_ROOT, DATASET_ROOT, sha256, write_json, write_video, comparison_frames


def split_episodes(task, indices, seed=42):
    # Hash ranking is stable across Python versions and independent of filesystem order.
    ranked = sorted(indices, key=lambda i: hashlib.sha256(f'{seed}:{task}:{i}'.encode()).hexdigest())
    val = sorted(ranked[:len(indices) // 10])
    return sorted(set(indices) - set(val)), val


def initialize(args):
    sys.path.insert(0, str(REPO_ROOT))
    from wan_va.configs.va_robotwin_train_cfg import va_robotwin_train_cfg
    held = set(va_robotwin_train_cfg.excluded_task_names)
    records, splits = [], {}
    for repo in sorted(args.dataset_root.iterdir()):
        if not (repo / 'meta/info.json').is_file():
            continue
        task = repo.name.split('-')[0]
        if task in splits:
            raise ValueError(f'Duplicate task {task}')
        info = json.loads((repo / 'meta/info.json').read_text())
        rows = [json.loads(x) for x in (repo / 'meta/episodes.jsonl').read_text().splitlines()]
        indices = [x['episode_index'] for x in rows]
        assert sorted(indices) == list(range(50)), (task, indices)
        train, val = split_episodes(task, indices, args.seed) if task not in held else ([], [])
        splits[task] = {'train': train, 'validation': val, 'held_out_task': sorted(indices) if task in held else []}
        for row in sorted(rows, key=lambda x: x['episode_index']):
            i = row['episode_index']
            source = repo / info['video_path'].format(episode_chunk=i//info['chunks_size'], video_key='observation.images.cam_high', episode_index=i)
            assert source.is_file(), source
            demo_id = f'{task}-episode_{i:06d}'
            records.append({'demo_id':demo_id,'task':task,'episode_index':i,'repo_id':str(repo.resolve()),
                'split':'held_out_task' if task in held else 'validation' if i in val else 'train',
                'source_video_path':str(source.resolve()),'source_frame_count':row['length'],'source_fps':info['fps'],
                'instruction':row['tasks'][0],'camera':'observation.images.cam_high',
                'demo_latent_path':f'latents/{task}/episode_{i:06d}.pth','collection_seed':None,'success_verified':False,
                'demonstration_text':'bundled_empty_embedding','visibility_review':'not_individually_reviewed'})
    assert len(splits) == 50 and len(records) == 2500 and held <= set(splits)
    assert sum(bool(v['train']) for v in splits.values()) == 43
    args.data.mkdir(parents=True, exist_ok=True)
    args.run.mkdir(parents=True, exist_ok=True)
    registry = {'schema_version':'zero_wam_robot_demo_registry_v2','dataset_root':str(args.dataset_root),
        'model_path':str(args.model_path),'seed':args.seed,'validation_fraction':0.1,'task_splits':splits,
        'held_out_tasks':sorted(held),'episodes':records,'note':'Registry and pairing plan; training resolver integration and target latents are separate steps.'}
    if (args.data/'manifest.json').exists():
        assert json.loads((args.data/'manifest.json').read_text()) == registry, 'Existing manifest differs'
    else:
        write_json(args.data/'manifest.json',registry)
    write_json(args.data/'splits.json',{'seed':args.seed,'algorithm':'SHA256(seed:task:episode) rank; lowest 5 held for validation','validation_fraction':0.1,'tasks':splits})
    # Every training/validation query is paired only with an independent training episode.
    pairs = {'train':[],'validation':[]}
    by_id = {(r['task'],r['episode_index']):r['demo_id'] for r in records}
    for r in records:
        if r['split'] == 'held_out_task':
            continue
        pool = [i for i in splits[r['task']]['train'] if i != r['episode_index']]
        chosen = min(pool,key=lambda i:hashlib.sha256(f"pair:{args.seed}:{r['demo_id']}:{i}".encode()).hexdigest())
        pairs[r['split']].append({'task':r['task'],'query_episode':r['episode_index'],'demo_episode':chosen,
            'query_id':r['demo_id'],'demo_id':by_id[r['task'],chosen]})
    write_json(args.data/'pairing_plan.json',{'schema_version':'zero_wam_robot_demo_pairing_plan_v1',
        'policy':'Same task, distinct episodes; demonstrations only from training split; held-out tasks excluded.',**pairs})
    # Ten distinct tasks, spanning short to long trajectories and all registry splits.
    selected, used = [], set()
    for split, count in [('train',5),('validation',3),('held_out_task',2)]:
        candidates=sorted([r for r in records if r['split']==split],key=lambda r:(r['source_frame_count'],r['demo_id']))
        for j in range(count):
            position=round(j*(len(candidates)-1)/max(1,count-1))
            r=min((r for r in candidates if r['task'] not in used),key=lambda r:abs(candidates.index(r)-position))
            selected.append(r['demo_id']); used.add(r['task'])
    write_json(args.run/'review_selection.json',{'demo_ids':selected,'selection':'10 distinct tasks, length-stratified; 5 train, 3 validation, 2 held-out-task episodes'})
    lines=['# RoboTwin demonstration preprocessing split','',
        '50 tasks / 2,500 episodes selected for encoding. Training tasks: 43. Training episodes: 1,935. Within-task validation episodes: 215 (10%). Held-out-task episodes: 350.',
        '', f'Split seed: {args.seed}. Hash-ranked selection per task. Training episodes are all IDs 0–49 except the five listed validation IDs.',
        '', '| Training task | Validation episode IDs |', '|---|---|']
    for task,s in splits.items():
        if s['train']:
            lines.append(f"| {task} | {', '.join(map(str,s['validation']))} |")
    lines += ['', 'Held-out tasks (all episodes 0–49 excluded from training and within-task validation): '+', '.join(sorted(held))+'.',
        '', 'Validation queries use training-split demonstrations. No validation episode is used as a training demonstration. Training queries never use themselves as demonstrations.',
        '', 'These are preprocessing splits and a pairing plan, not a claim that model training has run. Three-camera target latents and training manifest resolver integration remain separate.']
    (args.run/'split_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'episodes':len(records),'tasks':len(splits),'review':selected}))


def server_for(args):
    import torch
    from diffusers.video_processor import VideoProcessor
    sys.path.insert(0,str(REPO_ROOT))
    from wan_va.configs.va_robotwin_cfg import va_robotwin_cfg
    from wan_va.modules.utils import load_vae, WanVAEStreamingWrapper
    from wan_va.wan_va_server import VA_Server
    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    server=VA_Server.__new__(VA_Server)
    server.job_config=deepcopy(va_robotwin_cfg)
    server.job_config.model_path=str(args.model_path)
    server.device=torch.device(args.device)
    server.dtype=torch.bfloat16
    server.vae=load_vae(str(args.model_path/'vae'),server.dtype,server.device).eval()
    server.vae.requires_grad_(False)
    server.streaming_vae=WanVAEStreamingWrapper(server.vae)
    server.video_processor=VideoProcessor(vae_scale_factor=1)
    return server


def worker(args):
    import torch
    sys.path.insert(0,str(REPO_ROOT))
    from wan_va.dataset.icl_lerobot_latent_dataset import ICLLeRobotLatentDataset
    server=server_for(args)
    records=json.loads((args.data/'manifest.json').read_text())['episodes'][args.rank::args.world_size]
    empty=torch.load(server.job_config.empty_text_emb_path,map_location='cpu',weights_only=True)
    assert tuple(empty.shape)==(512,4096) and torch.isfinite(empty).all()
    write_json(args.run/f'environment_{args.rank}.json',{'script_sha256':sha256(Path(__file__)),
        'server_sha256':sha256(REPO_ROOT/'wan_va/wan_va_server.py'),'vae_config_sha256':sha256(args.model_path/'vae/config.json'),
        'model_path':str(args.model_path),'device':args.device,'torch':torch.__version__,'dtype':'bfloat16',
        'height':320,'width':480,'fps':12,'frame_cap':None,'temporal_padding':False})
    started=time.monotonic(); failed=[]
    for ordinal,r in enumerate(records):
        path=args.data/r['demo_latent_path']; receipt=args.run/'receipts'/f"{r['demo_id']}.json"
        try:
            if receipt.is_file() and path.is_file():
                old=json.loads(receipt.read_text())
                assert old['latent_sha256']==sha256(path),'Resume artifact checksum mismatch'
                logging.info('RESUME %s',r['demo_id'])
                continue
            t=time.monotonic()
            with torch.inference_mode():
                latent,_=server._load_or_encode_icl(r['source_video_path'],'')
            indices=server._sample_icl_frame_indices(r['source_frame_count'],r['source_fps'],12)
            shape=(48,(len(indices)-1)//4+1,20,30)
            assert tuple(latent[0].shape)==shape and torch.isfinite(latent).all(), (r['demo_id'],latent.shape,shape)
            path.parent.mkdir(parents=True,exist_ok=True)
            payload={'latent':latent[0].contiguous(),'latent_num_frames':shape[1],'latent_height':20,'latent_width':30,'text_emb':empty.clone()}
            torch.save(payload,path)
            loaded,text=ICLLeRobotLatentDataset._load_human_latent(path)
            torch.testing.assert_close(loaded,latent[0],rtol=0,atol=0)
            torch.testing.assert_close(text,empty,rtol=0,atol=0)
            inf,itext=server._load_or_encode_icl('',str(path))
            torch.testing.assert_close(inf[0],loaded,rtol=0,atol=0)
            torch.testing.assert_close(itext[0],text,rtol=0,atol=0)
            receipt.parent.mkdir(exist_ok=True)
            write_json(receipt,{'demo_id':r['demo_id'],'split':r['split'],'latent_shape':list(shape),
                'latent_sha256':sha256(path),'source_video_sha256':sha256(Path(r['source_video_path'])),
                'sampled_frame_indices':indices.tolist(),'sampled_frame_count':len(indices),
                'reconstructable_frame_count':(shape[1]-1)*4+1,'omitted_sampled_tail_frames':(len(indices)-1)%4,
                'finite':True,'training_loader_exact_roundtrip':True,'inference_loader_exact_roundtrip':True,'seconds':time.monotonic()-t})
            logging.info('DONE %d/%d %s %.2fs',ordinal+1,len(records),r['demo_id'],time.monotonic()-t)
        except Exception as exc:
            logging.exception('FAILED %s',r['demo_id']); failed.append({'demo_id':r['demo_id'],'error':repr(exc)})
        write_json(args.run/f'worker_{args.rank}_status.json',{'processed':ordinal+1,'total':len(records),'failed':failed,'seconds':time.monotonic()-started,'status':'running'})
    write_json(args.run/f'worker_{args.rank}_status.json',{'processed':len(records),'total':len(records),'failed':failed,'seconds':time.monotonic()-started,'status':'failed' if failed else 'complete'})
    if failed:
        raise RuntimeError(f'{len(failed)} episodes failed')


def review(args):
    import numpy as np
    import torch
    import imageio.v2 as imageio
    from PIL import Image
    server=server_for(args)
    records=json.loads((args.data/'manifest.json').read_text())['episodes']
    selected=set(json.loads((args.run/'review_selection.json').read_text())['demo_ids'])
    reports=[]
    for r in records:
        if r['demo_id'] not in selected:
            continue
        out=args.run/'reconstruction_review'/r['demo_id']; out.mkdir(parents=True,exist_ok=True)
        reader=imageio.get_reader(r['source_video_path'])
        try:
            actual_frames=reader.count_frames(); actual_fps=reader.get_meta_data()['fps']
        finally:
            reader.close()
        assert actual_frames==r['source_frame_count'] and actual_fps==r['source_fps']
        with torch.inference_mode():
            latent,_=server._load_or_encode_icl('',str(args.data/r['demo_latent_path']))
            decoded=server.decode_one_video(latent.to(server.device),'np')[0]
        assert np.isfinite(decoded).all()
        decoded=np.rint(np.clip(decoded,0,1)*255).astype(np.uint8)
        reference=server._read_icl_video(r['source_video_path'])[0].permute(1,2,3,0).round().clamp(0,255).byte().numpy()
        n=len(decoded)
        assert 0<=len(reference)-n<=3 and reference.shape[1:]==decoded.shape[1:]
        diff=reference[:n].astype(np.float32)-decoded.astype(np.float32)
        mse=float(np.mean(diff**2))
        comparisons=list(comparison_frames(reference[:n],decoded))
        write_video(out/'comparison.mp4',comparisons,12)
        write_video(out/'decoded.mp4',decoded,12)
        positions=np.unique(np.linspace(0,n-1,min(6,n)).round().astype(int))
        Image.fromarray(np.concatenate([comparisons[p] for p in positions],axis=0)).save(out/'contact_sheet.jpg',quality=95)
        report={'demo_id':r['demo_id'],'split':r['split'],'latent_shape':list(latent.shape[1:]),'source_frame_count_verified':actual_frames,
            'sampled_frames':len(reference),'decoded_frames':n,'omitted_sampled_tail_frames':len(reference)-n,
            'psnr_db':10*math.log10(255**2/max(mse,1e-12)),'pixel_mae_0_255':float(np.mean(np.abs(diff))),
            'contact_sheet_positions':positions.tolist(),'exported_videos_fully_decoded':True,'visual_review':'pending'}
        write_json(out/'validation.json',report); reports.append(report)
        logging.info('REVIEW %s PSNR %.2f',r['demo_id'],report['psnr_db'])
    assert len(reports)==10
    write_json(args.run/'reconstruction_summary.json',{'episodes':reports,'visual_review':'pending'})
    receipts=[args.run/'receipts'/f"{r['demo_id']}.json" for r in records]
    assert all(p.is_file() for p in receipts), 'Missing episode receipts'
    write_json(args.run/'status.json',{'status':'encoding_and_reconstruction_checks_complete','episodes':len(records),'reviewed_reconstructions':10,'visual_review':'pending'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['init','worker','review'])
    p.add_argument('--run-name',required=True)
    p.add_argument('--model-path',type=Path,default=MODEL_ROOT)
    p.add_argument('--dataset-root',type=Path,default=DATASET_ROOT)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world-size',type=int,default=2)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    assert Path(a.run_name).name==a.run_name and a.run_name not in ('.','..')
    assert 0<=a.rank<a.world_size
    a.data=a.model_path/'robotwin_demo'/a.run_name
    a.run=a.model_path/'runs'/a.run_name
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    {'init':initialize,'worker':worker,'review':review}[a.stage](a)

if __name__=='__main__':
    main()
