#!/usr/bin/env python3
"""Versioned full-head-camera RoboTwin VAE caches and one visual pair per task.

Preserves original train/validation membership and pair assignments. Held-out
task pairs are visual diagnostics only. Never crops because of another camera.
No training is launched and source datasets are read-only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw
from robotwin_progress_visuals import log, sha, write_json, sample_indices, read_source, matches, render_pair, page, font

ROOT=Path('/mnt/oss_models/va_wam_icl/zero-wam')
DEFAULT_OUT=ROOT/'robotwin_progress_head_v1'
PILOT=ROOT/'robotwin_progress_head_small_test'
REGISTRY=ROOT/'robotwin_demo/icl_demo_train/manifest.json'
PREVIOUS=ROOT/'robotwin_latents/robotwin_clean/training'


def copy_checked(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    digest=sha(src)
    if not dst.exists() or sha(dst)!=digest:
        tmp=Path(str(dst)+'.tmp');shutil.copyfile(src,tmp)
        assert sha(tmp)==digest
        os.replace(tmp,dst)
    return digest


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        log('Using frozen manifest',out/'manifest.json');return
    registry=json.loads(REGISTRY.read_text());episodes={e['demo_id']:e for e in registry['episodes']}
    assert len(episodes)==2500 and len(registry['task_splits'])==50
    previous={split:json.loads((PREVIOUS/f'{split}.json').read_text())['samples'] for split in ['train','validation']}
    for split,count in [('train',1935),('validation',215)]:
        assert len(previous[split])==count
        assert {p['sample_id'] for p in previous[split]}=={e['demo_id'] for e in episodes.values() if e['split']==split}
        for p in previous[split]:
            q,d=episodes[p['sample_id']],episodes[p['demo_id']]
            assert q['task']==d['task'] and d['split']=='train' and q['demo_id']!=d['demo_id']
    audits={}
    def audit(ep):
        dst=out/'source_audits'/f"{ep['demo_id']}.json"
        if dst.exists():
            result=json.loads(dst.read_text())
            if result['source_sha256']==sha(ep['source_video_path']):return ep['demo_id'],result
        result=read_source(ep)[0];write_json(dst,result);return ep['demo_id'],result
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(eid,a) in enumerate(pool.map(audit,episodes.values()),1):
            audits[eid]=a
            if i%100==0:log('AUDIT',i,'/2500')
    failures={k:a for k,a in audits.items() if not a['complete']}
    write_json(out/'source_audit_summary.json',dict(episodes=2500,complete=2500-len(failures),failures=failures))
    if failures:raise RuntimeError(f'{len(failures)} incomplete head-camera videos; no cropping or split changes applied')
    instructions={hashlib.sha256(e['instruction'].encode()).hexdigest():e['instruction'] for e in episodes.values()}
    def copy_text(digest):
        return digest,copy_checked(PREVIOUS/'text_embeddings'/f'{digest}.pt',out/'text_embeddings'/f'{digest}.pt')
    text_hashes={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(key,digest) in enumerate(pool.map(copy_text,instructions),1):
            text_hashes[key]=digest
            if i%200==0:log('TEXT',i,'/',len(instructions))
    write_json(out/'text_embeddings_manifest.json',text_hashes)
    jobs={}
    for ep in episodes.values():
        timing=sample_indices(ep['source_frame_count'],ep['source_fps'])
        assert ep['source_fps']==50
        text_path=out/'text_embeddings'/(hashlib.sha256(ep['instruction'].encode()).hexdigest()+'.pt')
        for role in ['query','demo']:
            jid=role+'/'+ep['demo_id'];repo=Path(ep['repo_id']).name
            rel=(f"query_latents/{repo}/latents/chunk-000/observation.images.cam_high/episode_{ep['episode_index']:06d}_0_{ep['source_frame_count']}.pth" if role=='query' else f"demo_latents/latents/{ep['task']}/episode_{ep['episode_index']:06d}.pth")
            jobs[jid]=dict(ep,**timing,job_id=jid,role=role,latent_path=rel,source_sha256=audits[ep['demo_id']]['source_sha256'],
                image_size_hw=[224,288] if role=='query' else [320,480],text_embedding_source=str(text_path),
                receipt_path=f"receipts/{role}/{ep['demo_id']}.json",
                reconstruction_path=f"reconstructions/{role}/{ep['task']}/episode_{ep['episode_index']:06d}.npy",review=False)
    def convert(pair,split):
        q,d=episodes[pair['sample_id']],episodes[pair['demo_id']]
        sample=dict(pair,split=split,query_id=q['demo_id'],pair_id=f"{q['task']}_q{q['episode_index']:03d}_d{d['episode_index']:03d}",
            query_episode=q['episode_index'],demo_episode=d['episode_index'],camera='observation.images.cam_high',
            jobs={'query':'query/'+q['demo_id'],'demo':'demo/'+d['demo_id']})
        for role in ['query','demo']:sample[role+'_latent_path']=str(out/jobs[sample['jobs'][role]]['latent_path'])
        sample['target_text_emb_path']=jobs[sample['jobs']['query']]['text_embedding_source']
        sample['demo_text_emb_path']=jobs[sample['jobs']['demo']]['text_embedding_source']
        return sample
    samples={s:[convert(p,s) for p in ps] for s,ps in previous.items()}
    review=[]
    for task in sorted(registry['task_splits']):
        if task not in registry['held_out_tasks']:
            candidates=[p for p in samples['validation'] if p['task']==task]
            sample=dict(min(candidates,key=lambda p:hashlib.sha256(('full-review:42:'+p['sample_id']).encode()).hexdigest()),review_only=True)
        else:
            candidates=sorted((e for e in episodes.values() if e['task']==task),key=lambda e:hashlib.sha256(('heldout-review:42:'+e['demo_id']).encode()).hexdigest())
            q,d=candidates[:2]
            sample=convert(dict(sample_id=q['demo_id'],demo_id=d['demo_id'],task=task),'held_out_task')
            sample.update(review_only=True,pairing_policy='Distinct held-out episodes; visual diagnostic only; not an evaluation protocol or training pair')
        review.append(sample)
        for jid in sample['jobs'].values():jobs[jid]['review']=True
    for split,ps in samples.items():write_json(out/'training'/f'{split}.json',dict(schema_version='zero_wam_robot_pairs_v1',strict=True,samples=ps))
    held=[dict(e,query_latent_path=str(out/jobs['query/'+e['demo_id']]['latent_path']),demo_latent_path=str(out/jobs['demo/'+e['demo_id']]['latent_path'])) for e in episodes.values() if e['split']=='held_out_task']
    write_json(out/'training/held_out_episodes.json',dict(split='held_out_task',episodes=held,note='No official test pair assignments existed; original 350 episode memberships retained.'))
    write_json(out/'review_pairs.json',dict(samples=review,selection='One deterministic validation pair for each of 43 training tasks; one distinct-episode diagnostic pair for each of seven held-out tasks. Selected before inspecting visual alignment.'))
    copy_checked(ROOT/'vae/config.json',out/'vae_config.json')
    write_json(out/'data_config.json',dict(dataset_root=str(out),dataset_path=registry['dataset_root'],robot_latent_path=str(out/'query_latents'),human_latent_path=str(out/'demo_latents'),
        icl_manifest_path=str(out/'training/train.json'),validation_manifest_path=str(out/'training/validation.json'),
        obs_cam_keys=['observation.images.cam_high'],height=224,width=288,icl_height=320,icl_width=480,icl_fps=12.5,
        action_per_frame=16,excluded_task_names=registry['held_out_tasks'],requires_terminal_action_mask_support=True,progress_label='source_frame_id / (original_frame_count - 1)',
        training_integration_note='Video caches and manifests are complete after finalize. Existing training code must consume progress/padding metadata and mask unavailable terminal action slots before using this dataset. No model training is launched.'))
    write_json(out/'manifest.json',dict(schema_version='robotwin_progress_head_v1',status='prepared',tasks=sorted(registry['task_splits']),
        episodes=list(episodes.values()),task_splits=registry['task_splits'],held_out_tasks=registry['held_out_tasks'],
        split_counts={'train':1935,'validation':215,'held_out_task':350},jobs=jobs,review_samples=review,
        camera='observation.images.cam_high',target_fps=12.5,sampling_policy='fps_grid_plus_original_endpoint_then_repeat_endpoint_to_1_mod_4',
        vae_path=str(ROOT/'vae'),vae_config_sha256=sha(out/'vae_config.json'),
        source_manifests={str(p):sha(p) for p in [REGISTRY,PREVIOUS/'train.json',PREVIOUS/'validation.json']}))
    log('PREPARED: 2500 episodes, 5000 role-specific caches, 50 review pairs')


def encode(out,rank,workers,threads):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    cuda=torch.cuda.is_available()
    import diffusers.utils.import_utils as di
    import transformers.utils.import_utils as ti
    di._xformers_available=di._bitsandbytes_available=ti._bitsandbytes_available=False
    from diffusers import AutoencoderKLWan
    device=f'cuda:{rank % torch.cuda.device_count()}' if cuda else 'cpu';dtype=torch.bfloat16 if cuda else torch.float32
    m=json.loads((out/'manifest.json').read_text())
    pilot=json.loads((PILOT/'manifest.json').read_text());reuse=pilot['jobs'] if pilot['vae_config_sha256']==m['vae_config_sha256'] and not cuda else {}
    vae=AutoencoderKLWan.from_pretrained(ROOT/'vae',torch_dtype=dtype,local_files_only=True).to(device).eval();vae.requires_grad_(False)
    mean=torch.tensor(vae.config.latents_mean,device=device,dtype=dtype).reshape(1,48,1,1,1)
    std=torch.tensor(vae.config.latents_std,device=device,dtype=dtype).reshape(1,48,1,1,1)
    jobs=sorted(m['jobs'].values(),key=lambda j:(j['review'],len(j['frame_ids'])*math.prod(j['image_size_hw'])),reverse=True)[rank::workers]
    failures=[]
    for ordinal,j in enumerate(jobs,1):
        dst=out/j['latent_path'];receipt=out/j['receipt_path'];rp=out/j['reconstruction_path'];started=time.monotonic()
        try:
            if dst.exists() and receipt.exists() and (not j['review'] or rp.exists()):
                rec=json.loads(receipt.read_text())
                assert rec['source_sha256']==j['source_sha256'] and rec['latent_sha256']==sha(dst)
                continue
            log('START',rank,ordinal,'/',len(jobs),j['job_id'])
            h,w=j['image_size_hw'];n=len(j['latent_anchor_frame_ids']);old=reuse.get(j['job_id']);reused=False
            if old and old['source_sha256']==j['source_sha256'] and old['frame_ids']==j['frame_ids'] and old['image_size_hw']==j['image_size_hw']:
                old_receipt=json.loads((PILOT/old['receipt_path']).read_text());oldpath=PILOT/old['latent_path']
                assert old_receipt['latent_sha256']==sha(oldpath)
                saved=torch.load(oldpath,map_location='cpu',weights_only=True);data=saved['latent'];reused=True
            else:
                audit,frames=read_source(j,j['frame_ids']);assert audit['source_sha256']==j['source_sha256']
                x=torch.from_numpy(np.stack([frames[i] for i in j['frame_ids']])).permute(0,3,1,2).float()
                x=F.interpolate(x,size=(h,w),mode='bilinear',align_corners=False)
                x=(x.permute(1,0,2,3).unsqueeze(0)/255*2-1).to(device=device,dtype=dtype)
                with torch.inference_mode():z=(vae.encode(x).latent_dist.mode()-mean)/std
                assert tuple(z.shape)==(1,48,n,h//16,w//16) and torch.isfinite(z).all()
                data=z[0].cpu().contiguous()
                if j['role']=='query':data=data.permute(1,2,3,0).reshape(-1,48).contiguous()
                del x,z,frames
            payload=dict(latent=data,latent_num_frames=n,latent_height=h//16,latent_width=w//16,
                text_emb=torch.load(j['text_embedding_source'],map_location='cpu',weights_only=True),instruction=j['instruction'],
                frame_ids=torch.tensor(j['frame_ids']),frame_padding_mask=torch.tensor(j['frame_padding_mask']),
                latent_anchor_frame_ids=torch.tensor(j['latent_anchor_frame_ids']),
                progress=torch.tensor(j['latent_anchor_frame_ids'],dtype=torch.float64)/(j['source_frame_count']-1),
                original_frame_count=j['source_frame_count'],source_fps=j['source_fps'],target_fps=12.5,source_frame_stride=4,
                source_valid_interval=[0,j['source_frame_count']],terminal_state_present=True,camera='observation.images.cam_high',
                sampling_policy=m['sampling_policy'],vae_config_sha256=m['vae_config_sha256'])
            dst.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,str(dst)+'.tmp');os.replace(str(dst)+'.tmp',dst)
            saved=torch.load(dst,map_location='cpu',weights_only=True);assert torch.equal(saved['latent'],data)
            del data,payload
            decoded_shape=None
            if j['review']:
                rp.parent.mkdir(parents=True,exist_ok=True)
                if reused:
                    copy_checked(PILOT/old['reconstruction_path'],rp);rgb=np.load(rp,mmap_mode='r');decoded_shape=list(rgb.shape);del rgb
                else:
                    zz=saved['latent']
                    if zz.ndim==2:zz=zz.reshape(n,h//16,w//16,48).permute(3,0,1,2)
                    with torch.inference_mode():decoded=vae.decode(zz.unsqueeze(0).to(device=device,dtype=dtype)*std+mean,return_dict=False)[0]
                    assert torch.isfinite(decoded).all()
                    rgb=((decoded[0].float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().numpy()
                    assert rgb.shape==(len(j['frame_ids']),h,w,3);np.save(rp,rgb);decoded_shape=list(rgb.shape)
                    del zz,decoded,rgb
            assert saved['progress'][0]==0 and saved['progress'][-1]==1
            write_json(receipt,dict(job_id=j['job_id'],source_sha256=j['source_sha256'],latent_sha256=sha(dst),
                latent_shape_cfhw=[48,n,h//16,w//16],decoded_shape=decoded_shape,original_frame_count=j['source_frame_count'],
                last_source_frame=j['frame_ids'][-1],padding_count=j['padding_count'],terminal_progress=1.,
                dtype=str(dtype),device=device,reused_pilot=reused,finite=True,saved_roundtrip_exact=True,seconds=time.monotonic()-started))
            del saved
            log('DONE',rank,ordinal,'/',len(jobs),j['job_id'],round(time.monotonic()-started,2))
        except Exception as e:
            import traceback
            traceback.print_exc();failures.append(dict(job_id=j['job_id'],error=repr(e)))
        if ordinal%10==0 or failures:
            write_json(out/f'worker_{rank}_status.json',dict(status='running',processed=ordinal,total=len(jobs),failures=failures))
    write_json(out/f'worker_{rank}_status.json',dict(status='complete' if not failures else 'failed',processed=len(jobs),total=len(jobs),failures=failures))
    if failures:raise RuntimeError(f'{len(failures)} worker failures')


def finalize(out):
    m=json.loads((out/'manifest.json').read_text());rows=[];receipts=[]
    for jid,j in m['jobs'].items():
        r=json.loads((out/j['receipt_path']).read_text());assert r['job_id']==jid and r['source_sha256']==j['source_sha256']
        assert (out/j['latent_path']).is_file() and r['last_source_frame']==j['source_frame_count']-1 and r['terminal_progress']==1
        assert r['finite'] and r['saved_roundtrip_exact'];receipts.append(r)
    for path,digest in m['source_manifests'].items():assert sha(path)==digest
    for split in ['train','validation']:
        old=json.loads((PREVIOUS/f'{split}.json').read_text())['samples'];new=json.loads((out/'training'/f'{split}.json').read_text())['samples']
        assert [(p['sample_id'],p['demo_id']) for p in old]==[(p['sample_id'],p['demo_id']) for p in new]
    body='<h1>Full RoboTwin head-camera dataset: 50 task checks</h1><p>2,500 episodes; original train/validation/held-out membership retained. Shared 12.5 FPS sampling and explicit original endpoints. 43 checks use validation queries with their existing training demonstrations; seven held-out pairs are separate visual diagnostics only.</p><p>Q/D labels show each video\'s own progress and source timestamp. All progress targets are continuous source-time fractions; nearest-anchor errors are recorded separately. Timing agreement is not a semantic accuracy score.</p><p><a href="manifest.json">Full dataset metadata</a> · <a href="data_config.json">New data locations and settings</a> · <a href="review_pairs.json">Frozen review pairs</a> · <a href="summary.json">Verification summary</a></p>'
    for i,s in enumerate(m['review_samples'],1):
        folder=out/'comparisons'/s['pair_id'];rp=folder/'validation.json'
        stats=render_pair(out,s,m['jobs'])
        assert stats['both_endpoints_retained'];rows.append(stats)
        body+=f'<h2>{s["task"]} — {s["split"]}</h2><p><a href="comparisons/{s["pair_id"]}/index.html">Query {s["query_episode"]} → demo {s["demo_episode"]}: all frames and videos</a></p><img loading="lazy" src="comparisons/{s["pair_id"]}/contact_sheet.png">'
        log('REVIEW EXPORT',i,'/50',s['pair_id'])
    m['status']='complete';write_json(out/'manifest.json',m)
    write_json(out/'summary.json',dict(status='complete',tasks=50,source_episodes=2500,role_specific_latents=5000,
        split_counts=m['split_counts'],existing_pair_assignments_unchanged=True,all_original_endpoints_retained=True,
        pilot_caches_reused=sum(r['reused_pilot'] for r in receipts),encoding_dtypes=sorted(set(r['dtype'] for r in receipts)),review_pairs=50,review_original_split_counts={'validation':43,'held_out_task':7},
        anchor_comparisons=sum(r['matches'] for r in rows),exported_videos=200,all_video_exports_reopened=True,pair_results=rows))
    # Five stage snapshots per task support a tractable cross-task visual screening;
    # all individual latent anchors remain available in the pair contact sheets.
    overview_dir=out/'task_overviews';overview_dir.mkdir(exist_ok=True)
    for first in range(0,50,5):
        image=Image.new('RGB',(2000,1180),'#0b1020');draw=ImageDraw.Draw(image)
        draw.text((12,8),f'Tasks {first+1}-{first+5} | original-time alignment | decoded query left / demo right',font=font(24),fill='white')
        for row,s in enumerate(m['review_samples'][first:first+5]):
            q,d=[m['jobs'][s['jobs'][role]] for role in ['query','demo']]
            qrgb,drgb=[np.load(out/j['reconstruction_path'],mmap_mode='r') for j in [q,d]];corr=matches(q,d)
            for col,p in enumerate([0,.25,.5,.75,1]):
                r=min(corr,key=lambda x:abs(x['query_progress']-p));x=col*400;y=46+row*226
                draw.text((x+5,y),s['task'],font=font(15),fill='white')
                draw.text((x+5,y+20),f"q{s['query_episode']} / d{s['demo_episode']} | {r['query_progress']:.0%} / {r['demo_progress']:.0%}",font=font(15),fill='#93c5fd')
                for shift,arr in [(4,qrgb[r['query_decoded_frame']]),(202,drgb[r['demo_decoded_frame']])]:
                    pic=Image.fromarray(arr);pic.thumbnail((194,170));image.paste(pic,(x+shift,y+46))
        name=f'tasks_{first+1:02d}_{first+5:02d}.png';image.save(overview_dir/name)
        body+=f'<p><a href="task_overviews/{name}">Five-stage overview: tasks {first+1}-{first+5}</a></p>'
    (out/'index.html').write_text(page(body));log('COMPLETE',out/'index.html')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','encode','finalize']);p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=5);a=p.parse_args()
    if a.stage=='prepare':prepare(a.out)
    elif a.stage=='encode':encode(a.out,a.rank,a.workers,a.threads)
    else:finalize(a.out)


if __name__=='__main__':main()
