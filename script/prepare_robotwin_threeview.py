#!/usr/bin/env python3
"""Synchronized three-view robot caches, head-only demonstrations, revised 49-task split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib,json,math,os,time
from pathlib import Path
import av,numpy as np
from robotwin_progress_visuals import log,sha,write_json,sample_indices
ROOT=Path('/mnt/oss_models/va_wam_icl/zero-wam')
SPLIT=ROOT/'robotwin_progress_split49_v1'
HEAD=ROOT/'robotwin_progress_head_v1'
OUT=ROOT/'robotwin_progress_threeview_v1'
CAMERAS=['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist']


def read_camera(job,requested=()):
    wanted=set(requested);frames={};ids=[];errors=[];offgrid=[]
    with av.open(job['source_video_path']) as c:
        s=c.streams.video[0];s.codec_context.thread_count=1
        for packet in c.demux(s):
            try:
                for f in packet.decode():
                    if f.pts is None:errors.append('missing PTS');continue
                    value=float(f.pts*f.time_base)*job['source_fps'];idx=round(value)
                    if abs(value-idx)>1e-5:offgrid.append(value)
                    ids.append(idx)
                    if idx in wanted:frames[idx]=f.to_ndarray(format='rgb24')
            except av.error.FFmpegError as e:errors.append(str(e))
    expected=set(range(job['source_frame_count']));missing=sorted(expected-set(ids));required_missing=sorted(set(job['frame_ids'])-set(ids))
    result=dict(source_sha256=sha(job['source_video_path']),decoded_frames=len(ids),expected_frames=job['source_frame_count'],missing_indices=missing,required_missing=required_missing,extra_indices=sorted(set(ids)-expected),duplicate_timestamps=len(ids)-len(set(ids)),off_grid=offgrid,decode_errors=errors,complete=ids==list(range(job['source_frame_count'])) and not errors)
    result['camera_valid']=not(required_missing or result['extra_indices'] or result['duplicate_timestamps'] or offgrid)
    if wanted and (not result['camera_valid'] or set(frames)!=wanted):raise ValueError(f"Requested frames unavailable: {job['job_id']}: {required_missing}")
    return result,frames


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():log('Using frozen manifest',out/'manifest.json');return
    s=json.loads((SPLIT/'manifest.json').read_text());h=json.loads((HEAD/'manifest.json').read_text());jobs={}
    assert len(s['episodes'])==2450 and len(s['tasks'])==49 and 'dump_bin_bigbin' not in s['tasks']
    for e in s['episodes']:
        timing=sample_indices(e['source_frame_count'],e['source_fps'])
        for role,camera in [('query',c) for c in CAMERAS]+[('demo',CAMERAS[0])]:
            suffix=camera.rsplit('.',1)[-1];jid=f"{role}/{e['demo_id']}/{suffix}";old=h['jobs'][role+'/'+e['demo_id']]
            j=dict(e,**timing,job_id=jid,role=role,camera=camera,image_size_hw=[224,288] if role=='query' else [320,480],text_embedding_source=old['text_embedding_source'],review=False,camera_valid=True)
            j['receipt_path']=str(out/'receipts'/role/suffix/(e['demo_id']+'.json'));j['reconstruction_path']=str(out/'reconstructions'/role/suffix/(e['demo_id']+'.npy'))
            if camera==CAMERAS[0]:
                j.update(latent_path=str(HEAD/old['latent_path']),source_receipt_path=str(HEAD/old['receipt_path']),source_reconstruction_path=str(HEAD/old['reconstruction_path']),source_sha256=old['source_sha256'],reuse_head_cache=True)
            else:
                source=Path(e['source_video_path']);j['source_video_path']=str(source.parent.parent/camera/source.name)
                j.update(latent_path=str(out/'query_latents'/Path(e['repo_id']).name/'latents/chunk-000'/camera/f"episode_{e['episode_index']:06d}_0_{e['source_frame_count']}.pth"),reuse_head_cache=False)
            jobs[jid]=j
    wrist=[j for j in jobs.values() if not j['reuse_head_cache']]
    def audit(j):
        p=out/'source_audits'/j['camera'].rsplit('.',1)[-1]/(j['demo_id']+'.json')
        if p.exists():
            a=json.loads(p.read_text())
            if a['source_sha256']==sha(j['source_video_path']):return j['job_id'],a
        a=read_camera(j)[0];write_json(p,a);return j['job_id'],a
    bad=[];partial=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(jid,a) in enumerate(pool.map(audit,wrist),1):
            jobs[jid].update(source_sha256=a['source_sha256'],camera_valid=a['camera_valid'],source_missing_frame_ids=a['missing_indices'],required_missing_frame_ids=a['required_missing'],source_frame_available=[f not in a['missing_indices'] for f in jobs[jid]['frame_ids']])
            if not a['camera_valid']:bad.append(dict(job_id=jid,**a))
            if not a['complete']:partial.append(dict(job_id=jid,**a))
            if i%200==0:log('WRIST AUDIT',i,'/4900')
    write_json(out/'source_audit_summary.json',dict(wrist_clips=4900,incomplete_clips=len(partial),unavailable_camera_episodes=len(bad),partial_clips_with_required_frames_available=len(partial)-len(bad),affected=partial,policy='No cutoffs. If any required frame is unavailable, mask the entire affected camera for this episode; no imputed RGB targets. Head and other views retain original endpoints.'))
    def enrich(pair):
        p=deepcopy(pair);qid=p['sample_id'];did=p['demo_id'];qjobs={c:f'query/{qid}/{c.rsplit(".",1)[-1]}' for c in CAMERAS};djid=f'demo/{did}/cam_high'
        p.update(query_jobs=qjobs,demo_job=djid,query_latent_paths={c:jobs[j]['latent_path'] for c,j in qjobs.items()},query_camera_valid={c:jobs[j]['camera_valid'] for c,j in qjobs.items()},demo_latent_path=jobs[djid]['latent_path'],camera_order=CAMERAS,demonstration_camera=CAMERAS[0])
        p.pop('jobs',None);p.pop('camera',None);p.pop('query_latent_path',None)
        return p
    pairs={split:[enrich(p) for p in json.loads((SPLIT/'training'/f'{split}.json').read_text())['samples']] for split in ['train','validation']}
    for split,ps in pairs.items():write_json(out/'training'/f'{split}.json',dict(schema_version='zero_wam_robot_pairs_threeview_v1',strict=True,samples=ps))
    review=[]
    for task in s['tasks']:
        if task not in s['held_out_tasks']:
            p=deepcopy(min((p for p in pairs['validation'] if p['task']==task),key=lambda p:hashlib.sha256(('full-review:42:'+p['sample_id']).encode()).hexdigest()))
        else:
            old=next(p for p in h['review_samples'] if p['task']==task);p=enrich(old)
        p.update(review_only=True)
        review.append(p)
        for jid in list(p['query_jobs'].values())+[p['demo_job']]:jobs[jid]['review']=True
    held=[]
    for e in s['episodes']:
        if e['split']=='held_out_task':held.append(dict(e,query_latent_paths={c:jobs[f"query/{e['demo_id']}/{c.rsplit('.',1)[-1]}"]['latent_path'] for c in CAMERAS},query_camera_valid={c:jobs[f"query/{e['demo_id']}/{c.rsplit('.',1)[-1]}"]['camera_valid'] for c in CAMERAS},demo_latent_path=jobs[f"demo/{e['demo_id']}/cam_high"]['latent_path']))
    write_json(out/'training/held_out_episodes.json',dict(episodes=held,note='300 episodes in six tasks; final evaluation reference/query partition remains pending.'))
    m=dict(schema_version='robotwin_progress_threeview_v1',status='prepared',episodes=s['episodes'],tasks=s['tasks'],held_out_tasks=s['held_out_tasks'],dropped_tasks=s['dropped_tasks'],task_splits=s['task_splits'],split_counts=s['split_counts'],jobs=jobs,review_samples=review,camera_order=CAMERAS,demonstration_camera=CAMERAS[0],target_fps=12.5,sampling_policy=h['sampling_policy'],vae_path=h['vae_path'],vae_config_sha256=h['vae_config_sha256'],cache_source_root=str(HEAD),split_source_root=str(SPLIT),source_manifests={str(p):sha(p) for p in [SPLIT/'manifest.json',SPLIT/'training/train.json',SPLIT/'training/validation.json',HEAD/'manifest.json']})
    write_json(out/'review_pairs.json',dict(samples=review,selection='43 deterministic validation pairs; six historical held-out diagnostic pairs; no selection by observed alignment quality.'))
    cfg=json.loads((SPLIT/'data_config.json').read_text());cfg.update(dataset_root=str(out),icl_manifest_path=str(out/'training/train.json'),validation_manifest_path=str(out/'training/validation.json'),robot_latent_path=str(out/'query_latents'),robot_latent_roots={c:str(HEAD/'query_latents' if c==CAMERAS[0] else out/'query_latents') for c in CAMERAS},obs_cam_keys=CAMERAS,camera_order=CAMERAS,requires_per_camera_latent_paths=True,requires_camera_validity_masks=True,status='Preprocessing in progress; training integration pending.',training_integration_note='Resolve query_latent_paths per camera. Exclude unavailable camera tokens from observation conditioning and future-video loss. Do not treat masked placeholders as encoded RGB. Apply frame/action-tail masks and progress supervision. No training launched.')
    write_json(out/'data_config.json',cfg);write_json(out/'manifest.json',m);log('PREPARED',len(jobs),'jobs;',len(bad),'unavailable cameras')


def encode(out,rank,workers,threads):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    import diffusers.utils.import_utils as di
    import transformers.utils.import_utils as ti
    di._xformers_available=di._bitsandbytes_available=ti._bitsandbytes_available=False
    from diffusers import AutoencoderKLWan
    cuda=torch.cuda.is_available();device=f'cuda:{rank%torch.cuda.device_count()}' if cuda else 'cpu';dtype=torch.bfloat16 if cuda else torch.float32
    m=json.loads((out/'manifest.json').read_text());v=AutoencoderKLWan.from_pretrained(m['vae_path'],torch_dtype=dtype,local_files_only=True).to(device).eval();v.requires_grad_(False)
    mean=torch.tensor(v.config.latents_mean,device=device,dtype=dtype).reshape(1,48,1,1,1);std=torch.tensor(v.config.latents_std,device=device,dtype=dtype).reshape(1,48,1,1,1)
    jobs=sorted(m['jobs'].values(),key=lambda j:(j['review'],not j['reuse_head_cache'],len(j['frame_ids'])),reverse=True)[rank::workers];failures=[]
    for ordinal,j in enumerate(jobs,1):
        dst=Path(j['latent_path']);receipt=Path(j['receipt_path']);rp=Path(j['reconstruction_path']);started=time.monotonic()
        try:
            if receipt.exists() and dst.exists() and (not j['review'] or not j['camera_valid'] or rp.exists()):
                rec=json.loads(receipt.read_text());assert rec['source_sha256']==j['source_sha256'] and rec['latent_sha256']==sha(dst)
            else:
                log('START',rank,ordinal,'/',len(jobs),j['job_id']);n=len(j['latent_anchor_frame_ids']);height,width=j['image_size_hw'];encoding_kind='reused_head_vae' if j['reuse_head_cache'] else ('vae' if j['camera_valid'] else 'masked_placeholder_not_vae')
                if j['reuse_head_cache']:
                    old=json.loads(Path(j['source_receipt_path']).read_text());assert old['source_sha256']==j['source_sha256'] and old['finite'] and old['terminal_progress']==1
                    digest=old['latent_sha256'];stored_dtype=old['dtype']
                else:
                    if j['camera_valid']:
                        audit,frames=read_camera(j,j['frame_ids']);assert audit['source_sha256']==j['source_sha256']
                        x=torch.from_numpy(np.stack([frames[i] for i in j['frame_ids']])).permute(0,3,1,2).float();x=F.interpolate(x,size=(height,width),mode='bilinear',align_corners=False);x=(x.permute(1,0,2,3).unsqueeze(0)/255*2-1).to(device=device,dtype=dtype)
                        with torch.inference_mode():z=(v.encode(x).latent_dist.mode()-mean)/std
                        assert tuple(z.shape)==(1,48,n,height//16,width//16) and torch.isfinite(z).all();data=z[0].cpu();del x,z,frames
                        data=data.permute(1,2,3,0).reshape(-1,48).contiguous()
                    else:data=torch.zeros((n*(height//16)*(width//16),48),dtype=dtype)
                    payload=dict(latent=data,latent_num_frames=n,latent_height=height//16,latent_width=width//16,text_emb=torch.load(j['text_embedding_source'],weights_only=True,map_location='cpu'),instruction=j['instruction'],camera=j['camera'],camera_valid=j['camera_valid'],latent_valid_mask=torch.full((n,),j['camera_valid'],dtype=torch.bool),encoding_kind=encoding_kind,frame_ids=torch.tensor(j['frame_ids']),frame_padding_mask=torch.tensor(j['frame_padding_mask']),source_frame_available=torch.tensor(j['source_frame_available']),latent_anchor_frame_ids=torch.tensor(j['latent_anchor_frame_ids']),progress=torch.tensor(j['latent_anchor_frame_ids'],dtype=torch.float64)/(j['source_frame_count']-1),original_frame_count=j['source_frame_count'],source_fps=j['source_fps'],target_fps=12.5,source_frame_stride=4,source_valid_interval=[0,j['source_frame_count']],original_endpoint_requested=True,terminal_rgb_available=j['camera_valid'],sampling_policy=m['sampling_policy'],vae_config_sha256=m['vae_config_sha256'])
                    dst.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,str(dst)+'.tmp');os.replace(str(dst)+'.tmp',dst);saved=torch.load(dst,weights_only=True,map_location='cpu');assert torch.equal(saved['latent'],data) and saved['progress'][-1]==1;digest=sha(dst);stored_dtype=str(dtype);del saved,payload,data
                decoded_shape=None
                if j['review'] and j['camera_valid']:
                    rp.parent.mkdir(parents=True,exist_ok=True);src=Path(j.get('source_reconstruction_path','/nonexistent'))
                    if src.is_file():
                        import shutil
                        shutil.copyfile(src,rp);rgb=np.load(rp,mmap_mode='r');decoded_shape=list(rgb.shape);del rgb
                    else:
                        saved=torch.load(dst,weights_only=True,map_location='cpu');z=saved['latent']
                        if z.ndim==2:z=z.reshape(n,height//16,width//16,48).permute(3,0,1,2)
                        with torch.inference_mode():decoded=v.decode(z.unsqueeze(0).to(device=device,dtype=dtype)*std+mean,return_dict=False)[0]
                        assert torch.isfinite(decoded).all();rgb=((decoded[0].float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().numpy();decoded_shape=list(rgb.shape);assert decoded_shape==[len(j['frame_ids']),height,width,3];np.save(rp,rgb);del z,saved,decoded,rgb
                write_json(receipt,dict(job_id=j['job_id'],source_sha256=j['source_sha256'],latent_sha256=digest,hash_verification='inherited from validated head-cache receipt' if j['reuse_head_cache'] else 'computed after save/reload',encoding_kind=encoding_kind,camera_valid=j['camera_valid'],latent_shape_cfhw=[48,n,height//16,width//16],original_frame_count=j['source_frame_count'],final_anchor_frame=j['latent_anchor_frame_ids'][-1],terminal_progress=1.,finite=True,saved_roundtrip_exact=True,dtype=stored_dtype,decoded_shape=decoded_shape,seconds=time.monotonic()-started))
                log('DONE',rank,ordinal,'/',len(jobs),round(time.monotonic()-started,2))
        except Exception as e:
            import traceback
            traceback.print_exc();failures.append(dict(job_id=j['job_id'],error=repr(e)))
        if ordinal%20==0:write_json(out/f'worker_{rank}_status.json',dict(status='running',processed=ordinal,total=len(jobs),failures=failures))
    write_json(out/f'worker_{rank}_status.json',dict(status='complete' if not failures else 'failed',processed=len(jobs),total=len(jobs),failures=failures))
    if failures:raise RuntimeError(f'{len(failures)} failures')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','encode']);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=5);a=p.parse_args()
    if a.stage=='prepare':prepare(a.out)
    else:encode(a.out,a.rank,a.workers,a.threads)
if __name__=='__main__':main()
