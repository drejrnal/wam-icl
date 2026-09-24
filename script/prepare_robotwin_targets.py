#!/usr/bin/env python3
"""Encode every RoboTwin target camera with native layout and action-aligned timing."""
import argparse
import json
import logging
from pathlib import Path
import sys
import time
from robotwin_data_utils import MODEL_ROOT, REPO_ROOT, sha256, write_json, write_video, comparison_frames
from prepare_robotwin_icl_full import server_for

CAMERAS=['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist']


def read_target(path, expected_count):
    import imageio.v2 as imageio
    import numpy as np
    import torch
    import torch.nn.functional as F
    reader=imageio.get_reader(str(path))
    frames=[]; count=0
    try:
        fps=float(reader.get_meta_data()['fps'])
        for i,frame in enumerate(reader):
            if i%4==0: frames.append(frame)
            count=i+1
    finally:
        reader.close()
    if count!=expected_count or fps!=50:
        raise ValueError(f'{path}: count/fps {count}/{fps}, expected {expected_count}/50')
    sampled_count=len(frames)
    valid_count=1+4*((sampled_count-1)//4)
    frames=torch.from_numpy(np.stack(frames[:valid_count])).permute(0,3,1,2).float()
    frames=F.interpolate(frames,size=(224,288),mode='bilinear',align_corners=False)
    return frames.permute(1,0,2,3).unsqueeze(0).contiguous(),list(range(0,valid_count*4,4)),sampled_count


def initialize(a):
    source=json.loads(a.demo_manifest.read_text())
    records=[]
    for r in source['episodes']:
        repo=Path(r['repo_id'])
        for camera in CAMERAS:
            path=Path(r['source_video_path']).parent.parent/camera/Path(r['source_video_path']).name
            assert path.is_file(),path
            end=r['source_frame_count']
            rel=Path(repo.name)/'latents'/path.parent.parent.name/camera/f"episode_{r['episode_index']:06d}_0_{end}.pth"
            records.append({**r,'camera':camera,'source_video_path':str(path),'target_latent_path':str(rel)})
    assert len(records)==7500
    a.output.mkdir(parents=True,exist_ok=True); a.run.mkdir(parents=True,exist_ok=True)
    m={'schema_version':'zero_wam_target_latents_v1','checkpoint_root':str(a.model_path),
       'source_demo_manifest':str(a.demo_manifest),'height':224,'width':288,'source_stride':4,'normalization_order':'float32_then_vae_dtype','camera_order':CAMERAS,
       'text_conditioning':'temporary empty embedding; instruction embedding cache will be integrated before training', 'records':records}
    if (a.output/'manifest.json').is_file():
        assert json.loads((a.output/'manifest.json').read_text())==m,'Existing manifest differs'
    else: write_json(a.output/'manifest.json',m)
    write_json(a.run/'status.json',{'status':'initialized','camera_videos':7500,'episodes':2500})
    print('Initialized 7500 camera videos / 2500 episodes',flush=True)


def worker(a):
    import torch
    torch.set_num_threads(4)
    server=server_for(a)
    empty=torch.load(server.job_config.empty_text_emb_path,map_location='cpu',weights_only=True)
    records=json.loads((a.output/'manifest.json').read_text())['records'][a.rank::a.world_size]
    write_json(a.run/f'environment_{a.rank}.json',{'script_sha256':sha256(Path(__file__)),
       'vae_config_sha256':sha256(a.model_path/'vae/config.json'),'model_root':str(a.model_path),
       'device':a.device,'torch':torch.__version__,'dtype':str(server.dtype),'height':224,'width':288,'source_stride':4})
    failures=[]; start=time.monotonic()
    receipt_dir=a.run/'receipts'; receipt_dir.mkdir(exist_ok=True)
    for ordinal,r in enumerate(records):
        key=r['demo_id']+'-'+r['camera'].rsplit('.',1)[1]
        path=a.output/r['target_latent_path']; receipt=receipt_dir/(key+'.json')
        try:
            if receipt.is_file() and path.is_file():
                if json.loads(receipt.read_text())['latent_sha256']==sha256(path):
                    continue
                logging.warning('Re-encoding checksum mismatch: %s', key)
            t=time.monotonic()
            video,frame_ids,sampled_count=read_target(r['source_video_path'],r['source_frame_count'])
            with torch.inference_mode():
                mu=server.vae.encode((video/255*2-1).to(a.device,dtype=server.dtype)).latent_dist.mode()
                mean=torch.tensor(server.vae.config.latents_mean,device=mu.device)
                std=torch.tensor(server.vae.config.latents_std,device=mu.device)
                latent=server.normalize_latents(mu,mean,1/std)[0].cpu()
            expected=(48,(len(frame_ids)-1)//4+1,14,18)
            assert tuple(latent.shape)==expected and torch.isfinite(latent).all()
            assert expected[1]*16<=r['source_frame_count']+16,'Insufficient action rows'
            payload={'latent':latent.permute(1,2,3,0).reshape(-1,48).contiguous(),
                'latent_num_frames':expected[1],'latent_height':14,'latent_width':18,
                'frame_ids':torch.tensor(frame_ids,dtype=torch.int64),'text_emb':empty.clone(),
                'instruction':r['instruction'],'text_conditioning':'empty_pending_instruction_cache',
                'source_frame_stride':4,'source_fps':50}
            path.parent.mkdir(parents=True,exist_ok=True); torch.save(payload,path)
            loaded=torch.load(path,map_location='cpu',weights_only=True)
            torch.testing.assert_close(loaded['latent'],payload['latent'],rtol=0,atol=0)
            torch.testing.assert_close(loaded['frame_ids'],payload['frame_ids'],rtol=0,atol=0)
            write_json(receipt,{'demo_id':r['demo_id'],'camera':r['camera'],'split':r['split'],
                'latent_shape_cfhw':list(expected),'latent_sha256':sha256(path),
                'source_sha256':sha256(Path(r['source_video_path'])),'source_frames_verified':r['source_frame_count'],
                'frame_ids':frame_ids,'sampled_frames':sampled_count,'encoded_frames':len(frame_ids),
                'omitted_sampled_tail_frames':sampled_count-len(frame_ids),'finite':True,'saved_roundtrip_exact':True,
                'seconds':time.monotonic()-t})
            logging.info('DONE %d/%d %s %.2fs',ordinal+1,len(records),key,time.monotonic()-t)
        except Exception as e:
            logging.exception('FAILED %s',key); failures.append({'key':key,'error':repr(e)})
        write_json(a.run/f'worker_{a.rank}_status.json',{'status':'running','processed':ordinal+1,'total':len(records),'failures':failures,'seconds':time.monotonic()-start})
    write_json(a.run/f'worker_{a.rank}_status.json',{'status':'failed' if failures else 'complete','processed':len(records),'total':len(records),'failures':failures,'seconds':time.monotonic()-start})
    if failures: raise RuntimeError(f'{len(failures)} camera videos failed')


def verify(a):
    import numpy as np
    import torch
    from PIL import Image
    records=json.loads((a.output/'manifest.json').read_text())['records']
    server=server_for(a)
    selected={'adjust_bottle-episode_000000','place_container_plate-episode_000020','open_microwave-episode_000041'}
    summaries=[]; groups={}
    for r in records:
        key=r['demo_id']+'-'+r['camera'].rsplit('.',1)[1]
        receipt=json.loads((a.run/'receipts'/(key+'.json')).read_text())
        assert receipt['finite'] and receipt['saved_roundtrip_exact']
        assert (a.output/r['target_latent_path']).is_file()
        previous=groups.setdefault(r['demo_id'],receipt['frame_ids'])
        assert previous==receipt['frame_ids'],'Unsynchronized cameras'
        if r['demo_id'] not in selected: continue
        payload=torch.load(a.output/r['target_latent_path'],map_location='cpu',weights_only=True)
        latent=payload['latent'].reshape(payload['latent_num_frames'],14,18,48).permute(3,0,1,2)[None]
        with torch.inference_mode(): decoded=server.decode_one_video(latent.to(a.device),'np')[0]
        assert np.isfinite(decoded).all()
        decoded=np.rint(np.clip(decoded,0,1)*255).astype(np.uint8)
        raw,ids,_=read_target(r['source_video_path'],r['source_frame_count'])
        reference=raw[0].permute(1,2,3,0).round().clamp(0,255).byte().numpy()
        assert reference.shape==decoded.shape
        mse=float(np.mean((reference.astype(np.float32)-decoded.astype(np.float32))**2))
        out=a.run/'reconstruction_review'/key; out.mkdir(parents=True,exist_ok=True)
        pairs=list(comparison_frames(reference,decoded)); write_video(out/'comparison.mp4',pairs,12.5)
        indices=np.linspace(0,len(pairs)-1,5).round().astype(int)
        Image.fromarray(np.concatenate([pairs[i] for i in indices],axis=0)).save(out/'contact_sheet.jpg',quality=95)
        summaries.append({'key':key,'psnr_db':float(10*np.log10(255**2/max(mse,1e-12))),
            'decoded_frames':len(decoded),'latent_shape':list(latent.shape),'video_export_verified':True})
        logging.info('DECODED %s %.2fdB',key,summaries[-1]['psnr_db'])
    assert len(groups)==2500 and len(summaries)==9
    write_json(a.run/'reconstruction_summary.json',{'samples':summaries,'visual_review':'pending'})
    write_json(a.run/'status.json',{'status':'encoded_and_verified','camera_latents':7500,'episodes':2500,
        'synchronized_camera_frame_ids':True,'native_combined_shape':'[48,F,14,54]','reconstruction_samples':9,
        'text_conditioning':'empty_pending_instruction_cache'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['init','worker','verify'])
    p.add_argument('--run-name',default='robotwin_clean')
    p.add_argument('--model-path',type=Path,default=MODEL_ROOT)
    p.add_argument('--demo-manifest',type=Path,default=MODEL_ROOT/'robotwin_demo/icl_demo_train/manifest.json')
    p.add_argument('--rank',type=int,default=0); p.add_argument('--world-size',type=int,default=2); p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    assert Path(a.run_name).name==a.run_name and a.run_name not in ('.','..') and 0<=a.rank<a.world_size
    a.output=a.model_path/'robotwin_latents'/a.run_name; a.run=a.model_path/'runs'/a.run_name
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    {'init':initialize,'worker':worker,'verify':verify}[a.stage](a)
if __name__=='__main__': main()
