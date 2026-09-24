#!/usr/bin/env python3
"""Re-encode synchronized real-frame intervals for source videos with decode errors."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from robotwin_data_utils import MODEL_ROOT, sha256, write_json, write_video, comparison_frames
from prepare_robotwin_icl_full import server_for


def read_interval(path, frame_ids):
    wanted=set(frame_ids); frames={}
    with av.open(str(path)) as container:
        stream=container.streams.video[0]; stream.codec_context.thread_count=1
        for packet in container.demux(stream):
            try:
                for frame in packet.decode():
                    position=float(frame.pts*stream.time_base)*50
                    index=round(position)
                    assert abs(position-index)<1e-5
                    if index in wanted:
                        frames[index]=frame.to_ndarray(format='rgb24')
            except av.error.FFmpegError:
                # The audit established the valid interval; every requested
                # real timestamp must still be present below, or this fails.
                continue
    assert set(frames)==wanted,(str(path),sorted(wanted-set(frames)))
    video=torch.from_numpy(np.stack([frames[i] for i in frame_ids])).permute(0,3,1,2).float()
    video=F.interpolate(video,size=(224,288),mode='bilinear',align_corners=False)
    return video.permute(1,0,2,3).unsqueeze(0).contiguous()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name',default='robotwin_clean')
    p.add_argument('--model-path',type=Path,default=MODEL_ROOT)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    assert Path(a.run_name).name==a.run_name and a.run_name not in ('.','..')
    data=a.model_path/'robotwin_latents'/a.run_name; run=a.model_path/'runs'/a.run_name
    plan=json.loads((run/'source_repair_plan.json').read_text())
    manifest=json.loads((data/'manifest.json').read_text())
    server=server_for(a) if plan else None
    empty=torch.load(server.job_config.empty_text_emb_path,map_location='cpu',weights_only=True) if plan else None
    results=[]
    for r in manifest['records']:
        if r['demo_id'] not in plan: continue
        repair=plan[r['demo_id']]
        frame_ids=list(range(repair['valid_start'],repair['valid_end'],4))
        count=1+4*((len(frame_ids)-1)//4); frame_ids=frame_ids[:count]
        assert count>=5,'Valid interval is too short for a next-observation target'
        key=r['demo_id']+'-'+r['camera'].rsplit('.',1)[1]
        path=data/r['target_latent_path']; receipt=run/'receipts'/(key+'.json')
        if receipt.is_file():
            old=json.loads(receipt.read_text())
            if old.get('source_interval_repaired') and old['frame_ids']==frame_ids and old['latent_sha256']==sha256(path):
                results.append(old); continue
            backup=run/'pre_repair_receipts'; backup.mkdir(exist_ok=True)
            shutil.copyfile(receipt,backup/receipt.name)
        video=read_interval(r['source_video_path'],frame_ids)
        with torch.inference_mode():
            mu=server.vae.encode((video/255*2-1).to(a.device,dtype=server.dtype)).latent_dist.mode()
            mean=torch.tensor(server.vae.config.latents_mean,device=mu.device)
            std=torch.tensor(server.vae.config.latents_std,device=mu.device)
            latent=server.normalize_latents(mu,mean,1/std)[0].cpu()
        expected=(48,(count-1)//4+1,14,18)
        assert tuple(latent.shape)==expected and torch.isfinite(latent).all()
        assert expected[1]*16<=r['source_frame_count']-frame_ids[0]+16
        payload={'latent':latent.permute(1,2,3,0).reshape(-1,48).contiguous(),
            'latent_num_frames':expected[1],'latent_height':14,'latent_width':18,
            'frame_ids':torch.tensor(frame_ids),'text_emb':empty.clone(),'instruction':r['instruction'],
            'text_conditioning':'empty_pending_instruction_cache','source_frame_stride':4,'source_fps':50,
            'source_valid_interval':[repair['valid_start'],repair['valid_end']],'source_decoder':'PyAV/libdav1d'}
        path.parent.mkdir(parents=True,exist_ok=True); torch.save(payload,path)
        loaded=torch.load(path,map_location='cpu',weights_only=True)
        torch.testing.assert_close(loaded['latent'],payload['latent'],rtol=0,atol=0)
        with torch.inference_mode(): decoded=server.decode_one_video(latent[None].to(a.device),'np')[0]
        assert np.isfinite(decoded).all()
        decoded=np.rint(np.clip(decoded,0,1)*255).astype(np.uint8)
        source=video[0].permute(1,2,3,0).round().clamp(0,255).byte().numpy()
        assert source.shape==decoded.shape
        mse=float(np.mean((source.astype(np.float32)-decoded.astype(np.float32))**2))
        out=run/'interval_repair_review'/key; out.mkdir(parents=True,exist_ok=True)
        pairs=list(comparison_frames(source,decoded)); write_video(out/'comparison.mp4',pairs,12.5)
        indices=np.linspace(0,len(pairs)-1,3).round().astype(int)
        Image.fromarray(np.concatenate([pairs[i] for i in indices],axis=0)).save(out/'contact_sheet.jpg',quality=95)
        report={'demo_id':r['demo_id'],'camera':r['camera'],'split':r['split'],'latent_shape_cfhw':list(expected),
            'latent_sha256':sha256(path),'source_sha256':sha256(Path(r['source_video_path'])),
            'source_frames_declared':r['source_frame_count'],'frame_ids':frame_ids,'encoded_frames':count,
            'finite':True,'saved_roundtrip_exact':True,'source_interval_repaired':True,
            'source_valid_interval':[repair['valid_start'],repair['valid_end']],
            'repair_reason':repair['reason'],'padding_or_interpolation_of_missing_frames':False,
            'reconstruction_psnr_db':float(10*np.log10(255**2/max(mse,1e-12))),
            'original_timestamps_preserved':True,'exported_video_fully_decoded':True}
        write_json(receipt,report); results.append(report)
        print('Repaired',key,'frames',frame_ids[0],frame_ids[-1],flush=True)
    assert len(results)==len(plan)*3
    write_json(data/'valid_intervals.json',plan)
    write_json(run/'interval_repairs.json',{'affected_episodes':len(plan),'reencoded_camera_latents':len(results),
        'original_timestamps_preserved':True,'synthetic_frames_added':False,'results':results})

if __name__=='__main__': main()
