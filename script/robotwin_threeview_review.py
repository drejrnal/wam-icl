"""Original/reconstructed three-view robot vs head-only demonstration galleries."""
import csv,fcntl,hashlib,html,json,math,time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from robotwin_progress_visuals import font,matches,page,video,write_json,log
from prepare_robotwin_threeview import CAMERAS,OUT,read_camera


def paste(im,arr,box):
    pic=Image.fromarray(arr);pic.thumbnail((box[2],box[3]));im.paste(pic,(box[0]+(box[2]-pic.width)//2,box[1]+(box[3]-pic.height)//2))

def panel(raw,decoded,title,subtitle):
    im=Image.new('RGB',(2640,1120),'#0b1020');draw=ImageDraw.Draw(im);draw.text((10,8),title,font=font(27),fill='white');draw.text((10,44),subtitle,font=font(21),fill='#93c5fd')
    labels=['Query head','Query left wrist','Query right wrist','Demonstration head']
    for row,arrays in enumerate([raw,decoded]):
        for col,arr in enumerate(arrays):
            x=col*660+10;y=80+row*520;draw.text((x,y),('Original RGB: ' if row==0 else 'VAE reconstruction: ')+labels[col],font=font(20),fill='#86efac' if col<3 else '#93c5fd')
            if arr is None:draw.text((x+20,y+150),'CAMERA UNAVAILABLE / MASKED',font=font(21),fill='#fbbf24')
            else:paste(im,arr,(x,y+30,640,480))
    return im


def render_pair(out,s,m):
    folder=out/'comparisons'/s['pair_id'];token=hashlib.sha256(str(folder).encode()).hexdigest()
    with open('/tmp/robotwin_threeview_'+token+'.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/'validation.json').exists() and (folder/'index.html').exists():return json.loads((folder/'validation.json').read_text())
        folder.mkdir(parents=True,exist_ok=True);js=[m['jobs'][s['query_jobs'][c]] for c in CAMERAS]+[m['jobs'][s['demo_job']]];q,d=js[0],js[-1]
        decoded=[np.load(j['reconstruction_path']) if j['camera_valid'] else None for j in js];original=[read_camera(j,j['frame_ids'])[1] if j['camera_valid'] else None for j in js];rows=matches(q,d)
        for row in rows:row.update(pair_id=s['pair_id'],task=s['task'],split=s['split'],query_camera_valid=[j['camera_valid'] for j in js[:3]])
        write_json(folder/'correspondence.json',dict(rows=rows));csvrows=[dict(r,query_camera_valid=json.dumps(r['query_camera_valid'])) for r in rows]
        with (folder/'correspondence.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
        sheet=Image.new('RGB',(2640,90+350*math.ceil(len(rows)/2)),'#0b1020');draw=ImageDraw.Draw(sheet);draw.text((10,8),s['pair_id']+' | all nearest-time latent matches',font=font(28),fill='white');draw.text((10,46),'VAE reconstructions: query head / left wrist / right wrist | demonstration head',font=font(23),fill='#93c5fd');small=[]
        def arrays(qf,df,qi,di):return ([None if a is None else a[qf if i<3 else df] for i,a in enumerate(original)],[None if a is None else a[qi if i<3 else di] for i,a in enumerate(decoded)])
        for k,row in enumerate(rows):
            raw,rec=arrays(row['query_source_frame'],row['demo_source_frame'],row['query_decoded_frame'],row['demo_decoded_frame']);subtitle=f"Q z{row['query_latent']} {row['query_seconds']:.2f}s ({row['query_progress']:.2%}) | D z{row['demo_latent']} {row['demo_seconds']:.2f}s ({row['demo_progress']:.2%}) | ideal D {row['ideal_demo_seconds']:.3f}s"
            im=panel(raw,rec,s['pair_id']+f' | match {k+1}/{len(rows)}',subtitle);im.save(folder/f'match_{k+1:03d}.png');small.append(np.asarray(im.resize((1584,672))))
            x=(k%2)*1320;y=90+(k//2)*350;draw.text((x+8,y),f"#{k+1} Q {row['query_progress']:.1%} {row['query_seconds']:.2f}s | D {row['demo_progress']:.1%} {row['demo_seconds']:.2f}s",font=font(23),fill='white')
            for col,arr in enumerate(rec):
                if arr is not None:paste(sheet,arr,(x+col*330+4,y+40,320,260))
        sheet.save(folder/'contact_sheet.png');videos=[video(folder/'matched_pairs.mp4',(im for im in small for _ in range(5)),5)];dense_rows=[]
        def dense():
            for qi,qf in enumerate(q['frame_ids'][:q['real_sample_count']]):
                p=qf/(q['source_frame_count']-1);ideal=p*(d['source_frame_count']-1);di=min(range(d['real_sample_count']),key=lambda i:abs(d['frame_ids'][i]-ideal));df=d['frame_ids'][di];dp=df/(d['source_frame_count']-1);dense_rows.append(dict(query_source_frame=qf,demo_source_frame=df,query_progress=p,demo_progress=dp,ideal_demo_source_frame=ideal))
                raw,rec=arrays(qf,df,qi,di);yield np.asarray(panel(raw,rec,s['pair_id']+' | normalized-time playback; demonstration retimed',f'Q {qf/q["source_fps"]:.2f}s ({p:.2%}) | D {df/d["source_fps"]:.2f}s ({dp:.2%}) | padding omitted').resize((1584,672)))
        videos.append(video(folder/'dense_aligned.mp4',dense(),Fraction(25,2)));write_json(folder/'dense_correspondence.json',dense_rows)
        qvideo=(np.concatenate([a[i] if a is not None else np.zeros((224,288,3),dtype=np.uint8) for a in decoded[:3]],axis=1) for i in range(len(q['frame_ids'])))
        videos.append(video(folder/'query_threeview_decoded.mp4',qvideo,Fraction(25,2)));videos.append(video(folder/'demo_head_decoded.mp4',decoded[-1],Fraction(25,2)))
        result=dict(pair_id=s['pair_id'],task=s['task'],split=s['split'],matches=len(rows),query_original_frames=q['source_frame_count'],demo_original_frames=d['source_frame_count'],query_decoded_frames=len(q['frame_ids']),demo_decoded_frames=len(d['frame_ids']),camera_valid=[j['camera_valid'] for j in js],three_robot_views_synchronized=all(j['frame_ids']==q['frame_ids'] for j in js[:3]),head_endpoints_retained=rows[-1]['query_progress']==rows[-1]['demo_progress']==1,mean_absolute_rounding_seconds=float(np.mean([abs(r['rounding_error_seconds']) for r in rows])),videos=videos)
        body=f'<h1>{html.escape(s["pair_id"])}</h1><p><a href="../../index.html">All tasks</a> · <a href="correspondence.csv">Exact timestamps/progress</a></p><p>Each full image has original RGB above and VAE reconstructions below. Columns: query head, left wrist, right wrist, demonstration head. Q/D timestamps and progress belong to their respective episodes. Normalized time is an approximate correspondence, not a semantic guarantee.</p><img src="contact_sheet.png"><p>'+' '.join(f'<a href="match_{i:03d}.png">Match {i}</a>' for i in range(1,len(rows)+1))+'</p>'
        for name,label in [('matched_pairs','Sparse latent matches, one second per pair'),('dense_aligned','Dense normalized-time alignment; demonstration retimed; padding omitted'),('query_threeview_decoded','Three-view query reconstruction; includes endpoint padding'),('demo_head_decoded','Head-only demonstration reconstruction; includes endpoint padding')]:body+=f'<h2>{label}</h2><video controls preload="metadata" src="{name}.mp4"></video><p><a href="{name}.mp4">Open/download</a></p>'
        (folder/'index.html').write_text(page(body));write_json(folder/'validation.json',result);return result


def export_ready(out):
    m=json.loads((out/'manifest.json').read_text());pending=list(m['review_samples']);active={};done=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for future,s in list(active.items()):
                if future.done():future.result();done.append(s['pair_id']);del active[future];log('REVIEW READY',len(done),'/49',s['pair_id']);write_json(out/'review_export_status.json',dict(complete=len(done),total=49,pairs=done))
            for s in list(pending):
                if len(active)>=2:break
                jobs=[m['jobs'][jid] for jid in list(s['query_jobs'].values())+[s['demo_job']]]
                if all(Path(j['receipt_path']).is_file() and (not j['camera_valid'] or Path(j['reconstruction_path']).is_file()) for j in jobs):active[pool.submit(render_pair,out,s,m)]=s;pending.remove(s)
            if pending or active:time.sleep(5)
    log('All 49 comparison exports ready')


def overviews(out,m):
    root=out/'task_overviews';root.mkdir(exist_ok=True)
    for first in range(0,49,5):
        samples=m['review_samples'][first:first+5];im=Image.new('RGB',(2640,60+230*len(samples)),'#0b1020');draw=ImageDraw.Draw(im);draw.text((8,8),'Reconstructed query head / left wrist / right wrist | demo head; stages near 25%, 50%, 100%',font=font(27),fill='white')
        for row,s in enumerate(samples):
            js=[m['jobs'][s['query_jobs'][c]] for c in CAMERAS]+[m['jobs'][s['demo_job']]];arr=[np.load(j['reconstruction_path'],mmap_mode='r') if j['camera_valid'] else None for j in js];corr=matches(js[0],js[-1])
            for col,p in enumerate([.25,.5,1]):
                rr=min(corr,key=lambda r:abs(r['query_progress']-p));x=col*880;y=60+row*230;draw.text((x+4,y),s['pair_id']+f" | Q {rr['query_progress']:.1%} / D {rr['demo_progress']:.1%}",font=font(19),fill='#93c5fd')
                for k,a in enumerate(arr):
                    if a is not None:paste(im,a[rr['query_decoded_frame'] if k<3 else rr['demo_decoded_frame']],(x+k*220+3,y+30,214,180))
        im.save(root/f'tasks_{first+1:02d}_{first+len(samples):02d}.png')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);a=p.parse_args();export_ready(a.out)
