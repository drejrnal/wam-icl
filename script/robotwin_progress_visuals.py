"""Shared full-interval sampling and visual verification helpers."""

import csv, hashlib, html, json, math, os, shutil, tempfile, time

from pathlib import Path

from fractions import Fraction

import av

import numpy as np

from PIL import Image, ImageDraw, ImageFont

FPS = 12.5

def log(*xs):
    print(time.strftime('%H:%M:%S'), *xs, flush=True)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)

def sample_indices(count, source_fps, target_fps=FPS):
    if count < 1 or not 0 < target_fps <= source_fps or not math.isfinite(source_fps):
        raise ValueError('Invalid source count/FPS')
    n = math.floor((count - 1) * target_fps / source_fps + 1e-9)
    ids = [math.floor(k * source_fps / target_fps + 1e-9) for k in range(n + 1)]
    if ids[-1] != count - 1:
        ids.append(count - 1)
    real = len(ids)
    pad = (-(real - 1)) % 4
    ids += [count - 1] * pad
    assert len(ids) % 4 == 1 and ids[-1] == count - 1
    return dict(frame_ids=ids, frame_padding_mask=[False] * real + [True] * pad,
                real_sample_count=real, padding_count=pad, latent_anchor_frame_ids=ids[::4])

def read_source(ep, requested=None):
    indices, errors, found = [], [], {}
    requested = set(requested or [])
    with av.open(ep['source_video_path']) as c:
        stream = c.streams.video[0]
        stream.codec_context.thread_count = 1
        for packet in c.demux(stream):
            try:
                for frame in packet.decode():
                    if frame.pts is None:
                        errors.append('Missing PTS')
                        continue
                    pos = float(frame.pts * frame.time_base) * ep['source_fps']
                    idx = round(pos)
                    if abs(pos - idx) > 1e-5:
                        errors.append(f'Off-grid timestamp {pos}')
                    indices.append(idx)
                    if idx in requested:
                        found[idx] = frame.to_ndarray(format='rgb24')
            except av.error.FFmpegError as e:
                errors.append(str(e))
    ok = not errors and indices == list(range(ep['source_frame_count']))
    audit = dict(complete=ok, expected_frames=ep['source_frame_count'], decoded_frames=len(indices),
                 missing_indices=sorted(set(range(ep['source_frame_count'])) - set(indices)),
                 duplicate_timestamps=len(indices) - len(set(indices)), errors=errors,
                 source_sha256=sha(ep['source_video_path']))
    if requested and (not ok or set(found) != requested):
        raise ValueError(f"Incomplete head video: {ep['demo_id']}: {audit}")
    return audit, found

def font(n):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)

def video(path,frames,fps):
    frames=iter(frames);first=next(frames)
    height,width=first.shape[:2];count=0
    import itertools
    # MP4 finalization seeks backwards; OSS object-backed mounts only support sequential writes.
    # Finalize on local storage, then upload the closed file and verify the uploaded copy.
    with tempfile.TemporaryDirectory(prefix='robotwin_pilot_video_') as tmp:
        local=Path(tmp)/path.name
        with av.open(str(local),'w') as c:
            s=c.add_stream('libx264',rate=fps);s.width=width;s.height=height;s.pix_fmt='yuv420p'
            s.options={'crf':'20','preset':'fast','threads':'2'}
            for arr in itertools.chain([first],frames):
                count+=1
                for packet in s.encode(av.VideoFrame.from_ndarray(arr,format='rgb24')):c.mux(packet)
            for packet in s.encode():c.mux(packet)
        shutil.copyfile(local,path)
    with av.open(str(path)) as c:
        c.streams.video[0].codec_context.thread_count=1
        n=sum(1 for _ in c.decode(video=0))
    assert n==count
    return dict(path=str(path),frames=n,fps=str(fps),width=width,height=height,reopened=True)

def matches(q,d):
    rows=[];da=d['latent_anchor_frame_ids']
    for k,f in enumerate(q['latent_anchor_frame_ids']):
        p=f/(q['source_frame_count']-1);ideal=p*(d['source_frame_count']-1)
        j=min(range(len(da)),key=lambda i:abs(da[i]-ideal));dp=da[j]/(d['source_frame_count']-1)
        rows.append(dict(match=k+1,query_latent=k,query_decoded_frame=4*k,query_source_frame=f,
            query_seconds=f/q['source_fps'],query_progress=p,demo_latent=j,demo_decoded_frame=4*j,
            demo_source_frame=da[j],demo_seconds=da[j]/d['source_fps'],demo_progress=dp,
            ideal_demo_source_frame=ideal,ideal_demo_seconds=ideal/d['source_fps'],
            rounding_error_seconds=(da[j]-ideal)/d['source_fps'],progress_error=dp-p))
    return rows

def card(q,d,r):
    im=Image.new('RGB',(648,304),'#111827');draw=ImageDraw.Draw(im)
    for x,label,p,t,z,color in [(10,'Q',r['query_progress'],r['query_seconds'],r['query_latent'],'#86efac'),
                               (310,'D',r['demo_progress'],r['demo_seconds'],r['demo_latent'],'#93c5fd')]:
        draw.text((x,7),f"{label} {p:.2%}",font=font(19),fill=color)
        draw.text((x,35),f'z{z} | {t:.2f}s',font=font(16),fill=color)
    im.paste(Image.fromarray(q),(10,62))
    im.paste(Image.fromarray(d).resize((336,224)),(310,62))
    return im

def panel(qraw,draw,qrec,drec,title,subtitle):
    im=Image.new('RGB',(1316,1128),'#111827');dd=ImageDraw.Draw(im)
    dd.text((12,8),title,font=font(21),fill='white');dd.text((12,40),subtitle,font=font(17),fill='#cbd5e1')
    labels=['Original query RGB','Original demonstration RGB','VAE query reconstruction','VAE demonstration reconstruction']
    for k,arr in enumerate([qraw,draw,qrec,drec]):
        x=12+(k%2)*652;y=72+(k//2)*522
        dd.text((x,y+3),labels[k],font=font(17),fill='#86efac' if k%2==0 else '#93c5fd')
        pic=Image.fromarray(arr);pic.thumbnail((640,480))
        im.paste(pic,(x+(640-pic.width)//2,y+30+(480-pic.height)//2))
    return im

def _render_pair_unlocked(out,sample,jobs):
    folder=out/'comparisons'/sample['pair_id'];folder.mkdir(parents=True,exist_ok=True)
    q,d=(jobs[sample['jobs'][r]] for r in ['query','demo'])
    qdec,ddec=(np.load(out/j['reconstruction_path']) for j in [q,d])
    qr,dr=(read_source(j,j['frame_ids'])[1] for j in [q,d])
    rows=matches(q,d);write_json(folder/'correspondence.json',dict(pair_id=sample['pair_id'],rows=rows))
    with (folder/'correspondence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    sheet=Image.new('RGB',(1968,104+304*math.ceil(len(rows)/3)),'#0b1020');sd=ImageDraw.Draw(sheet)
    sd.text((16,10),f"{sample['task']} | query {sample['query_episode']} -> demo {sample['demo_episode']} | {len(rows)} matches",font=font(25),fill='white')
    sd.text((16,45),'Full head-camera episodes; both 12.5 FPS; original endpoints retained.',font=font(19),fill='#cbd5e1')
    sd.text((16,72),'Q/D labels show each video\'s own progress and time. Latent anchors are matched by normalized time.',font=font(18),fill='#fbbf24')
    panels=[]
    for k,r in enumerate(rows):
        qi,di=r['query_decoded_frame'],r['demo_decoded_frame']
        sheet.paste(card(qdec[qi],ddec[di],r),(8+(k%3)*656,104+(k//3)*304))
        subtitle=f"Q z{r['query_latent']} {r['query_seconds']:.2f}s ({r['query_progress']:.2%}) | D z{r['demo_latent']} {r['demo_seconds']:.2f}s ({r['demo_progress']:.2%}) | ideal D {r['ideal_demo_seconds']:.3f}s"
        full=panel(qr[r['query_source_frame']],dr[r['demo_source_frame']],qdec[qi],ddec[di],sample['pair_id']+f' | match {k+1}/{len(rows)}',subtitle)
        full.save(folder/f'match_{k+1:03d}.png');panels.append(np.asarray(full))
    sheet.save(folder/'contact_sheet.png')
    videos=[video(folder/'matched_pairs.mp4',(p for p in panels for _ in range(5)),5)]
    dense_rows=[]
    def dense():
        for k,f in enumerate(q['frame_ids'][:q['real_sample_count']]):
            p=f/(q['source_frame_count']-1);ideal=p*(d['source_frame_count']-1)
            j=min(range(d['real_sample_count']),key=lambda i:abs(d['frame_ids'][i]-ideal));df=d['frame_ids'][j]
            dp=df/(d['source_frame_count']-1)
            dense_rows.append(dict(query_source_frame=f,query_progress=p,demo_source_frame=df,demo_progress=dp,ideal_demo_source_frame=ideal))
            yield np.asarray(panel(qr[f],dr[df],qdec[k],ddec[j],sample['pair_id']+' | normalized-time playback; demo retimed',
                f'Q {f/q["source_fps"]:.2f}s ({p:.2%}) | D {df/d["source_fps"]:.2f}s ({dp:.2%}) | VAE padding omitted'))
    videos.append(video(folder/'dense_aligned.mp4',dense(),Fraction(25,2)))
    write_json(folder/'dense_correspondence.json',dense_rows)
    for role,arr in [('query',qdec),('demo',ddec)]:
        videos.append(video(folder/f'{role}_decoded.mp4',arr,Fraction(25,2)))
    stats=dict(pair_id=sample['pair_id'],task=sample['task'],query_frames=q['source_frame_count'],demo_frames=d['source_frame_count'],
        query_latents=len(q['latent_anchor_frame_ids']),demo_latents=len(d['latent_anchor_frame_ids']),matches=len(rows),
        both_endpoints_retained=rows[-1]['query_progress']==rows[-1]['demo_progress']==1,
        mean_absolute_rounding_seconds=float(np.mean([abs(r['rounding_error_seconds']) for r in rows])),
        max_absolute_rounding_seconds=max(abs(r['rounding_error_seconds']) for r in rows),
        max_absolute_progress_difference=max(abs(r['progress_error']) for r in rows),videos=videos,
        semantic_alignment='Requires visual review; timing residual is not a semantic accuracy score.')
    write_json(folder/'validation.json',stats)
    links=' '.join(f'<a href="match_{i:03d}.png">Match {i}</a>' for i in range(1,len(rows)+1))
    body=f'<h1>{html.escape(sample["pair_id"])}</h1><p><a href="../../index.html">All tasks</a> · <a href="correspondence.csv">Exact correspondence CSV</a></p><img src="contact_sheet.png"><p>{links}</p>'
    for name,title in [('matched_pairs','Sparse latent matches; one second each'),('dense_aligned','Dense normalized-time alignment; padding excluded'),('query_decoded','Query reconstruction; includes VAE padding'),('demo_decoded','Demonstration reconstruction; includes VAE padding')]:
        body+=f'<h2>{title}</h2><video controls preload="metadata" src="{name}.mp4"></video><p><a href="{name}.mp4">Open/download video</a></p>'
    for role in ['query','demo']:
        body+=f'<p><a href="../../{jobs[sample["jobs"][role]]["latent_path"]}">{role} latent</a></p>'
    (folder/'index.html').write_text(page(body))
    return stats

def page(body):
    return '<!doctype html><meta charset="utf-8"><title>RoboTwin head-camera alignment review</title><style>body{background:#0b1020;color:#e5e7eb;font:17px system-ui;max-width:1500px;margin:32px auto;padding:16px}a{color:#93c5fd}img,video{max-width:100%;height:auto}video{max-height:800px}td,th{padding:8px;text-align:left}p{line-height:1.6}</style>'+body


def render_pair(out,sample,jobs):
    # Local locks coordinate early visual exports with finalization on OSS.
    import fcntl
    folder=out/'comparisons'/sample['pair_id']
    token=hashlib.sha256(str(folder).encode()).hexdigest()
    with open('/tmp/robotwin_review_'+token+'.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/'validation.json').exists() and (folder/'index.html').exists():
            return json.loads((folder/'validation.json').read_text())
        return _render_pair_unlocked(out,sample,jobs)
