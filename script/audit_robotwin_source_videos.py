#!/usr/bin/env python3
"""Audit decoded timestamps without synthesizing missing frames."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import av

ROOT=Path('/mnt/oss_models/va_wam_icl/zero-wam')
RUN=ROOT/'runs/robotwin_clean'
MANIFEST=ROOT/'robotwin_latents/robotwin_clean/manifest.json'


def inspect(r):
    frames=[]; errors=[]; bad_timestamps=[]
    with av.open(r['source_video_path']) as container:
        stream=container.streams.video[0]
        stream.codec_context.thread_count=1
        for packet in container.demux(stream):
            try:
                for frame in packet.decode():
                    if frame.pts is None:
                        bad_timestamps.append(None); continue
                    position=float(frame.pts*stream.time_base)*50
                    index=round(position)
                    if abs(position-index)>1e-5: bad_timestamps.append(position)
                    frames.append(index)
            except av.error.FFmpegError as e:
                errors.append({'packet_pts':packet.pts,'message':str(e)})
    expected=set(range(r['source_frame_count'])); seen=set(frames)
    missing=sorted(expected-seen)
    return {'demo_id':r['demo_id'],'camera':r['camera'],'source_video_path':r['source_video_path'],
        'expected_frames':r['source_frame_count'],'decoded_frames':len(frames),'missing_indices':missing,
        'extra_indices':sorted(seen-expected),'duplicate_timestamps':len(frames)-len(seen),
        'bad_timestamps':bad_timestamps,'decode_errors':errors}


def main():
    import argparse
    global RUN, MANIFEST
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name',default='robotwin_clean')
    args=parser.parse_args()
    assert Path(args.run_name).name==args.run_name and args.run_name not in ('.','..')
    RUN=ROOT/'runs'/args.run_name
    MANIFEST=ROOT/'robotwin_latents'/args.run_name/'manifest.json'
    records=json.loads(MANIFEST.read_text())['records']; results=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,result in enumerate(pool.map(inspect,records)):
            results.append(result)
            if (i+1)%500==0: print('Audited',i+1,flush=True)
    groups={}
    for r in results: groups.setdefault(r['demo_id'],[]).append(r)
    repairs={}
    for key,cameras in groups.items():
        assert len(cameras)==3
        assert not any(r['bad_timestamps'] or r['extra_indices'] or r['duplicate_timestamps'] for r in cameras),(key,'invalid timestamps')
        if not any(r['missing_indices'] or r['decode_errors'] for r in cameras): continue
        n=cameras[0]['expected_frames']; missing=set().union(*(set(r['missing_indices']) for r in cameras))
        intervals=[]; start=0
        for i in range(n+1):
            if i==n or i in missing:
                if i>start: intervals.append((start,i))
                start=i+1
        best=max(intervals,key=lambda span:span[1]-span[0]) if intervals else (0,0)
        repairs[key]={'valid_start':best[0],'valid_end':best[1],'original_frames':n,
            'all_valid_intervals':intervals,'missing_indices_union':sorted(missing),
            'cameras':cameras,'reason':'Decode errors/missing timestamps; use longest shared contiguous real-frame interval, without padding or timestamp shifts.'}
    report={'camera_videos':len(results),'episodes':len(groups),'decoder':'PyAV/libdav1d; one decoder thread per video',
        'timestamp_grid_fps':50,'affected_episodes':len(repairs),'affected_camera_videos':sum(bool(r['missing_indices'] or r['decode_errors']) for r in results),
        'repairs':repairs,'results':results}
    (RUN/'source_video_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    (RUN/'source_repair_plan.json').write_text(json.dumps(repairs,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['results','repairs']},indent=2),flush=True)
    print({key:(x['valid_start'],x['valid_end'],x['original_frames']) for key,x in repairs.items()},flush=True)

if __name__=='__main__': main()
