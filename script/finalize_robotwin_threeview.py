#!/usr/bin/env python3
"""Validate the complete 49-task dataset, export all correspondence tables and galleries."""
import argparse,csv,json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from prepare_robotwin_threeview import OUT,CAMERAS
from robotwin_progress_visuals import sha,write_json,page,matches,log
from robotwin_threeview_review import render_pair,overviews

def finalize(out):
 m=json.loads((out/'manifest.json').read_text());jobs=m['jobs'];assert len(jobs)==9800 and len(m['episodes'])==2450 and len(m['tasks'])==49
 assert len(m['held_out_tasks'])==6 and m['dropped_tasks']==['dump_bin_bigbin']
 for name,digest in m['source_manifests'].items():assert sha(name)==digest
 assert Counter(e['split'] for e in m['episodes'])==Counter(m['split_counts'])
 def receipt(j):
  r=json.loads(Path(j['receipt_path']).read_text());assert r['job_id']==j['job_id'] and r['source_sha256']==j['source_sha256'] and Path(j['latent_path']).is_file()
  assert r['finite'] and r['saved_roundtrip_exact'] and r['camera_valid']==j['camera_valid'] and r['terminal_progress']==1
  assert r['final_anchor_frame']==j['source_frame_count']-1 and r['latent_shape_cfhw']==[48,len(j['latent_anchor_frame_ids']),j['image_size_hw'][0]//16,j['image_size_hw'][1]//16]
  assert j['frame_ids'][::4]==j['latent_anchor_frame_ids'] and len(j['frame_ids'])%4==1 and j['frame_ids'][-1]==j['source_frame_count']-1
  if not j['camera_valid']:assert r['encoding_kind']=='masked_placeholder_not_vae'
  if j['review'] and j['camera_valid']:
   a=np.load(j['reconstruction_path'],mmap_mode='r');assert a.dtype==np.uint8 and list(a.shape)==[len(j['frame_ids'])]+j['image_size_hw']+[3]
  return r
 with ThreadPoolExecutor(max_workers=8) as pool:receipts=list(pool.map(receipt,jobs.values()))
 for e in m['episodes']:
  js=[jobs[f"query/{e['demo_id']}/{c.rsplit('.',1)[-1]}"] for c in CAMERAS];assert js[0]['camera_valid']
  assert all(j['frame_ids']==js[0]['frame_ids'] and j['latent_anchor_frame_ids']==js[0]['latent_anchor_frame_ids'] and j['frame_padding_mask']==js[0]['frame_padding_mask'] for j in js)
 pairs={s:json.loads((out/'training'/f'{s}.json').read_text())['samples'] for s in ['train','validation']};tids={p['sample_id'] for p in pairs['train']};vids={p['sample_id'] for p in pairs['validation']}
 assert len(tids)==1935 and len(vids)==215 and tids.isdisjoint(vids)
 for split,ps in pairs.items():
  old=json.loads((Path(m['split_source_root'])/'training'/f'{split}.json').read_text())['samples'];assert [(p['sample_id'],p['demo_id']) for p in ps]==[(p['sample_id'],p['demo_id']) for p in old];assert len({p['task'] for p in ps})==43
  for p in ps:
   assert p['task']!='dump_bin_bigbin' and p['demo_id'] in tids and p['demo_id']!=p['sample_id']
   for c in CAMERAS:
    j=jobs[p['query_jobs'][c]];assert p['query_latent_paths'][c]==j['latent_path'] and p['query_camera_valid'][c]==j['camera_valid']
   assert jobs[p['demo_job']]['task']==p['task']
 rows=[];results=[];body='<h1>RoboTwin 49 tasks: three-view robot / head-only demonstration</h1><p>43 training tasks: 1,935 training pairs and 215 validation pairs. Six held-out tasks: 300 episodes. dump_bin_bigbin excluded; move_stapler_pad promoted. Full original head-camera timelines and endpoints retained. Both sides sampled at 12.5 FPS.</p><p><a href="README.md">Dataset layout and masks</a> · <a href="summary.json">Validation summary</a> · <a href="all_correspondences.csv">All exact matches</a> · <a href="review_notes.json">Visual review notes</a> · <a href="data_config.json">Data configuration</a> · <a href="source_audit_summary.json">Wrist-camera audit</a></p><p>In each full-resolution comparison, original RGB is above and VAE reconstructions below. Columns are query head, left wrist, right wrist, and demonstration head. Matching uses normalized original time; this is approximate supervision, not a semantic accuracy guarantee.</p>'
 for i,s in enumerate(m['review_samples'],1):
  r=render_pair(out,s,m);assert r['head_endpoints_retained'] and r['three_robot_views_synchronized'] and all(v['reopened'] for v in r['videos']);results.append(r)
  rr=json.loads((out/'comparisons'/s['pair_id']/'correspondence.json').read_text())['rows'];q,d=jobs[s['query_jobs'][CAMERAS[0]]],jobs[s['demo_job']];expected=matches(q,d)
  assert len(rr)==len(expected)
  for actual,ex in zip(rr,expected):
   assert all(actual[k]==v for k,v in ex.items());assert abs(actual['rounding_error_seconds'])<=.16000001
   assert (out/'comparisons'/s['pair_id']/f"match_{actual['match']:03d}.png").is_file()
   rows.append(dict(actual,query_camera_valid=json.dumps(actual['query_camera_valid'])))
  body+=f'<h2>{s["task"]} — {s["split"]}</h2><p><a href="comparisons/{s["pair_id"]}/index.html">{s["pair_id"]}: all images and four videos</a></p><img loading="lazy" src="comparisons/{s["pair_id"]}/contact_sheet.png">'
  log('VERIFIED REVIEW',i,'/49')
 with (out/'all_correspondences.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 overviews(out,m)
 for first in range(0,49,5):
  last=min(first+5,49);name=f'tasks_{first+1:02d}_{last:02d}.png';body+=f'<p><a href="task_overviews/{name}">Three-stage overview: tasks {first+1}–{last}</a></p>'
 (out/'index.html').write_text(page(body));kinds=Counter(r['encoding_kind'] for r in receipts);bad=[dict(job_id=j['job_id'],task=j['task'],episode=j['episode_index'],camera=j['camera'],split=j['split'],required_missing_frame_ids=j.get('required_missing_frame_ids',[])) for j in jobs.values() if not j['camera_valid']]
 summary=dict(status='complete',tasks=49,episodes=2450,split_counts=m['split_counts'],training_tasks=43,held_out_tasks=6,cache_entries=9800,encoding_kinds=dict(kinds),unavailable_camera_episodes=len(bad),unavailable_cameras=bad,all_robot_camera_timestamp_grids_equal=True,all_original_head_endpoints_retained=True,cutoffs_applied=0,pair_assignments_equal_revised_split=True,review_pairs=49,review_split_counts=dict(Counter(s['split'] for s in m['review_samples'])),anchor_comparisons=len(rows),exported_videos=196,all_video_exports_reopened=True,mean_absolute_anchor_rounding_seconds=float(np.mean([abs(r['rounding_error_seconds']) for r in rows])),max_absolute_anchor_rounding_seconds=max(abs(r['rounding_error_seconds']) for r in rows),training_started=False,training_integration_pending=['per-camera cache path resolution','camera conditioning/loss validity masks','terminal action masks','progress supervision'],pair_results=results)
 write_json(out/'summary.json',summary);write_json(out/'artifact_validation.json',{k:v for k,v in summary.items() if k!='pair_results'})
 m['status']='complete';write_json(out/'manifest.json',m);cfg=json.loads((out/'data_config.json').read_text());cfg['status']='Preprocessing complete; training integration pending.';write_json(out/'data_config.json',cfg)
 log('COMPLETE',out,'kinds',dict(kinds),'matches',len(rows))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);a=p.parse_args();finalize(a.out)
