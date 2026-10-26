#!/usr/bin/env python3
"""Version the 49-task split without modifying existing caches or prior manifests."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/mnt/oss_models/va_wam_icl/zero-wam/robotwin_progress_head_v1'));p.add_argument('--out',type=Path,default=Path('/mnt/oss_models/va_wam_icl/zero-wam/robotwin_progress_split49_v1'));a=p.parse_args()
 source=a.source;out=a.out;drop='dump_bin_bigbin';promote='move_stapler_pad';seed=42
 before={str(source/f):digest(source/f) for f in ['manifest.json','training/train.json','training/validation.json','data_config.json']}
 old=json.loads((source/'manifest.json').read_text());m=deepcopy(old)
 assert promote in old['held_out_tasks'] and old['task_splits'][drop]['train']
 ranked=sorted(range(50),key=lambda i:hashlib.sha256(f'{seed}:{promote}:{i}'.encode()).hexdigest());val=sorted(ranked[:5]);train=sorted(set(range(50))-set(val))
 m['schema_version']='robotwin_progress_split49_v1';m['status']='split_metadata_complete';m['cache_source_root']=str(source)
 m['tasks']=[t for t in old['tasks'] if t!=drop];m['held_out_tasks']=[t for t in old['held_out_tasks'] if t!=promote];m['dropped_tasks']=[drop]
 del m['task_splits'][drop];m['task_splits'][promote]=dict(train=train,validation=val,held_out_task=[])
 m['episodes']=[e for e in m['episodes'] if e['task']!=drop]
 for e in m['episodes']:
  if e['task']==promote:e['split']='train' if e['episode_index'] in train else 'validation'
  e['demo_latent_path']=str(source/old['jobs']['demo/'+e['demo_id']]['latent_path'])
 eps={e['demo_id']:e for e in m['episodes']}
 m['jobs']={jid:j for jid,j in m['jobs'].items() if j['task']!=drop}
 for jid,j in m['jobs'].items():
  j['split']=eps[j['demo_id']]['split'];j['review']=False
  for key in ['latent_path','receipt_path','reconstruction_path']:j[key]=str(source/j[key])
 m['review_samples']=[]
 m['split_counts']=dict(train=1935,validation=215,held_out_task=300)
 m['source_manifests']=before
 m['split_change']=dict(dropped_task=drop,promoted_task=promote,seed=seed,preserved_training_tasks=42,
  reason='User-requested removal after temporal-alignment review; replacement selected for coherent inspected stages and relatively consistent durations. This is a custom revised split, not the original benchmark split.',
  previous_visual_reviews='The source directory retains the historical 50-task review; those seven diagnostic pairs do not define the new evaluation set.',
  observation_plan=dict(robot=['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist'],demonstration=['observation.images.cam_high'],wrist_preprocessing_status='pending'))
 pairs={}
 for split in ['train','validation']:
  prev=json.loads((source/'training'/f'{split}.json').read_text())['samples'];pairs[split]=[deepcopy(p) for p in prev if p['task']!=drop]
  for qi in train if split=='train' else val:
   q=eps[f'{promote}-episode_{qi:06d}'];pool=[i for i in train if i!=qi]
   di=min(pool,key=lambda i:hashlib.sha256(f"pair:{seed}:{q['demo_id']}:{i}".encode()).hexdigest());d=eps[f'{promote}-episode_{di:06d}']
   qj,dj=[m['jobs'][role+'/'+e['demo_id']] for role,e in [('query',q),('demo',d)]]
   pairs[split].append(dict(sample_id=q['demo_id'],task=promote,split=split,query_episode=qi,demo_episode=di,demo_id=d['demo_id'],
    robot_video_path=f"{Path(q['repo_id']).name}/videos/chunk-000/episode_{qi:06d}.mp4",demo_latent_path=dj['latent_path'],target_text_emb_path=qj['text_embedding_source'],demo_text_emb_path=dj['text_embedding_source'],
    target_instruction=q['instruction'],demo_instruction=d['instruction'],query_id=q['demo_id'],pair_id=f'{promote}_q{qi:03d}_d{di:03d}',camera='observation.images.cam_high',jobs=dict(query=qj['job_id'],demo=dj['job_id']),query_latent_path=qj['latent_path']))
  pairs[split].sort(key=lambda p:(p['task'],p['query_episode']))
  assert [(p['sample_id'],p['demo_id']) for p in pairs[split] if p['task']!=promote]==[(p['sample_id'],p['demo_id']) for p in sorted(prev,key=lambda p:(p['task'],p['query_episode'])) if p['task']!=drop]
  write(out/'training'/f'{split}.json',dict(schema_version='zero_wam_robot_pairs_v1',strict=True,samples=pairs[split]))
 tids={p['sample_id'] for p in pairs['train']};vids={p['sample_id'] for p in pairs['validation']}
 assert len(m['tasks'])==49 and len(m['held_out_tasks'])==6 and len(m['episodes'])==2450 and len(m['jobs'])==4900
 assert len(tids)==1935 and len(vids)==215 and tids.isdisjoint(vids)
 for split,ps in pairs.items():
  assert len({p['task'] for p in ps})==43
  assert {p['sample_id'] for p in ps}=={e['demo_id'] for e in eps.values() if e['split']==split}
  for pair in ps:
   assert pair['demo_id'] in tids and pair['demo_id']!=pair['sample_id'] and eps[pair['demo_id']]['task']==pair['task']
   for key in ['query_latent_path','demo_latent_path','target_text_emb_path','demo_text_emb_path']:assert Path(pair[key]).is_file()
 held=[dict(e,query_latent_path=m['jobs']['query/'+e['demo_id']]['latent_path']) for e in eps.values() if e['split']=='held_out_task'];assert len(held)==300
 write(out/'training/held_out_episodes.json',dict(split='held_out_task',episodes=held,note='Six held-out tasks. Final evaluation query/reference partition and pair manifest remain pending; earlier five-reference/45-query plan was a proposal.'))
 write(out/'manifest.json',m)
 cfg=json.loads((source/'data_config.json').read_text());cfg.update(dataset_root=str(out),icl_manifest_path=str(out/'training/train.json'),validation_manifest_path=str(out/'training/validation.json'),held_out_tasks=m['held_out_tasks'],dropped_tasks=[drop],excluded_task_names=sorted(m['held_out_tasks']+[drop]),expected_num_train_tasks=43,cache_source_root=str(source),status='Split updated; existing head-only caches referenced. Three-view robot preprocessing and training integration pending.')
 write(out/'data_config.json',cfg)
 write(out/'threeview_preprocessing_plan.json',dict(split_manifest=str(out/'manifest.json'),cache_source_root=str(source),tasks=m['tasks'],episodes=2450,robot_camera_order=m['split_change']['observation_plan']['robot'],demonstration_camera='observation.images.cam_high',reuse_query_head_caches=2450,reuse_demonstration_head_caches=2450,new_wrist_encodes_required=4900,target_fps=12.5,retain_original_endpoint=True,cutoffs_allowed=False,progress_timeline='Original complete head-camera interval',status='not_started'))
 assert all(digest(Path(f))==h for f,h in before.items())
 report=dict(status='passed',active_tasks=49,train_tasks=43,held_out_tasks=6,episodes=2450,train_pairs=1935,validation_pairs=215,held_out_episodes=300,dropped_task=drop,promoted_task=promote,promoted_train_episodes=train,promoted_validation_episodes=val,unaffected_tasks_and_pairs_preserved=True,all_pair_demonstrations_in_training_pool=True,no_self_pairs=True,original_artifacts_unchanged=True,existing_cache_references=4900,training_started=False)
 write(out/'validation.json',report)
 (out/'README.md').write_text(f'''# RoboTwin 49-task split\n\nDropped `{drop}` entirely and promoted `{promote}` from held-out to training/validation. This is a custom revised protocol.\n\n- 43 training tasks: 1,935 training pairs (45/task), 215 validation pairs (5/task).\n- Six held-out tasks: 300 episodes (50/task). Final evaluation pair assignments are not created yet.\n- 49 active tasks, 2,450 source episodes.\n- The other 42 training tasks retain their exact episode memberships and demonstration assignments.\n- The promoted task uses the original SHA-256 seed-42 splitting and pairing rules. Demonstrations come only from its 45 training episodes and never equal their query.\n\nHeld-out tasks: {', '.join(m['held_out_tasks'])}.\n\n`manifest.json` and `training/` are the authoritative revised split. `data_config.json` references existing head-only caches; its exclusion list includes both the six held-out tasks and the dropped task, because all 50 raw task folders still exist. Older artifacts are preserved as provenance and must not be used as the active split.\n\n`threeview_preprocessing_plan.json` records the accepted next camera arrangement: three robot views and a head-only demonstration. Reuse 2,450 robot-head and 2,450 demonstration-head caches; generate 4,900 wrist caches with matching timestamps, preserved endpoints, and explicit missing-camera handling. Wrist preprocessing and model training have not started. No existing tensor or source video was modified.\n''')
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()
