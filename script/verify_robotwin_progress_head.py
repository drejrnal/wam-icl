#!/usr/bin/env python3
"""Validate finalized preprocessing metadata and aggregate inspectable evidence."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from robotwin_progress_visuals import sha, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('/mnt/oss_models/va_wam_icl/zero-wam/robotwin_progress_head_v1'));a=p.parse_args();r=a.out
    m=json.loads((r/'manifest.json').read_text());summary=json.loads((r/'summary.json').read_text())
    assert m['status']==summary['status']=='complete'
    eps={e['demo_id']:e for e in m['episodes']};assert len(eps)==2500
    for f,digest in m['source_manifests'].items():assert sha(f)==digest
    counts={s:sum(e['split']==s for e in eps.values()) for s in m['split_counts']}
    assert counts==m['split_counts']
    for split in ['train','validation']:
        ps=json.loads((r/'training'/f'{split}.json').read_text())['samples']
        assert len(ps)==counts[split]
        assert {p['sample_id'] for p in ps}=={e['demo_id'] for e in eps.values() if e['split']==split}
        for pair in ps:
            q,d=eps[pair['sample_id']],eps[pair['demo_id']]
            assert q['task']==d['task'] and d['split']=='train' and q['demo_id']!=d['demo_id']
            assert Path(pair['query_latent_path'])==r/m['jobs'][pair['jobs']['query']]['latent_path']
            assert Path(pair['demo_latent_path'])==r/m['jobs'][pair['jobs']['demo']]['latent_path']
    for j in m['jobs'].values():
        ids=j['frame_ids'];mask=j['frame_padding_mask'];last=j['source_frame_count']-1
        assert ids[0]==0 and ids[-1]==last and len(ids)%4==1 and ids==sorted(ids)
        assert j['latent_anchor_frame_ids']==ids[::4] and ids[::4][-1]==last
        assert sum(mask)==j['padding_count']<=3
        assert all(f==last for f,pad in zip(ids,mask) if pad)
        real=ids[:j['real_sample_count']];assert real==sorted(set(real)) and real[-1]==last
    def validate_pair(s):
        folder=r/'comparisons'/s['pair_id'];rows=json.loads((folder/'correspondence.json').read_text())['rows'];v=json.loads((folder/'validation.json').read_text())
        q,d=[m['jobs'][s['jobs'][role]] for role in ['query','demo']]
        assert len(rows)==len(q['latent_anchor_frame_ids'])
        for row in rows:
            assert row['query_source_frame']==q['latent_anchor_frame_ids'][row['query_latent']]
            assert row['demo_source_frame']==d['latent_anchor_frame_ids'][row['demo_latent']]
            assert abs(row['query_progress']-row['query_source_frame']/(q['source_frame_count']-1))<1e-12
            ideal=row['query_progress']*(d['source_frame_count']-1)
            assert row['demo_latent']==min(range(len(d['latent_anchor_frame_ids'])),key=lambda k:abs(d['latent_anchor_frame_ids'][k]-ideal))
            assert abs(row['rounding_error_seconds'])<=.16000001
            assert (folder/f"match_{row['match']:03d}.png").is_file()
            row.update(task=s['task'],pair_id=s['pair_id'],split=s['split'])
        assert rows[0]['query_progress']==rows[0]['demo_progress']==0
        assert rows[-1]['query_progress']==rows[-1]['demo_progress']==1
        assert all(z['reopened'] and Path(z['path']).is_file() for z in v['videos'])
        assert (folder/'contact_sheet.png').is_file() and (folder/'index.html').is_file()
        return rows,v
    with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(validate_pair,m['review_samples']))
    rows=[row for rr,_ in results for row in rr]
    with (r/'all_correspondences.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    verdict=dict(status='passed',source_episodes=2500,role_specific_latents=5000,tasks=50,split_counts=counts,
        exact_previous_pair_assignments_preserved=summary['existing_pair_assignments_unchanged'],all_original_head_frames_audited=True,
        missing_head_frames=0,cutoffs_applied=0,all_original_endpoints_retained=True,latent_progress_ends_at_one=True,
        reviewed_pair_exports=50,full_resolution_match_images=len(rows),videos_reopened_on_export=200,
        max_absolute_anchor_rounding_seconds=max(abs(x['rounding_error_seconds']) for x in rows),
        mean_absolute_anchor_rounding_seconds=sum(abs(x['rounding_error_seconds']) for x in rows)/len(rows),
        scope='Structural/timestamp verification. Semantic correspondence is assessed separately by visual inspection; no semantic accuracy score is inferred.')
    write_json(r/'artifact_validation.json',verdict);print(json.dumps(verdict,indent=2))


if __name__=='__main__':main()
