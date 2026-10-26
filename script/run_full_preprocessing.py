#!/usr/bin/env python3
"""Resume full preprocessing and export the frozen one-pair-per-task review."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path('/mnt/oss_models/va_wam_icl/zero-wam/robotwin_progress_head_v1'))
    parser.add_argument('--log-dir',type=Path,required=True);parser.add_argument('--workers',type=int,default=4);a=parser.parse_args()
    a.log_dir.mkdir(parents=True,exist_ok=True)
    code=Path(__file__).resolve().parent/'prepare_robotwin_progress_head.py'
    subprocess.run([sys.executable,'-u',str(code),'prepare','--out',str(a.out)],check=True)
    cpus=sorted(os.sched_getaffinity(0));processes=[];handles=[]
    for rank in range(a.workers):
        group=cpus[rank*len(cpus)//a.workers:(rank+1)*len(cpus)//a.workers]
        threads=max(1,min(5,len(group)));handle=(a.log_dir/f'encode_worker_{rank}.log').open('w');handles.append(handle)
        env=dict(os.environ,OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),TOKENIZERS_PARALLELISM='false',PYTHONFAULTHANDLER='1')
        processes.append(subprocess.Popen([sys.executable,'-u',str(code),'encode','--out',str(a.out),'--rank',str(rank),'--workers',str(a.workers),'--threads',str(threads)],
            env=env,stdout=handle,stderr=subprocess.STDOUT,preexec_fn=lambda group=group:os.sched_setaffinity(0,group)))
    print('Encoder processes:',[p.pid for p in processes],flush=True)
    while any(p.poll() is None for p in processes):
        time.sleep(20)
        statuses=[]
        for rank in range(a.workers):
            f=a.out/f'worker_{rank}_status.json'
            if f.exists():statuses.append(json.loads(f.read_text()))
        print('Progress:',sum(s['processed'] for s in statuses),'/5000;',sum(len(s['failures']) for s in statuses),'recorded failures',flush=True)
    codes=[p.wait() for p in processes]
    for handle in handles:handle.close()
    (a.out/'logs').mkdir(exist_ok=True)
    for f in a.log_dir.glob('encode_worker_*.log'):shutil.copy2(f,a.out/'logs'/f.name)
    if any(codes):raise RuntimeError(f'Encoding failed: {codes}; inspect logs and resume.')
    subprocess.run([sys.executable,'-u',str(code),'finalize','--out',str(a.out)],check=True)


if __name__=='__main__':main()
