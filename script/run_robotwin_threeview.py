#!/usr/bin/env python3
"""Resumable four-worker preprocessing; local logs work with object-backed storage."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('/mnt/oss_models/va_wam_icl/zero-wam/robotwin_progress_threeview_v1'));p.add_argument('--log-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.log_dir.mkdir(parents=True,exist_ok=True);code=Path(__file__).parent/'prepare_robotwin_threeview.py'
 subprocess.run([sys.executable,'-u',str(code),'prepare','--out',str(a.out)],check=True)
 cpus=sorted(os.sched_getaffinity(0));ps=[];handles=[]
 for rank in range(a.workers):
  group=cpus[rank*len(cpus)//a.workers:(rank+1)*len(cpus)//a.workers];threads=min(5,len(group));h=(a.log_dir/f'worker_{rank}.log').open('w');handles.append(h)
  ps.append(subprocess.Popen([sys.executable,'-u',str(code),'encode','--out',str(a.out),'--rank',str(rank),'--workers',str(a.workers),'--threads',str(threads)],env=dict(os.environ,OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),TOKENIZERS_PARALLELISM='false'),stdout=h,stderr=subprocess.STDOUT,preexec_fn=lambda group=group:os.sched_setaffinity(0,group)))
 print('Workers',[p.pid for p in ps],flush=True)
 while any(p.poll() is None for p in ps):
  time.sleep(20);ss=[]
  for rank in range(a.workers):
   f=a.out/f'worker_{rank}_status.json'
   if f.exists():ss.append(json.loads(f.read_text()))
  print('Progress',sum(s['processed'] for s in ss),'/9800; failures',sum(len(s['failures']) for s in ss),flush=True)
 codes=[p.wait() for p in ps]
 for h in handles:h.close()
 (a.out/'logs').mkdir(exist_ok=True)
 for f in a.log_dir.glob('worker_*.log'):shutil.copyfile(f,a.out/'logs'/f.name)
 if any(codes):raise RuntimeError(f'Worker exit codes {codes}; resume after addressing failures')
 print('All 9,800 cache entries complete. Finalizing visual exports and validation.',flush=True)
 subprocess.run([sys.executable,'-u',str(Path(__file__).parent/'finalize_robotwin_threeview.py'),'--out',str(a.out)],check=True)
if __name__=='__main__':main()
