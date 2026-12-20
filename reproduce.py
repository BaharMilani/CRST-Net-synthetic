"""Reproduce synthetic benchmarks in a separate output directory (Linux/WSL)."""
from pathlib import Path
import argparse, os, shutil, subprocess, sys, hashlib
ROOT=Path(__file__).resolve().parent
RUNS={
17:['run17.py','summarize17.py','validate17.py'],
18:['run18.py','summarize18.py','bounds18.py','analytic18.py'],
19:['validate19.py','validate19_interior.py','run19.py'],
20:['validate20.py','run20.py','summarize20.py','support_bounds20.py'],
21:['run21.py','summarize21.py','validate21.py','descriptive21.py'],
23:['run23.py','summarize23.py'],
24:['run24.py','summarize24.py','spill24.py']}
QUICK={17:['validate17.py'],18:['bounds18.py'],19:['validate19.py','validate19_interior.py'],20:['validate20.py','support_bounds20.py'],21:['validate21.py']}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',type=int,choices=RUNS,action='append');p.add_argument('--out',default='reproduced');p.add_argument('--quick',action='store_true');p.add_argument('--export-inputs',action='store_true');a=p.parse_args()
 phases=a.phase or list(QUICK if a.quick else RUNS);out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
 for ph in phases:
  if a.quick and ph not in QUICK:raise SystemExit(f'Phase {ph} has no isolated quick test; use full run.')
  work=out/f'phase{ph}';shutil.copytree(ROOT/f'phase{ph}',work) # refuses overwrite
  env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
  if ph==24 and a.export_inputs:env['CRST_EXPORT_INPUTS']=str(work/'primary_inputs24.npz')
  for f in sorted(work.glob('*.sha256')):
   digest,name=f.read_text().split();assert hashlib.sha256((work/name).read_bytes()).hexdigest()==digest
  for f in sorted(work.glob('*.cpp')):
   subprocess.run(['g++','-O3','-shared','-fPIC',f.name,'-o',f.stem+'.so'],cwd=work,check=True,env=env)
  for s in (QUICK if a.quick else RUNS)[ph]:
   print(f'Phase {ph}: {s}',flush=True)
   with (work/(s+'.log')).open('w') as log:
    subprocess.run([sys.executable,s],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   print((work/(s+'.log')).read_text()[-400:],flush=True)
if __name__=='__main__':main()
