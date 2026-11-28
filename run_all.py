"""Portable runner for the consolidated repository; creates a fresh work tree.
Run with the interpreter containing the pinned requirements. Do not publish WORK.
"""
import argparse, pathlib, shutil, hashlib, sys, subprocess, zipfile, io, os, importlib.metadata as md
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
P=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data-dir',type=pathlib.Path,required=True);ap.add_argument('--work-dir',type=pathlib.Path,required=True);ap.add_argument('--historical-only',action='store_true');args=ap.parse_args();D=args.data_dir.resolve();W=args.work_dir.resolve()
if W.exists() and any(W.iterdir()):raise SystemExit('Work directory must be empty.')
W.mkdir(parents=True,exist_ok=True)
for line in (P/'face_publication/requirements.txt').read_text().splitlines():
 pkg,ver=line.split('==');actual=md.version(pkg)
 if actual!=ver:raise SystemExit(f'{pkg}: expected {ver}, found {actual}')
manifest=pd.read_csv(P/'face_publication/source_manifest.csv')
for r in manifest.itertuples():
 s=D/r.required_filename
 with s.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
 if actual!=r.sha256:raise SystemExit(f'Checksum mismatch: {s}')
 dest=W/s.name
 try:dest.symlink_to(s)
 except OSError:shutil.copy2(s,dest)
for phase in ['face_phase2','face_phase3','face_phase4','face_phase5','face_audit','face_publication','face_phase6']:
 (W/phase).mkdir(exist_ok=True)
 for f in (P/phase).glob('*.py'):shutil.copy2(f,W/phase/f.name)
(W/'face_publication/figures').mkdir(exist_ok=True)
shutil.copy2(P/'face_publication/source_manifest.csv',W/'face_publication/source_manifest.csv')
with zipfile.ZipFile(W/'98vrd-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('GAP_harmonize.zip'))) as inner:inner.extractall(W/'face_phase3')
logs=W/'logs';logs.mkdir(exist_ok=True);env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def run(group,commands):
 with (logs/(group+'.log')).open('w') as f:
  for cmd in commands:
   print('RUN',*cmd,file=f,flush=True);r=subprocess.run([sys.executable,*cmd],cwd=W,stdout=f,stderr=subprocess.STDOUT,env=env);print('EXIT',r.returncode,file=f,flush=True);r.check_returncode()
  print('Completed:',group,flush=True)
hist={'phase2':[['face_phase2/analyze.py','.'],['face_phase2/sensitivity.py','.']], 'phase3':[['face_phase3/analyze.py'],['face_phase3/supplementary.py']], 'phase4':[['face_phase4/analyze.py','.','face_phase4']], 'phase5':[['face_phase5/verify_roth.py','doi-10.34894-awszsb.zip','face_phase5']], 'audit':[['face_audit/audit.py','.'],['face_audit/bilateral.py','.']]}
with ThreadPoolExecutor(max_workers=5) as pool:
 for fut in [pool.submit(run,k,v) for k,v in hist.items()]:fut.result()
run('figures',[['face_publication/make_figures.py','.']])
if not args.historical_only:
 groups={'calibration':[['face_phase6/calibrate.py',str(W),str(W)]], 'external':[['face_phase6/external_empirical.py',str(W),str(W)]], 'kramer_roth':[['face_phase6/kramer_roth.py',str(W),str(W)]], 'roth_conditional':[['face_phase6/roth_conditional.py',str(W)]], 'disjoint':[['face_phase6/roth_disjoint_null.py',str(W)]]}
 with ThreadPoolExecutor(max_workers=5) as pool:
  for fut in [pool.submit(run,k,v) for k,v in groups.items()]:fut.result()
 run('summary',[['face_phase6/summarize.py']])
rows=[]
for folder in hist.keys():pass
phases=['face_phase2','face_phase3','face_phase4','face_phase5','face_audit','face_publication']+([] if args.historical_only else ['face_phase6'])
for phase in phases:
 for s in (P/phase).rglob('*'):
  if s.suffix not in ['.csv','.png'] or s.name=='reproduction_comparison.csv':continue
  rel=s.relative_to(P);t=W/rel
  if not t.exists():status='missing'
  elif s.read_bytes()==t.read_bytes():status='exact'
  elif s.suffix=='.csv':
   try:pd.testing.assert_frame_equal(pd.read_csv(s),pd.read_csv(t),check_exact=False,rtol=1e-8,atol=1e-10);status='numeric_match'
   except Exception:status='different'
  else:status='different'
  rows.append([str(rel),status])
out=pd.DataFrame(rows,columns=['file','status']);out.to_csv(W/'reproduction_comparison.csv',index=False);print(out.status.value_counts().to_string());print('Comparison:',W/'reproduction_comparison.csv')
if not out.status.isin(['exact','numeric_match']).all():raise SystemExit('Inspect comparison discrepancies.')
