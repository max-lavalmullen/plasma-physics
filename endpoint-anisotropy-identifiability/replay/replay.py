"""Clean replay of the published frozen natural-magnetotail endpoint audit.
No access to historical workspaces, credentials, or private files is needed.
Default: all 17 probe/day groups, two fresh pinned modes and exact audits.
"""
from pathlib import Path
import argparse,hashlib,json,sys,subprocess,os
P=Path(__file__).resolve().parent;os.chdir(P);R=Path('.recovery49');O=Path('.recovery54');O.mkdir(exist_ok=True);Path('.recovery48').mkdir(exist_ok=True)
arg=argparse.ArgumentParser();arg.add_argument('--groups',nargs='+',type=int,default=list(range(17)));a=arg.parse_args();groups=json.load(open(R/'holdout-inputs.json'))['groups'];assert all(0<=i<len(groups) for i in a.groups)
inputs=json.load(open('frozen-spin-fields.json'));arch=json.load(open(R/'run50-compact-summary.json'))['group_counts'];manifest=json.load(open(R/'holdout-inputs.json'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
for f,h in manifest['source_hashes'].items():assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';td=P/'tmp';td.mkdir(exist_ok=True);os.environ['TMPDIR']=str(td)
def call(script,*args):subprocess.run([sys.executable,script,*map(str,args)],check=True)
def cohort(i,mode):
 group=groups[i];nm=group['probe']+'-'+group['day'];data=inputs[nm];sys.argv=['cohort',mode];src=Path('hubbert2024_dis_tensor_cohort.py').read_text();g={};exec(compile(src[:src.index('spinpaths=')]+src[src.index('def fetch('):src.index("if __name__=='__main__':")],'<scoped-cohort>','exec'),g);g['group'](group['probe'],group['day'],data['entries']);assert sha(Path('.recovery46')/('cohort-'+mode)/(nm+'.json'))==data['cohort_sha256'];print('EXACT COHORT',i,mode,flush=True)
 src=Path('hubbert2024_dis_tensor_sign_holdout.py').read_text();s=src.index('pilot=');t=src.index('for g in groups:\n probe',s);g={'selected_group':group};exec(compile(src[:s]+'groups=[selected_group]\n'+src[t:],'<scoped-holdout>','exec'),g);assert sha(R/mode/(nm+'.json'))==arch[nm+'.json']['sha']['first'];print('EXACT HOLDOUT',i,mode,flush=True)
for i in a.groups:
 for mode in ['first','independent']:cohort(i,mode)
for mode in ['first','independent']:
 for phase in ['sign_outer','sign_refine','sign_quadratic','shifted_witness']:call('hubbert2024_dis_tensor_'+phase+'.py',mode)
for i in a.groups:
 nm=groups[i]['probe']+'-'+groups[i]['day']+'.json'
 for phase,h in arch[nm]['sha'].items():
  for mode in ['first','independent']:assert sha(R/phase.replace('first',mode)/nm)==h
 call('verify-frozen-sign-certificates.py',i)
 if sum(arch[nm]['counts'].get(k,0) for k in ['both','parallel','perpendicular'])==0:continue
 for mode in ['first','independent']:call('hubbert2024_dis_aux_corpus.py',mode,i)
 for phase in ['corpus_path','feasible','fractional_endpoint']:
  for mode in ['first','independent']:call('hubbert2024_dis_aux_'+phase+'.py',mode,i)
call('summarize-aux-corpus.py');call('verify-fractional-endpoint.py')
print('REPLAY COMPLETE',a.groups,flush=True)
