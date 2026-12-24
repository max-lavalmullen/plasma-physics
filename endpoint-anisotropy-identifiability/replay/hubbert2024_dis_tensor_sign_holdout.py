"""Frozen out-of-pilot validation on all remaining previously pinned civilian
natural magnetotail data groups. Each DIS file/row counted once; prior event
windows are not independent samples. Exact rational same-mean certs only.
No physical ambiguity, measurement error, onset or stability inference."""
import json,sys,hashlib,time,shutil
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.parse import urlencode
from cdflib import CDF,cdfepoch
from mva_recovery import ROOT
from hubbert2024_dis_tensor_sign_feasible import K,q,mat,tr,psd,sub,add,scale,anis,witness
from fractions import Fraction as Q
# Reuse the unchanged validated component algorithms without running their
# original event loops. Record exact script hashes in manifest.
def load_function(path,start,end):
 text=Path(path).read_text();exec(compile(text[text.index(start):text.index(end,text.index(start))],path,'exec'),globals())
load_function('hubbert2024_dis_directional_pilot.py','def field_segment','base=Path')
load_function('hubbert2024_dis_tensor_sign_schur.py','def exact_schur','for group in json.load')
MODE=sys.argv[1];assert MODE in ('first','independent')
R=Path('.recovery49');OUT=R/MODE;OUT.mkdir(exist_ok=True)
def fetch(p,d):
 f=d/p['file_name']
 if f.exists():assert f.stat().st_size==p['file_size'] and hashlib.sha256(f.read_bytes()).hexdigest()==p['sha256'];return f
 assert shutil.disk_usage(d).free>p['file_size']+1100*2**20,('tmp floor',f.name)
 for it in range(3):
  try:
   h=hashlib.sha256();s=0
   with urlopen(ROOT+'download/science?'+urlencode({'file':f.name}),timeout=100) as a,f.open('wb') as b:
    while v:=a.read(1024*1024):h.update(v);s+=len(v);b.write(v);assert s<=p['file_size']
   assert s==p['file_size'] and h.hexdigest()==p['sha256'];return f
  except (OSError,TimeoutError):
   f.unlink(missing_ok=True)
   if it==2:raise
   time.sleep(2+it)
 raise AssertionError
pilot={(g['probe'],g['day']) for g in json.load(open('.recovery47/pins.json'))}
groups=[]
for g in json.load(open('.recovery46/cohort-inputs.json'))['groups']:
 if (g['probe'],g['day']) in pilot:continue
 for e in g['events']:
  p,=[p for p in json.load(open(e['event']+'-pressure-fgm-files.json')) if p['file_name'].startswith(g['probe']+'_')]
  e['fgm_pin']=p
 groups.append(g)
inp=R/'holdout-inputs.json'
files=['hubbert2024_dis_directional_pilot.py','hubbert2024_dis_tensor_sign_feasible.py','hubbert2024_dis_tensor_sign_schur.py','.recovery46/cohort-inputs.json','.recovery47/pins.json']
manifest=dict(groups=groups,source_hashes={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in files})
if inp.exists():assert json.load(open(inp))==manifest
else:inp.write_text(json.dumps(manifest,indent=2)+'\n')
for g in groups:
 probe,day=g['probe'],g['day'];nm=probe+'-'+day;dest=OUT/(nm+'.json')
 if dest.exists():continue
 prior=json.load(open(Path('.recovery46')/('cohort-'+MODE)/(nm+'.json')))
 pfiles={e['pin']['file_name']:e['pin'] for e in g['events']}
 fpins={e['fgm_pin']['file_name']:e['fgm_pin'] for e in g['events']};assert len(fpins)==1
 rows=[]
 with TemporaryDirectory(prefix='mms49-holdout-') as d0:
  d=Path(d0)
  if any(prior['rows'].values()):
   fp,=fpins.values();fc=CDF(fetch(fp,d))
   t=cdfepoch.to_datetime(fc.varget('Epoch')).astype('datetime64[ns]').astype('int64');assert (np.diff(t)>0).all()
  for f,rr in sorted(prior['rows'].items()):
   if not rr:continue
   p=fetch(pfiles[f],d);c=CDF(p);vs=lambda k:c.varget(probe+'_dis_'+k+'_fast').astype(float)
   tm=cdfepoch.to_datetime(c.varget('Epoch')).astype('datetime64[ns]').astype('int64')
   P,V,n,h=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
   inds=[z['row'] for z in rr];assert len(inds)==len(set(inds))
   # Limit the FGM read to the union span of these frozen rows.
   start=max(0,np.searchsorted(t,tm[min(inds)])-2);end=min(len(t)-1,np.searchsorted(t,tm[max(inds)]+4500000000)+2)
   local=t[start:end+1];B=fc.varget(probe+'_fgm_b_gse_srvy_l2',startrec=int(start),endrec=int(end)).astype(float)
   qs=fc.varget(probe+'_fgm_flag_srvy_l2',startrec=int(start),endrec=int(end));ok=(qs==0)&np.isfinite(B).all(axis=1)&(np.abs(B)<20000).all(axis=1)
   assert np.allclose(np.linalg.norm(B[ok,:3],axis=1),B[ok,3],atol=2e-5,rtol=2e-6)
   for z in rr:
    i=z['row'];a=int(tm[i]);b=a+4500000000;rec=dict(file=f,row=i,start_ns=a)
    if 'bounds' not in z:rows.append(rec|dict(abstention='prior FPI gate'));continue
    got=field_segment(local,B[:,:3],ok,a,b)
    if got is None:rows.append(rec|dict(abstention='FGM support'));continue
    mean,mag,coh=got;rec.update(Bmean=mean.tolist(),Bmag=mag,coherence=coh)
    if mag<1 or coh<.95:rows.append(rec|dict(abstention='field magnitude/coherence'));continue
    assert n[i]==z['n'] and h[i]==z['high_n'] and np.array_equal(V[i],z['V']) and abs(np.trace(P[i])/3-z['p'])<1e-10
    v=z['bounds']['good']['speed']
    res=exact_schur(n[i],h[i],V[i],v,P[i],mean)
    # Independent template construction for any Schur split failing to show
    # both signs; neither construction's failure certifies impossibility.
    if not res.get('both_signs'):res['alternate']=witness(n[i],h[i],V[i],v,P[i],mean)
    rows.append(rec|res)
   p.unlink()
 assert len(rows)==len(set((r['file'],r['row']) for r in rows))==sum(map(len,prior['rows'].values()))
 dest.write_text(json.dumps(dict(probe=probe,day=day,rows=rows),indent=2,allow_nan=False)+'\n')
 print(nm,len(rows),'accepted',sum('Bmean' in z and z['Bmag']>=1 and z['coherence']>=.95 for z in rows),'both',sum(z.get('both_signs',False) or z.get('alternate',{}).get('both_signs',False) for z in rows),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
print('COMPLETE',len(list(OUT.glob('*.json'))),'groups',flush=True)
