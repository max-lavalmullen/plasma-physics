"""Official auxiliary pressure integrands and transform, frozen-pressure
projection on observed rounded FGM interpolation. Exact rational diagnostic,
not instantaneous pressure reconstruction or a stability test."""
from pathlib import Path
from fractions import Fraction as Q
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.parse import urlencode
from cdflib import CDF,cdfepoch
from mva_recovery import ROOT
import numpy as np,sys,json,hashlib
R=Path('.recovery49');ROOT54=Path('.recovery54');MODE=sys.argv[1];idx=int(sys.argv[2]);assert MODE in ('first','independent');OUT=ROOT54/('path-'+MODE);OUT.mkdir(exist_ok=True)
g=json.load(open(R/'holdout-inputs.json'))['groups'][idx];fp,={e['fgm_pin']['file_name']:e['fgm_pin'] for e in g['events']}.values();probe=g['probe'];nm=probe+'-'+g['day'];pins=set(e['pin']['file_name'] for e in g['events'])
prior={(x['file'],x['row']):x for x in json.load(open(R/MODE/(nm+'.json')))['rows']}
text=Path('hubbert2024_dis_observed_all_path.py').read_text();exec(compile(text[text.index('def rat'):text.index('def cone_contains_vec')],'<prior-interpolation>','exec'),globals())
text=Path('hubbert2024_dis_directional_pilot.py').read_text();exec(compile(text[text.index('def field_segment'):text.index('base=Path')],'<prior-field>','exec'),globals())
def fetch(d):
 f=d/fp['file_name'];h=hashlib.sha256();n=0
 with urlopen(ROOT+'download/science?'+urlencode({'file':f.name}),timeout=120) as a,f.open('wb') as b:
  while z:=a.read(1024*1024):h.update(z);n+=len(z);b.write(z)
 assert n==fp['file_size'] and h.hexdigest()==fp['sha256'];return f

def calc(P,sgn,vs):
 tr=sum(P[i][i] for i in range(3));assert tr>0
 M=[[sgn*(3*P[i][j]-tr*(i==j)) for j in range(3)] for i in range(3)]
 vals=[(bil(M,x,x),dot(x,x)) for x in vs];cross=[(bil(M,x,y),dot(x,y)) for x,y in zip(vs,vs[1:])]
 results={}
 for e in (Q(0),Q(1,100),Q(2,100),Q(5,100)):
  c=Q(2,3)*e*tr;ar=[a-c*b for a,b in vals];br=[a-c*b for a,b in cross];good=[]
  for A,B,C in zip(ar,br,ar[1:]):
   x=A>0 and C>0 and (B>=0 or A*C>B*B);p=A-2*B+C;r=2*(B-A);y=min(A,C)>0 and (not(p>0 and 0<-r<2*p) or 4*p*A>r*r);assert x==y;good.append(x if MODE=='first' else y)
  results[str(e)]=sum(good)
 return results
with TemporaryDirectory(prefix='mms53-aux-path-') as d0:
 c=CDF(fetch(Path(d0)));t=cdfepoch.to_datetime(c.varget('Epoch')).astype('datetime64[ns]').astype('int64');assert (np.diff(t)>0).all()
 for p in sorted((ROOT54/('aux-'+MODE)).glob('*.json')):
  if p.name[:-5] not in pins:continue
  other=ROOT54/('aux-'+('independent' if MODE=='first' else 'first'))/p.name
  assert other.exists() and other.read_bytes()==p.read_bytes()
  out=OUT/p.name
  if out.exists():continue
  records=json.load(open(p));rows=[];f=p.name[:-5];start=[prior[(f,a['row'])]['start_ns'] for a in records];lo=max(0,np.searchsorted(t,min(start))-2);hi=min(len(t)-1,np.searchsorted(t,max(start)+4500000000)+2);local=t[lo:hi+1];B=c.varget(probe+'_fgm_b_gse_srvy_l2',startrec=int(lo),endrec=int(hi)).astype(float);qs=c.varget(probe+'_fgm_flag_srvy_l2',startrec=int(lo),endrec=int(hi));ok=(qs==0)&np.isfinite(B).all(axis=1)&(np.abs(B)<20000).all(axis=1)
  assert np.allclose(np.linalg.norm(B[ok,:3],axis=1),B[ok,3],atol=2e-5,rtol=2e-6)
  for a in records:
   i=a['row'];rr=prior[(f,i)];s=rr['start_ns'];e=s+4500000000;got=field_segment(local,B[:,:3],ok,s,e);assert got is not None;mean,mag,coh=got;assert np.array_equal(mean,rr['Bmean']) and mag==rr['Bmag'] and coh==rr['coherence'];grid,vs=exactinear_knots(local,B[:,:3],s,e,a['official_rotation']);res={};signs={}
   for k in ('full','retained'):
    P=[[Q(x) for x in r] for r in a[k+'_pressure_exact']];val=Q(a[k+'_signed_anis']);assert val!=0;signs[k]=1 if val>0 else -1;res[k]=calc(P,signs[k],vs)
   rows.append({'row':i,'segments':len(vs)-1,'official_bhat_signs':signs,'strict_segment_counts':res})
  out.write_text(json.dumps(rows,indent=2)+'\n');print(p.name,len(rows),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
