"""Exact rational outer anisotropy interval for arbitrary component means.
Sphere/ball idealization only; no physical error or stability assertion.
Reconstruct from pinned moments and frozen FGM directions."""
import json,sys,hashlib,time,shutil,math
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as Q
import numpy as np
from cdflib import CDF
from hubbert2024_dis_tensor_sign_feasible import K,q,mat,tr,psd,anis
from hubbert2024_dis_directional_tail import direction_bound
from mva_recovery import ROOT
from urllib.request import urlopen
from urllib.parse import urlencode
R=Path('.recovery49');MODE=sys.argv[1];assert MODE in ('first','independent');OUT=R/('outer-'+MODE);OUT.mkdir(exist_ok=True)
def sqrtup(x):
 assert x>=0
 # exact rational upward enclosure, adapt decimal grid to magnitude.
 k=10**14
 i=math.isqrt(x.numerator*k*k//x.denominator)
 z=Q(i,k)
 if z*z<x:z+=Q(1,k)
 assert z*z>=x and z>=0
 return z
def bound(n,h,V,v,P,e):
 n,h,v=q(n),q(h),q(v);V=list(map(q,V));e=list(map(q,e));P=mat(P)
 T=tr(P);E=sum(x*x for x in e);m=n-h
 if not (n>0 and 0<=h<n and E>0 and T>0 and v>0 and psd(P)):return dict(abstention='input gate')
 A=anis(P,e);p=sum(e[i]*P[i][j]*e[j] for i in range(3) for j in range(3))/E
 if h==0:
  feasible=T<=K*n*(v*v-sum(x*x for x in V))
  return dict(lo=float(A),hi=float(A),nominal=float(A),status='parallel' if A>0 else 'perpendicular' if A<0 else 'zero',feasible_shell_zero=feasible,exact_margin=str(abs(A)))
 alpha=n*h/m
 V2=sum(x*x for x in V);VPV=sum(V[i]*P[i][j]*V[j] for i in range(3) for j in range(3))
 Av2=sum(x*y for x,y in zip(e,V))**2/E
 # D = P - retained central tensor = shell central covariance +
 # K*alpha*ww^T. Trace of D is K*h*(v² - V² - 2V·w)
 # + K*h²/m |w|². Bounds from K*alpha*ww^T <= P.
 tmax=min(T,K*h*(v*v-V2+2*sqrtup(VPV/(K*alpha)))+h/n*T)
 # Projected D analog, replacing shell projection second moment by h*v².
 dmax=min(p,tmax,K*h*(v*v-Av2+2*sqrtup(Av2*p/(K*alpha)))+h/n*p)
 # Sum of two perpendicular projections can use raw squared radius <= v²;
 # Cauchy bounds |Vperp·wperp| via the perpendicular trace.
 pp=T-p;Vperp2=V2-Av2;assert pp>=0 and Vperp2>=0
 perpmax=min(pp,tmax,K*h*(v*v-Vperp2+2*sqrtup(Vperp2*pp/(K*alpha)))+h/n*pp)
 # A(R) = A(P) - Dparallel + Dperp/2.
 lo=A-dmax;hi=A+perpmax/2
 if min(tmax,dmax,perpmax)<0:return dict(abstention='outer bounds exclude feasibility')
 sign='parallel' if lo>0 else 'perpendicular' if hi<0 else 'unresolved'
 return dict(lo=float(lo),hi=float(hi),nominal=float(A),status=sign,normalized=[float(lo/(T/3)),float(hi/(T/3))],removed_trace_hi=float(tmax),exact_margin=str(lo if lo>0 else -hi if hi<0 else 0))
def fetch(p,d):
 f=d/p['file_name'];assert shutil.disk_usage(d).free>p['file_size']+1100*2**20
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
if __name__=='__main__':
 for g in json.load(open(R/'holdout-inputs.json'))['groups']:
  probe,day=g['probe'],g['day'];nm=probe+'-'+day;dest=OUT/(nm+'.json');src=R/MODE/(nm+'.json')
  if dest.exists() or not src.exists():continue
  rows=json.load(open(src))['rows'];prior=json.load(open(Path('.recovery46')/('cohort-'+MODE)/(nm+'.json')))['rows'];prior={f:{z['row']:z for z in zs} for f,zs in prior.items()};pins={e['pin']['file_name']:e['pin'] for e in g['events']};out=[]
  with TemporaryDirectory(prefix='mms49-outer-') as d0:
   for f,pin in pins.items():
    rr=[r for r in rows if r['file']==f and 'Bmean' in r and r['Bmag']>=1 and r['coherence']>=.95]
    if not rr:continue
    c=CDF(fetch(pin,Path(d0)));vs=lambda k:c.varget(probe+'_dis_'+k+'_fast').astype(float)
    P,V,n,h=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
    for r in rr:
     i=r['row'];z=prior[f][i];assert n[i]==z['n'] and h[i]==z['high_n'] and np.array_equal(V[i],z['V'])
     bb=z['bounds']['good'];v=bb['speed'];res=bound(n[i],h[i],V[i],v,P[i],r['Bmean'])
     both=r.get('both_signs',False) or r.get('alternate',{}).get('both_signs',False)
     if both:assert res['status']=='unresolved'
     if 'status' in res:
      b=direction_bound(n[i],h[i],V[i],v,P[i],r['Bmean'],[bb['tensor_lo'],bb['tensor_hi']]);res['projection']=b['remaining_anis']
      if both:assert res['projection'][0]<0<res['projection'][1]
     out.append(dict(file=f,row=i,exact_both=both,**res))
  dest.write_text(json.dumps(dict(probe=probe,day=day,rows=out),indent=2,allow_nan=False)+'\n')
  print(nm,len(out),sum(x.get('status') in ('parallel','perpendicular') for x in out),sum(x.get('exact_both',False) for x in out),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
