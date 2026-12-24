"""Sharp algebraic bounds on the pressure increment of the documented
high-U trapezoid endpoint from density extrapolation and full velocity.
For positive quadrature weights the added part is a single speed shell
with unknown angular distribution. Not a bound on physical unmeasured ions.
"""
import numpy as np
from scipy.constants import elementary_charge as QE,proton_mass as MP
K=MP*1e21/3  # nPa/(cm^-3*(km/s)^2)
def bounds(n,h,V,v):
 assert 0<=h<n and n>0 and V>=0 and v>=0
 if h==0:return 0.,0.
 m=n-h
 # minimizing over the ball ||u_h|| <= v; stationary u_h points along V
 # with length min(v,n*V/h), maximum opposite V on boundary
 z=min(v,n*V/h)
 lo=h*(v*v+V*V-2*V*z)+h*h/m*(z-V)**2
 if V<=h/n*v:assert abs(lo-(h*v*v-n*V*V))<1e-10*max(1,abs(lo))
 else:assert abs(lo-n*h/m*(v-V)**2)<1e-10*max(1,abs(lo))
 hi=n*h/m*(v+V)**2
 assert -1e-12<=lo<=hi+1e-12
 return max(0,lo)*K,hi*K
if __name__=='__main__':
 import json,hashlib
 from pathlib import Path
 from urllib.request import urlopen
 from tempfile import TemporaryDirectory
 from cdflib import CDF
 R=Path('.recovery45');out=[]
 for e,P in json.load(open(R/'dis-psd-pins.json')).items():
  r=R/(e+'-dis-psd.json')
  if not r.exists():continue
  p,=[p for p in P if p['descriptor']=='moms']
  with TemporaryDirectory(prefix='mms45-bound-') as name:
   b=urlopen(p['url'],timeout=60).read(p['file_size']+1);assert len(b)==p['file_size'] and hashlib.sha256(b).hexdigest()==p['sha256']
   f=Path(name)/p['file_name'];f.write_bytes(b);c=CDF(f);E=c.varget('mms3_dis_energy_fast').astype(float)
  a=[]
  for q in json.load(open(r)):
   if 'versions' not in q:continue
   full=q['versions']['nominal_cut_full'];m=q['versions']['nominal_cut_measured'];h=full['high_n'];n=full['n'];V=np.array(full['V']);Vm=np.array(m['V']);u=(n*V-m['n']*Vm)/h if h>0 else np.zeros(3)
   ee=E[q['row']];ee=ee[(ee>=10)&(ee<=30000)]+q['potential'];v=float(np.sqrt(2*QE*ee[-1]/MP)/1000)
   assert np.linalg.norm(u)<=v*(1+1e-7)
   pf=np.trace(full['P'])/3;pm=np.trace(m['P'])/3;delta=pf-pm
   # Direct shell uncentered kinetic trace identity, and independent pair combination.
   qdiff=(pf-pm)/K+n*(V@V)-m['n']*(Vm@Vm)
   assert abs(qdiff-h*v*v)<=1e-6*max(1,abs(qdiff),h*v*v),(q['row'],qdiff,h*v*v)
   actual=K*(h*(v*v+V@V-2*V@u)+h*h/(n-h)*((u-V)@(u-V)))
   assert abs(actual-delta)<1e-6*max(1,pf)
   low,high=bounds(n,h,float(np.linalg.norm(V)),v);assert low-1e-6*max(1,pf)<=delta<=high+1e-6*max(1,pf)
   # Published moment version: independent from raw calculation except
   # spacecraft potential for last-node speed. No guarantee of exact calibration.
   ref=q['reference'];refp=np.trace(ref['P'])/3
   rl,rh=bounds(ref['n'],ref['high_n'],float(np.linalg.norm(ref['V'])),v)
   a.append(dict(row=q['row'],flags=q['mom_flags'],density_frac=h/n,actual_frac=delta/pf,lower_frac=low/pf,upper_frac=high/pf,published_lower_frac=rl/refp,published_upper_frac=rh/refp,top_eV=float(ee[-1]),relative_shell_norm=float(np.linalg.norm(u)/v)))
  print(e,len(a))
  for clean in (False,True):
   b=[q for q in a if not clean or q['flags']==0]
   print('clean' if clean else 'all',len(b), {k:np.quantile([q[k] for q in b],[0,.5,1]).tolist() for k in ('actual_frac','lower_frac','upper_frac','published_lower_frac','published_upper_frac','relative_shell_norm')},'actual>25%',sum(q['actual_frac']>.25 for q in b),'pub lower>25%',sum(q['published_lower_frac']>.25 for q in b),'pub lower>10%',sum(q['published_lower_frac']>.1 for q in b),'pub upper<25%',sum(q['published_upper_frac']<.25 for q in b))
  out.append(dict(event=e,records=a))
 (R/'dis-tail-bound.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
