"""Refine unresolved holdout signs using exact rational projected bounds.
All candidates are certified outward; no floating candidate trusted.
Civilian magnetotail shell/ball idealization only."""
import json,sys,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as Q
import numpy as np
from cdflib import CDF
from hubbert2024_dis_tensor_sign_outer import sqrtup,fetch
from hubbert2024_dis_tensor_sign_feasible import K,q,mat,tr,psd,sub,anis
R=Path('.recovery49');MODE=sys.argv[1]
OUT=R/('refine-'+MODE);OUT.mkdir(exist_ok=True)
def interval_projected(n,h,a,L,b):
 m=n-h
 if h==0:return Q(0),Q(0)
 v=sqrtup(L);rad=sqrtup(b*h*m/n)
 l=max(-h*v,n*a-m*v,h*a-rad);u=min(h*v,n*a+m*v,h*a+rad)
 if l>u:return None
 # min/max over the widened p interval. Lower envelope is max of two
 # convex quadratics. Every convex combination yields a certified lower
 # bound; exact optimum approached through rational candidate weights.
 A=n/(h*m);C=1/m;z=h*a;y=n*a;d=b-m*L
 def f(p):return A*(p-z)**2
 def g(p):return d+C*(p-y)**2
 cl=lambda x:max(l,min(u,x))
 def weighted_min(w):
  t=cl((w*A*z+(1-w)*C*y)/(w*A+(1-w)*C))
  return w*f(t)+(1-w)*g(t)
 can=[l,u,cl(z),cl(y)]
 # intersection f=g equivalent p²=h*(b+n*a²-m*L)
 v0=h*(b+n*a*a-m*L)
 if v0>=0: x=sqrtup(v0);can.extend([cl(x),cl(-x)])
 weights=[Q(0),Q(1)]
 for p in can:
  a1=2*A*(p-z);a2=2*C*(p-y)
  if a1!=a2:weights.append(max(Q(0),min(Q(1),-a2/(a1-a2))))
 lo=max(Q(0),max(map(weighted_min,weights)))
 hi=min(b,max(h*L+(n*a-l)**2/m-n*a*a,h*L+(n*a-u)**2/m-n*a*a))
 return lo,hi
def bound(n,h,V,v,P,e):
 n,h,v=q(n),q(h),q(v);V=list(map(q,V));e=list(map(q,e));P=mat(P)
 m=n-h;T=tr(P);E=sum(x*x for x in e)
 if not (n>0 and 0<h<n and E>0 and T>0 and v>0 and psd(P)):return None
 VPV=sum(V[i]*P[i][j]*V[j] for i in range(3) for j in range(3));V2=sum(x*x for x in V);a=sum(x*y for x,y in zip(e,V));p=sum(e[i]*P[i][j]*e[j] for i in range(3) for j in range(3))/E
 alpha=n*h/m
 # Exactly bracket maximum eigenvalue via Loewner tests.
 upper=min(T,max(sum(abs(x) for x in row) for row in P));lower=max(P[i][i] for i in range(3))
 def test(s):return psd([[s*int(i==j)-P[i][j] for j in range(3)] for i in range(3)])
 assert test(upper)
 for _ in range(32):
  md=(lower+upper)/2
  if test(md):upper=md
  else:lower=md
 r=sqrtup(upper/(K*alpha));vs=sqrtup(V2);dot=sqrtup(VPV/(K*alpha))
 # Rewrite total D using shell mean u, and constrain |u|<=v,
 # |u-V|<=r, and u projected along V <= |V|+dot/|V|.
 # Bound |n/h V-u| <= min(v+n/h|V|,r+m/h|V|).
 wmax=min(v+n/h*vs,r+m/h*vs)
 tmax=min(T,K*(h*v*v-n*V2+h*h/m*wmax*wmax))
 # lower using 2V·w and nonnegative squared shift; scalar support lower.
 # |n/h V-u| >= max(0,n/h |V|-v), use exact sqrt lower.
 vslo=max(Q(0),vs-Q(1,10**14))
 wmin=max(Q(0),n/h*vslo-v)
 tmin=max(Q(0),K*h*(v*v-V2-2*dot),K*(h*v*v-n*V2+h*h/m*wmin*wmin))
 z=interval_projected(n,h,a,v*v*E,p*E/K)
 if z is None:return None
 dl,dh=[K*x/E for x in z]
 dl=max(Q(0),dl,tmin-(T-p));dh=min(dh,tmax,p)
 if not (dl<=dh and tmin<=tmax):return None
 # Dpar ∈ [dl,dh]; Dtrace ∈ [tmin,tmax], Dtrace>=Dpar and
 # Dtrace-Dpar<=T-p. Anis removal = (3Dpar-Dtrace)/2.
 # Simple conservative combination, sharpened by nonnegative Dperp.
 A=anis(P,e);lo=A-dh+max(Q(0),tmin-dh)/2;hi=A-dl+min(T-p,tmax-dl)/2
 return dict(lo=float(lo),hi=float(hi),status='parallel' if lo>0 else 'perpendicular' if hi<0 else 'unresolved',margin=str(lo if lo>0 else -hi if hi<0 else 0))
if __name__=='__main__':
 for group in json.load(open(R/'holdout-inputs.json'))['groups']:
  probe,day=group['probe'],group['day'];nm=probe+'-'+day;dest=OUT/(nm+'.json');outer=R/('outer-'+MODE)/(nm+'.json')
  if dest.exists() or not outer.exists():continue
  rows=json.load(open(R/MODE/(nm+'.json')))['rows'];rr={(r['file'],r['row']):r for r in rows}
  wanted=[r for r in json.load(open(outer))['rows'] if r.get('status')=='unresolved' and not r['exact_both']]
  prior=json.load(open(Path('.recovery46')/('cohort-'+MODE)/(nm+'.json')))['rows'];prior={f:{z['row']:z for z in zs} for f,zs in prior.items()};pins={e['pin']['file_name']:e['pin'] for e in group['events']};out=[]
  with TemporaryDirectory(prefix='mms49-refine-') as d0:
   for f in sorted(set(r['file'] for r in wanted)):
    c=CDF(fetch(pins[f],Path(d0)));vs=lambda k:c.varget(probe+'_dis_'+k+'_fast').astype(float)
    P,V,n,h=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
    for r in wanted:
     if r['file']!=f:continue
     i=r['row'];z=prior[f][i];e=rr[(f,i)]['Bmean'];assert n[i]==z['n'] and h[i]==z['high_n'] and np.array_equal(V[i],z['V'])
     res=bound(n[i],h[i],V[i],z['bounds']['good']['speed'],P[i],e)
     out.append(dict(file=f,row=i,**(res or dict(abstention='input/relaxation gate'))))
  dest.write_text(json.dumps(dict(probe=probe,day=day,rows=out),indent=2,allow_nan=False)+'\n')
  print(nm,len(out),sum(x.get('status') in ('parallel','perpendicular') for x in out),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
