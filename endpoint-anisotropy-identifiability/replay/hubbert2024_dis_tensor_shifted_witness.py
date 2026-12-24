"""Certify opposite-sign retained covariance with different component means.
Candidate rational means and covariance recipes checked exactly. No physical
missing-tail or stability inference; natural magnetotail idealization only."""
import json,sys,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as Q
import numpy as np
from cdflib import CDF
from hubbert2024_dis_tensor_sign_quadratic import dot,mul,outer,eye,checked_inv
from hubbert2024_dis_tensor_sign_outer import fetch
from hubbert2024_dis_tensor_sign_feasible import K,q,mat,tr,psd,sub,add,scale,anis,det
R=Path('.recovery49');MODE=sys.argv[1];OUT=R/('shifted-'+MODE);OUT.mkdir(exist_ok=True)
def candidates(n,h,V,v,P,e,dual):
 n,h,v=q(n),q(h),q(v);V=list(map(q,V));e=list(map(q,e));P=mat(P)
 m=n-h;T=tr(P);E=dot(e,e);alpha=n*h/m
 if not (n>h>0 and E>0 and T>0 and v>0 and psd(P) and det(P)>0):return None
 H=scale(outer(e,e),1/E);J=sub(eye(),H)
 def split(x):
  w=[v*z for z in x];U=[a+b for a,b in zip(V,w)];W=[a-h/m*b for a,b in zip(V,w)]
  s=K*h*(v*v-dot(U,U));drift=scale(outer(w,w),K*alpha);A=sub(P,drift);t=tr(A)
  if not (0<=s<=t and t-s<=K*m*(v*v-dot(W,W)) and psd(A)):return None
  # exact allocations: proportion, Schur-orthogonal, rank-one,
  # and pure projection onto field or its orthogonal plane.
  if t==0:return None
  base=scale(A,s/t);choices=[('proportional',base)]
  z=mul(A,e);de=dot(e,z)
  if de>0:
   B=scale(outer(z,z),1/de);C=sub(A,B);assert psd(B) and psd(C)
   for name,B1,B2 in [('orthogonal_first',C,B),('rank_one_first',B,C)]:
    p1,p2=tr(B1),tr(B2);t1=min(s,p1);t2=s-t1
    assert 0<=t1<=p1 and 0<=t2<=p2
    choices.append((name,add(scale(B1,t1/p1 if p1 else Q(0)),scale(B2,t2/p2 if p2 else Q(0)))))
  for name,target in [('pure_parallel',scale(H,s)),('pure_perp',scale(J,s/2))]:
   if psd(sub(A,target)):choices.append((name,target))
   else:
    lo,hi=Q(0),Q(1)
    for _ in range(24):
     mid=(lo+hi)/2;Qx=add(scale(base,1-mid),scale(target,mid))
     if psd(sub(A,Qx)):lo=mid
     else:hi=mid
    choices.append((name,add(scale(base,1-lo),scale(target,lo))))
  res=[]
  for mode,S in choices:
   Ret=sub(A,S);assert psd(S) and psd(Ret) and tr(S)==s and tr(Ret)<=K*m*(v*v-dot(W,W))
   av=anis(Ret,e);res.append((av,dict(x=list(map(str,x)),shell_covariance=[[str(y) for y in row] for row in S],mode=mode,anis=float(av),exact_anis=str(av))))
  return res
 best={}
 def run(x):
  # Exact rational x; numerical proposals only.
  x=[Q(z).limit_denominator(10**10) for z in x]
  res=split(x)
  if res:
   for v0,cert in res:
    if 'plus' not in best or v0>best['plus'][0]:best['plus']=(v0,cert)
    if 'minus' not in best or v0<best['minus'][0]:best['minus']=(v0,cert)
 def both():return 'plus' in best and best['plus'][0]>0>best['minus'][0]
 run([Q(0)]*3)
 for sign in ['plus','minus']:
  if sign in dual:
   x=[Q(z) for z in dual[sign]['dual_optimizer']]
   for l in [Q(1),Q(999999,1000000),Q(9999,10000),Q(999,1000),Q(99,100),Q(95,100),Q(9,10),Q(3,4),Q(1,2),Q(1,4)]:
    run([z*l for z in x])
    if both():break
  if both():break
 if not both():
  # Ellipsoidal low-discrepancy direction candidates near the optimizer.
  rng=np.random.default_rng(20261224);L=np.linalg.cholesky(np.array(P,float)/(float(K*alpha*v*v)))
  for i in range(160):
   u=rng.normal(size=3);u/=np.linalg.norm(u);u*=rng.choice([.5,.9,.99,.999,.9999]);x=L@u;run([Q(float(z)) for z in x])
   if both():break
 out={k:v[1] for k,v in best.items()};out['both_signs']=both();return out

def main():
 for group in json.load(open(R/'holdout-inputs.json'))['groups']:
  probe,day=group['probe'],group['day'];nm=probe+'-'+day;dest=OUT/(nm+'.json');ref=R/('quadratic-'+MODE)/(nm+'.json')
  if dest.exists() or not ref.exists():continue
  rows=json.load(open(R/MODE/(nm+'.json')))['rows'];rr={(r['file'],r['row']):r for r in rows}
  wanted=[r for r in json.load(open(ref))['rows'] if r.get('status')=='unresolved']
  prior=json.load(open(Path('.recovery46')/('cohort-'+MODE)/(nm+'.json')))['rows'];prior={f:{z['row']:z for z in zs} for f,zs in prior.items()};pins={e['pin']['file_name']:e['pin'] for e in group['events']};out=[]
  with TemporaryDirectory(prefix='mms50-shifted-') as d0:
   for f in sorted(set(r['file'] for r in wanted)):
    c=CDF(fetch(pins[f],Path(d0)));vs=lambda k:c.varget(probe+'_dis_'+k+'_fast').astype(float)
    P,V,n,h=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
    for r in wanted:
     if r['file']!=f:continue
     i=r['row'];z=prior[f][i];e=rr[(f,i)]['Bmean'];assert n[i]==z['n'] and h[i]==z['high_n'] and np.array_equal(V[i],z['V'])
     res=candidates(n[i],h[i],V[i],z['bounds']['good']['speed'],P[i],e,r)
     out.append(dict(file=f,row=i,**(res or dict(abstention='input gate'))));print(nm,i,out[-1].get('both_signs'),flush=True)
  dest.write_text(json.dumps(dict(probe=probe,day=day,rows=out),indent=2,allow_nan=False)+'\n')
  print(nm,len(out),sum(x.get('both_signs',False) for x in out),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
