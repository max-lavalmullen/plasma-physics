"""Exact rational feasible sign witnesses for an idealized DIS high-endpoint
split of civilian MMS natural magnetotail plasma. No onset or physical
missing-tail claim. Both components use the reported full mean. For each
reported (rounded) moment, PSD and trace constraints certified exactly."""
import json,sys,hashlib,time,shutil
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as Q
from urllib.request import urlopen
from urllib.parse import urlencode
from cdflib import CDF
from scipy.constants import proton_mass
from mva_recovery import ROOT
R=Path('.recovery48')
MODE=sys.argv[1]
assert MODE in ('first','independent')
OUT=R/MODE;OUT.mkdir(exist_ok=True)
K=Q(str(proton_mass))*10**21
def q(x):return Q(float(x))
def mat(T):return [[(q(T[i,j])+q(T[j,i]))/2 for j in range(3)] for i in range(3)]
def tr(A):return sum(A[i][i] for i in range(3))
def det(A):
 return A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1])-A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])+A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0])
def psd(A):
 assert all(A[i][j]==A[j][i] for i in range(3) for j in range(3))
 return all(A[i][i]>=0 for i in range(3)) and all(A[i][i]*A[j][j]-A[i][j]**2>=0 for i,j in [(0,1),(0,2),(1,2)]) and det(A)>=0
def sub(A,B):return [[A[i][j]-B[i][j] for j in range(3)] for i in range(3)]
def add(A,B):return [[A[i][j]+B[i][j] for j in range(3)] for i in range(3)]
def scale(A,t):return [[t*x for x in row] for row in A]
def anis(A,e):
 e2=sum(x*x for x in e)
 return (3*sum(e[i]*A[i][j]*e[j] for i in range(3) for j in range(3))/e2-tr(A))/2
def witness(n,h,V,v,P,e):
 # Exact rational interpretation of binary float moments, v and K pinned as
 # reported and previously computed. v is NOT a physically measured tail.
 n,h,v=q(n),q(h),q(v);V=list(map(q,V));e=list(map(q,e));P=mat(P)
 m=n-h;sv=v*v-sum(x*x for x in V)
 s=K*h*sv;T=tr(P);E=sum(x*x for x in e)
 if not (h>0 and m>0 and sv>=0 and E>0 and T>0 and psd(P) and 0<=s<=T and T-s<=K*m*sv):
  return dict(abstention='exact common-mean support/trace or PSD gate')
 A=[[e[i]*e[j]/E for j in range(3)] for i in range(3)]
 I=[[Q(int(i==j)) for j in range(3)] for i in range(3)]
 center=scale(P,s/T);assert psd(center) and psd(sub(P,center))
 outputs=[]
 for tag,target in [('parallel_shell',scale(A,s)),('perpendicular_shell',scale(sub(I,A),s/2))]:
  assert psd(target) and tr(target)==s
  def candidate(lam):
   U=add(scale(center,1-lam),scale(target,lam));W=sub(P,U)
   assert tr(U)==s and tr(W)==T-s
   return U,W
  # The feasible lambda interval contains 0 and is convex.
  lo,hi=Q(0),Q(1)
  if psd(candidate(hi)[1]):lo=hi
  else:
   for _ in range(24):
    md=(lo+hi)/2
    if psd(candidate(md)[1]):lo=md
    else:hi=md
  U,W=candidate(lo);assert psd(U) and psd(W)
  a=anis(W,e)
  outputs.append(dict(template=tag,lambda_num=lo.numerator,lambda_den=lo.denominator,
                      anis=float(a),anis_over_original_scalar=float(a/(T/3)),
                      exact_sign='parallel' if a>0 else 'perpendicular' if a<0 else 'zero',
                      min_diag=float(min(W[i][i] for i in range(3))),det_sign=(det(W)>0)-(det(W)<0)))
 lo,hi=min(x['anis'] for x in outputs),max(x['anis'] for x in outputs)
 return dict(scalar=float(T/3),nominal=float(anis(P,e)),shell_scalar=float(s/3),witnesses=outputs,
             both_signs=lo<0<hi,margin_over_original_scalar=float(min(-lo,hi)/(T/3)))
def fetch(p,d):
 f=d/p['file_name']
 if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==p['sha256'];return f
 assert shutil.disk_usage(d).free>p['file_size']+1800*2**20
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
def main():
 for group in json.load(open('.recovery47/pins.json')):
  probe,day=group['probe'],group['day'];nm=probe+'-'+day;dest=OUT/(nm+'.json')
  if dest.exists():continue
  rows=json.load(open('.recovery47'/Path(MODE)/(nm+'.json')))['rows']
  prior=json.load(open('.recovery46'/Path('cohort-'+MODE)/(nm+'.json')))['rows']
  prior={f:{z['row']:z for z in zs} for f,zs in prior.items()}
  pins={e['pin']['file_name']:e['pin'] for e in group['events']}
  result=[]
  with TemporaryDirectory(prefix='mms48-sign-') as d0:
   d=Path(d0)
   for f,pin in pins.items():
    c=CDF(fetch(pin,d))
    def vs(key):return c.varget(probe+'_dis_'+key+'_fast').astype(float)
    P,V,n,h=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
    for r in rows:
     if r['file']!=f:continue
     rec={k:r[k] for k in ('event','probe','file','row','start_ns')}
     if 'remaining_anis' not in r:result.append(rec|{'abstention':'prior FGM/FPI gate'});continue
     i=r['row'];z=prior[f][i];assert n[i]==z['n'] and h[i]==z['high_n'] and np.array_equal(V[i],z['V'])
     res=witness(n[i],h[i],V[i],z['bounds']['good']['speed'],P[i],r['Bmean'])
     if 'both_signs' in res:
      assert abs(res['nominal']-r['old_anis'])<=1e-10*max(1,r['old_Pscalar'])
     result.append(rec|res)
  dest.write_text(json.dumps({'probe':probe,'day':day,'rows':result},indent=2,allow_nan=False)+'\n')
  print(nm,len(result),'accepted',sum('both_signs' in z for z in result),'both',sum(z.get('both_signs',False) for z in result),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
