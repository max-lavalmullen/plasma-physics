"""Exact rational Lagrangian upper bounds for either retained anisotropy sign.
Numerical optimization proposes multipliers only; each bound is exact.
Model: reported central tensor, high-endpoint shell and retained speed ball.
Civilian natural magnetotail data; no physical tail or stability inference."""
import json,sys,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as Q
import numpy as np
from scipy.optimize import minimize
from cdflib import CDF
from hubbert2024_dis_tensor_sign_outer import fetch
from hubbert2024_dis_tensor_sign_feasible import K,q,mat,tr,psd,sub,add,scale,anis,det
R=Path('.recovery49');MODE=sys.argv[1];OUT=R/('quadratic-'+MODE);OUT.mkdir(exist_ok=True)
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def mul(A,x):return [dot(r,x) for r in A]
def outer(x,y):return [[a*b for b in y] for a in x]
def eye():return [[Q(int(i==j)) for j in range(3)] for i in range(3)]
def inv(A):
 d=det(A);assert d!=0
 return [[(-1)**(i+j)*(A[(j+1)%3][(i+1)%3]*A[(j+2)%3][(i+2)%3]-A[(j+1)%3][(i+2)%3]*A[(j+2)%3][(i+1)%3]) * (-1)**(i+j)/d for j in range(3)] for i in range(3)]
# cyclic cofactor formula above; verify exact identity on every inverse.
def checked_inv(A):
 B=inv(A);assert all(dot(A[i],[B[k][j] for k in range(3)])==int(i==j) for i in range(3) for j in range(3));return B
# Quadratic represented as c + 2 b·x + x^T M x.
def plus(F,G,t=Q(1)):
 c,b,M=F;d,a,N=G;return c+t*d,[x+t*y for x,y in zip(b,a)],add(M,scale(N,t))
def fm(F):return float(F[0]),np.array(F[1],float),np.array(F[2],float)
def value(F,w):return F[0]+2*dot(F[1],w)+dot(w,mul(F[2],w))
def exact_dual(F,C,L):
 G=F
 for g,l in zip(C,L):
  assert l>=0;G=plus(G,g,-l)
 c,b,M=G;N=scale(M,-1)
 if not psd(N) or det(N)<=0:return None
 B=checked_inv(N);w=mul(B,b)
 return c+dot(b,w),w

def make(n,h,V,v,P,e):
 n,h,v=q(n),q(h),q(v);V=list(map(q,V));e=list(map(q,e));P=mat(P)
 m=n-h;T=tr(P);E=dot(e,e)
 if not (n>h>0 and E>0 and T>0 and v>0 and psd(P) and det(P)>0):return None
 A=anis(P,e);I=eye();H=scale(outer(e,e),1/E);J=sub(I,H);alpha=n*h/m
 z=[Q(0)]*3;V2=dot(V,V)
 # x = w/v for numerical conditioning; all tensors in units T.
 a=K*h*v*v/T;d=K*alpha*v*v/T;V0=[x/v for x in V];V02=dot(V0,V0)
 S=(a*(1-V02),[-a*x for x in V0],scale(I,-a)) # shell central trace / T
 B=(Q(0),z,scale(sub(H,scale(J,Q(1,2))),d)) # drift anis / T
 # plus/minus retained anis: split shell covariance contributes [-S,S/2].
 Fplus=plus(plus((A/T,z,scale(I,0)),B,-1),S,Q(1,2))
 Fminus=plus(plus((-A/T,z,scale(I,0)),B),S)
 # Additional upper bounds exploiting Dpar <= p and Dperp <= T-p.
 p=dot(e,mul(P,e))/E/T
 # Aret = A + .5 Dperp - Dpar; Dpar >= driftpar.
 Fplus2=(A/T+(1-p)/2,z,scale(H,-d))
 # -Aret = -A+Dpar-.5Dperp; Dperp >= driftperp.
 Fminus2=(-A/T+p,z,scale(J,-d/2))
 # Necessary convex inequalities g(x)<=0: ellipsoid exact, shell mean and
 # retained mean inside speed ball, total removed trace <= T, retained
 # central trace <= its ball budget. Last difference simplifies to
 # tr(P) <= Kn(v²-|V|²), independent of w, so not needed.
 C=[(-Q(1),z,scale(checked_inv(P),K*alpha*v*v)),(V02-1,V0,I),
    (V02-1,[-h/m*x for x in V0],scale(I,(h/m)**2)),
    plus(S,(-Q(1),z,scale(I,d)))]
 return Fplus,Fminus,Fplus2,Fminus2,C,T

def optimize(F,C):
 c,b,M=fm(F);cs=np.array([fm(g)[0] for g in C]);bs=np.array([fm(g)[1] for g in C]);Ms=np.array([fm(g)[2] for g in C]);
 # rescale each necessary constraint by its coefficient magnitude for
 # multiplier conditioning; exact rationals are used in certificate.
 scales=[max(Q(1),abs(g[0]),*(abs(x) for x in g[1]),*(abs(x) for r in g[2] for x in r)) for g in C]
 C=[plus((Q(0),[Q(0)]*3,scale(eye(),0)),g,1/s) for g,s in zip(C,scales)]
 cs=np.array([fm(g)[0] for g in C]);bs=np.array([fm(g)[1] for g in C]);Ms=np.array([fm(g)[2] for g in C]);
 # minimize t + b^T N^{-1} b over nonnegative multipliers (convex),
 # enforce strict positive definiteness by a numerical margin.
 def calc(l):
  N=np.einsum('i,ijk->jk',l,Ms)-M;bb=b-l@bs;cc=c-l@cs
  ev=np.linalg.eigvalsh(N);return N,bb,cc,ev[0]
 def fun(l):
  N,bb,cc,lo=calc(l)
  if lo<=1e-12:return 1e4+1e4*abs(lo)+np.linalg.norm(l)
  return cc+bb@np.linalg.solve(N,bb)
 def jac(l):
  N,bb,cc,lo=calc(l)
  if lo<=1e-12:return np.zeros(len(C))
  x=np.linalg.solve(N,bb);return -(cs+2*bs@x+np.einsum('i,kij,j->k',x,Ms,x))
 candidates=[]
 for s in [1.,.1,10.]:
  L=np.array([s,0.,0.,0.]);
  while calc(L)[3]<1e-8:L[0]*=2
  res=minimize(fun,L,jac=jac,method='SLSQP',bounds=[(0,None)]*len(C),constraints=[{'type':'ineq','fun':lambda l:calc(l)[3]-1e-10}],options={'maxiter':150,'ftol':1e-12})
  for l in [L,res.x]:
   if np.isfinite(l).all():
    ql=[Q(str(max(0,float(x)))).limit_denominator(10**12) for x in l]
    for eps in [Q(0),Q(1,10**9),Q(1,10**6)]:
     ls=ql.copy();ls[0]+=eps;v=exact_dual(F,C,ls)
     if v is not None:candidates.append((v[0],ls,v[1]))
 if not candidates:return None
 val,ls,w=min(candidates,key=lambda x:x[0]);return val,[x/s for x,s in zip(ls,scales)],w

def bound(n,h,V,v,P,e):
 got=make(n,h,V,v,P,e)
 if not got:return None
 fp,fm_,fp2,fm2,C,T=got
 out={}
 for tag,F,G in [('plus',fp,fp2),('minus',fm_,fm2)]:
  candidates=[]
  for i,t in enumerate([Q(0),Q(1),Q(1,2),Q(1,4),Q(3,4)]):
   H=plus(F,plus(G,F,-1),t);a=optimize(H,C)
   if a is not None:
    val,ls,w=a
    rv=exact_dual(H,C,ls);assert rv is not None and rv[0]==val
    candidates.append((val,t,ls,w))
   if candidates and candidates[-1][0]<0:break
  if candidates:
   val,t,ls,w=min(candidates,key=lambda x:x[0]);out[tag]=dict(upper=float(val*T),exact_upper=str(val*T),blend=str(t),multipliers=list(map(str,ls)),dual_optimizer=list(map(str,w)))
 if 'plus' in out and 'minus' in out:
  assert Q(out['plus']['exact_upper'])+Q(out['minus']['exact_upper'])>=0
 out['status']='perpendicular' if 'plus' in out and Q(out['plus']['exact_upper'])<0 else 'parallel' if 'minus' in out and Q(out['minus']['exact_upper'])<0 else 'unresolved'
 return out

def main():
 for group in json.load(open(R/'holdout-inputs.json'))['groups']:
  probe,day=group['probe'],group['day'];nm=probe+'-'+day;dest=OUT/(nm+'.json');ref=R/('refine-'+MODE)/(nm+'.json')
  if dest.exists() or not ref.exists():continue
  rows=json.load(open(R/MODE/(nm+'.json')))['rows'];rr={(r['file'],r['row']):r for r in rows}
  wanted=[r for r in json.load(open(ref))['rows'] if r.get('status')=='unresolved']
  prior=json.load(open(Path('.recovery46')/('cohort-'+MODE)/(nm+'.json')))['rows'];prior={f:{z['row']:z for z in zs} for f,zs in prior.items()};pins={e['pin']['file_name']:e['pin'] for e in group['events']};out=[]
  with TemporaryDirectory(prefix='mms50-quad-') as d0:
   for f in sorted(set(r['file'] for r in wanted)):
    c=CDF(fetch(pins[f],Path(d0)));vs=lambda k:c.varget(probe+'_dis_'+k+'_fast').astype(float)
    P,V,n,h=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
    for r in wanted:
     if r['file']!=f:continue
     i=r['row'];z=prior[f][i];e=rr[(f,i)]['Bmean'];assert n[i]==z['n'] and h[i]==z['high_n'] and np.array_equal(V[i],z['V'])
     res=bound(n[i],h[i],V[i],z['bounds']['good']['speed'],P[i],e)
     out.append(dict(file=f,row=i,**(res or dict(abstention='input gate'))));print(nm,i,out[-1]['status'],flush=True)
  dest.write_text(json.dumps(dict(probe=probe,day=day,rows=out),indent=2,allow_nan=False)+'\n')
  print(nm,len(out),sum(x.get('status') in ('parallel','perpendicular') for x in out),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
