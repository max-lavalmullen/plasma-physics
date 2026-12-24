"""Independent exact audit of all frozen DIS shell/ball sign certificates.
Rebuild stored witness tensors with independent principal-minor arithmetic;
rebuild outer and projected bounds from formulas; validate stored quadratic
multipliers by exact finite-difference reconstruction of the quadratic.
No optimization, fitting, or physical instability inference."""
from pathlib import Path
from fractions import Fraction as Q
from urllib.request import urlopen
from urllib.parse import urlencode
from tempfile import TemporaryDirectory
from cdflib import CDF
from mva_recovery import ROOT
from scipy.constants import proton_mass
from itertools import permutations
import sys,json,hashlib,math,numpy as np,collections,shutil,time
R=Path('.recovery49');O=Path('.recovery54');D=O/'certificate-audit';D.mkdir(exist_ok=True);i=int(sys.argv[1]);g=json.load(open(R/'holdout-inputs.json'))['groups'][i];probe,day=g['probe'],g['day'];nm=probe+'-'+day+'.json';out=D/nm
if out.exists():sys.exit()
phases=['first','outer-first','refine-first','quadratic-first','shifted-first'];archive=json.load(open(R/'run50-compact-summary.json'))['group_counts'][nm]
for x in phases:
 p=R/x/nm;pp=R/x.replace('first','independent')/nm;assert hashlib.sha256(p.read_bytes()).hexdigest()==hashlib.sha256(pp.read_bytes()).hexdigest()==archive['sha'][x]
phase=[{(a['file'],a['row']):a for a in json.load(open(R/m/nm))['rows']} for m in phases];prior=json.load(open(Path('.recovery46')/'cohort-first'/nm))['rows'];C={(f,v['row']):v for f,rows in prior.items() for v in rows};K=Q(str(proton_mass))*10**21;I=range(3);q=lambda x:Q(float(x));eye=[[Q(a==b) for b in I] for a in I];zero=[Q(0)]*3
def tr(P):return sum(P[j][j] for j in I)
def dot(x,y):return sum(x[j]*y[j] for j in I)
def mv(P,x):return [dot(r,x) for r in P]
def bil(P,x,y):return dot(x,mv(P,y))
def ma(P,Q0,c=Q(1)):return [[P[a][b]+c*Q0[a][b] for b in I] for a in I]
def sc(P,t):return [[t*x for x in r] for r in P]
def op(x):return [[a*b for b in x] for a in x]
def det(P):
 return sum((-1)**sum(p[a]>p[b] for a in I for b in I if a<b)*math.prod(P[j][p[j]] for j in I) for p in permutations(I))
def psd(P):
 assert all(P[a][b]==P[b][a] for a in I for b in I)
 return min(*(P[a][a] for a in I),*(P[a][a]*P[b][b]-P[a][b]**2 for a in I for b in I if a<b),det(P))>=0

def anis(P,e):return (3*bil(P,e,e)/dot(e,e)-tr(P))/2

def fetch(pin,d):
 f=d/pin['file_name'];assert shutil.disk_usage(d).free>pin['file_size']+1100*2**20
 for j in range(3):
  try:
   h=hashlib.sha256();n=0
   with urlopen(ROOT+'download/science?'+urlencode({'file':f.name}),timeout=120) as a,f.open('wb') as b:
    while z:=a.read(1024*1024):h.update(z);n+=len(z);assert n<=pin['file_size'];b.write(z)
   assert n==pin['file_size'] and h.hexdigest()==pin['sha256'];return f
  except (OSError,TimeoutError):
   f.unlink(missing_ok=True)
   if j==2:raise
   time.sleep(j+1)
 raise AssertionError

def root_hi(x):
 assert x>=0;scale=10**14;j=math.isqrt(x.numerator*scale**2//x.denominator);y=Q(j,scale)
 return y if y*y==x else y+Q(1,scale)

def check_decomp(n,h,V,v2,P,e,w,S):
 m=n-h;U=[a+b for a,b in zip(V,w)];W=[a-h/m*b for a,b in zip(V,w)];d=sc(op(w),K*n*h/m);T=ma(ma(P,d,-1),S,-1)
 assert psd(S) and psd(T) and tr(S)==K*h*(v2-dot(U,U)) and tr(T)<=K*m*(v2-dot(W,W))
 return anis(T,e)

def both_witnesses(n,h,V,v2,P,e,x,y):
 s0=K*h*(v2-dot(V,V));T=tr(P);E=dot(e,e);H=sc(op(e),1/E);J=ma(eye,H,-1);w=mv(P,e);den=dot(w,e);a=[]
 for witness in x.get('witnesses',[]):
  A=sc(op(w),1/den);B=ma(P,A,-1)
  if witness['template']=='orthogonal_first':A,B=B,A
  S=ma(sc(A,Q(witness['first_weight'])),sc(B,Q(witness['second_weight'])))
  z=check_decomp(n,h,V,v2,P,e,zero,S);assert (z>0)-(z<0)==witness['sign'] and float(z)==witness['anis'];a.append(z)
 alt=x.get('alternate',{})
 for witness in alt.get('witnesses',[]):
  target=sc(H,s0) if witness['template']=='parallel_shell' else sc(J,s0/2);l=Q(witness['lambda_num'],witness['lambda_den']);S=ma(sc(P,s0/T*(1-l)),sc(target,l));z=check_decomp(n,h,V,v2,P,e,zero,S);assert float(z)==witness['anis'];a.append(z)
 if y:
  for key in ['plus','minus']:
   if key not in y:continue
   cert=y[key];v=root_hi(v2); # exact v2 comes from rational float v; compute its exact sqrt using numerator/denominator
   v=Q(math.isqrt(v2.numerator),math.isqrt(v2.denominator));assert v*v==v2
   w=[v*Q(r) for r in cert['x']];S=[[Q(c) for c in r] for r in cert['shell_covariance']];z=check_decomp(n,h,V,v2,P,e,w,S);assert z==Q(cert['exact_anis']);a.append(z)
 return a

def outer(n,h,V,v2,P,e):
 A=anis(P,e);T=tr(P);E=dot(e,e);p=bil(P,e,e)/E
 if not h:return A,A
 m=n-h;alpha=n*h/m;V2=dot(V,V);a=dot(V,e)**2/E;pp=T-p
 t=min(T,K*h*(v2-V2+2*root_hi(bil(P,V,V)/(K*alpha)))+h/n*T)
 dp=min(p,t,K*h*(v2-a+2*root_hi(a*p/(K*alpha)))+h/n*p)
 dq=min(pp,t,K*h*(v2-(V2-a)+2*root_hi((V2-a)*pp/(K*alpha)))+h/n*pp)
 return A-dp,A+dq/2

def refine(n,h,V,v,P,e):
 # Recompute independently with exact certified sqrt brackets and a quadratic convex lower envelope.
 T=tr(P);E=dot(e,e);p=bil(P,e,e)/E;m=n-h;alpha=n*h/m;V2=dot(V,V);a=dot(e,V);A=anis(P,e)
 ub=min(T,max(sum(abs(x) for x in row) for row in P));lb=max(P[j][j] for j in I);assert psd(ma(sc(eye,ub),P,-1))
 for _ in range(32):
  c=(ub+lb)/2
  if psd(ma(sc(eye,c),P,-1)):ub=c
  else:lb=c
 r=root_hi(ub/(K*alpha));vs=root_hi(V2);dotup=root_hi(bil(P,V,V)/(K*alpha));wmax=min(v+n/h*vs,r+m/h*vs);wmin=max(Q(0),n/h*max(Q(0),vs-Q(1,10**14))-v)
 tmax=min(T,K*(h*v*v-n*V2+h*h/m*wmax*wmax));tmin=max(Q(0),K*h*(v*v-V2-2*dotup),K*(h*v*v-n*V2+h*h/m*wmin*wmin))
 L=v*v*E;bb=p*E/K;sv=root_hi(L);rd=root_hi(bb*h*m/n);l=max(-h*sv,n*a-m*sv,h*a-rd);u=min(h*sv,n*a+m*sv,h*a+rd);assert l<=u
 f=lambda k:n*(k-h*a)**2/(h*m);gg=lambda k:bb-m*L+(n*a-k)**2/m;cl=lambda x:max(l,min(u,x));can=[l,u,cl(h*a),cl(n*a)]
 dis=h*(bb+n*a*a-m*L)
 if dis>=0: x=root_hi(dis);can += [cl(x),cl(-x)]
 # Evaluate weighted lower bound as exact quadratic via three values and vertex.
 ww=[Q(0),Q(1)]
 for x in can:
  df=2*n*(x-h*a)/(h*m);dg=2*(x-n*a)/m
  if df!=dg:ww.append(max(Q(0),min(Q(1),-dg/(df-dg))))
 vals=[]
 for w in ww:
  P0=lambda x:w*f(x)+(1-w)*gg(x);c=P0(Q(0));aa=(P0(Q(1))+P0(Q(-1))-2*c)/2;bb0=(P0(Q(1))-P0(Q(-1)))/2;assert aa>0;vals.append(P0(cl(-bb0/(2*aa))))
 dl=max(Q(0),K*max(Q(0),max(vals))/E,tmin-(T-p));dh=min(p,tmax,K*min(bb,max(h*L+(n*a-l)**2/m-n*a*a,h*L+(n*a-u)**2/m-n*a*a))/E)
 return A-dh+max(Q(0),tmin-dh)/2,A-dl+min(T-p,tmax-dl)/2

def inverse(P):
 # Gauss-Jordan, independent of cofactor formula.
 M=[list(P[j])+list(eye[j]) for j in I]
 for j in I:
  k=next(k for k in range(j,3) if M[k][j]);M[j],M[k]=M[k],M[j];d=M[j][j];M[j]=[x/d for x in M[j]]
  for k in I:
   if k==j:continue
   d=M[k][j];M[k]=[a-d*b for a,b in zip(M[k],M[j])]
 assert [r[:3] for r in M]==eye;return [r[3:] for r in M]

def dual(n,h,V,v,P,e,cert,tag):
 m=n-h;T=tr(P);a=K*h*v*v/T;d=K*n*h/m*v*v/T;V0=[x/v for x in V];A=anis(P,e)/T;pr=bil(P,e,e)/dot(e,e)/T;inv=inverse(P);t=Q(cert['blend']);L=list(map(Q,cert['multipliers']));assert 0<=t<=1 and all(x>=0 for x in L)
 def G(x):
  S=a*(1-dot([u+w for u,w in zip(V0,x)],[u+w for u,w in zip(V0,x)]));D=d*(3*dot(e,x)**2/dot(e,e)-dot(x,x))/2;drpar=d*dot(e,x)**2/dot(e,e);drper=d*dot(x,x)-drpar
  F1=A-D+S/2 if tag=='plus' else -A+D+S;F2=A+(1-pr)/2-drpar if tag=='plus' else -A+pr-drper/2
  Gs=[K*n*h/m*v*v*bil(inv,x,x)-1,dot([a+b for a,b in zip(V0,x)],[a+b for a,b in zip(V0,x)])-1,dot([a-h/m*b for a,b in zip(V0,x)],[a-h/m*b for a,b in zip(V0,x)])-1,S-1+d*dot(x,x)]
  return (1-t)*F1+t*F2-dot4(L,Gs)
 def dot4(x,y):return sum(a*b for a,b in zip(x,y))
 c=G(zero);unit=[list(x) for x in eye];b=[(G(x)-G([-y for y in x]))/4 for x in unit];diag=[(G(x)+G([-y for y in x])-2*c)/2 for x in unit]
 M=[[diag[i] if i==j else (G([unit[i][k]+unit[j][k] for k in I])-G(unit[i])-G(unit[j])+c)/2 for j in I] for i in I];N=sc(M,-1);assert psd(N) and det(N)>0
 w=list(map(Q,cert['dual_optimizer']));assert mv(N,w)==b;hi=(c+dot(b,w))*T;assert hi==Q(cert['exact_upper']);return hi

pins={e['pin']['file_name']:e['pin'] for e in g['events']};counts=collections.Counter();records=[]
with TemporaryDirectory(prefix='mms54-cert-audit-') as name:
 d=Path(name)
 for file,pin in sorted(pins.items()):
  kk=[k for k in phase[1] if k[0]==file]
  if not kk:continue
  cf=CDF(fetch(pin,d));vs=lambda k:cf.varget(probe+'_dis_'+k+'_fast').astype(float);Ps,Vs,ns,hs=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
  for k in kk:
   j=k[1];old=C[k];n,h=q(ns[j]),q(hs[j]);V=list(map(q,Vs[j]));v=q(old['bounds']['good']['speed']);v2=v*v;P=[[(q(Ps[j,a,b])+q(Ps[j,b,a]))/2 for b in I] for a in I];e=list(map(q,phase[0][k]['Bmean']));r=phase[0][k];a=phase[1][k];b=phase[2].get(k);c=phase[3].get(k);z=phase[4].get(k);T=tr(P);m=n-h
   if a['exact_both'] or z and z.get('both_signs'):
    vals=both_witnesses(n,h,V,v2,P,e,r,z);assert min(vals)<0<max(vals);st='both';method='witness';margin=min(-min(vals),max(vals))
   else:
    # A proportional common-mean split suffices for nonemptiness at these rows.
    s0=K*h*(v2-dot(V,V));assert 0<=s0<=T and T-s0<=K*m*(v2-dot(V,V)) and psd(P)
    if a['status'] in ['parallel','perpendicular']:
     lo,hi=outer(n,h,V,v2,P,e);st='parallel' if lo>0 else 'perpendicular' if hi<0 else 'unresolved';assert st==a['status'];margin=lo if lo>0 else -hi;assert margin==Q(a['exact_margin']);method='outer'
    elif b and b.get('status') in ['parallel','perpendicular']:
     lo,hi=refine(n,h,V,v,P,e);st='parallel' if lo>0 else 'perpendicular' if hi<0 else 'unresolved';assert st==b['status'];margin=lo if lo>0 else -hi;assert margin==Q(b['margin']);method='refine'
    elif c and c.get('status') in ['parallel','perpendicular']:
     st=c['status'];tag='plus' if st=='perpendicular' else 'minus';hi=dual(n,h,V,v,P,e,c[tag],tag);assert hi<0;margin=-hi;method='dual'
    else:raise AssertionError((k,'unresolved'))
   counts[st]+=1;counts[method]+=1;records.append(dict(file=file,row=j,status=st,method=method,margin=str(margin)))
  (d/file).unlink()
expected=archive['counts'];assert counts['both']==expected.get('both',0) and counts['parallel']==expected.get('parallel',0) and counts['perpendicular']==expected.get('perpendicular',0)
out.write_text(json.dumps(dict(group=nm,counts=dict(counts),rows=records),indent=2)+'\n');print('INDEPENDENT CERT AUDIT',i,nm,dict(counts),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
