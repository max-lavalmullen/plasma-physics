"""Exact rounded integrand decomposition feasibility for natural magnetotail MMS.
Isotropic transfer is a mathematical consistency repair, not calibrated error.
Use actual effective shell radius implied by the endpoint's rounded moments.
"""
from pathlib import Path
from fractions import Fraction as Q
from urllib.request import urlopen
from urllib.parse import urlencode
from tempfile import TemporaryDirectory
from cdflib import CDF
from mva_recovery import ROOT
import json,sys,hashlib,math,numpy as np,shutil,time
R=Path('.recovery49');O=Path('.recovery54');mode=sys.argv[1];assert mode in ('first','independent');i=int(sys.argv[2]);OUT=O/('feasible-'+mode);OUT.mkdir(exist_ok=True)
g=json.load(open(R/'holdout-inputs.json'))['groups'][i];probe,day=g['probe'],g['day'];nm=probe+'-'+day;prior={(v['file'],v['row']):v for v in json.load(open(R/mode/(nm+'.json')))['rows']};manifest=json.load(open(R/'aux-validation-pins.json'));pins={e['pin']['file_name'] for e in g['events']}
q=lambda x:Q(float(x));K=Q('1.6726e-6');I=range(3)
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

def integ(u,y,endpoint):
 if mode=='first':return sum((b-a)*(x+v)/2 for a,b,x,v in zip(u,u[1:],y,y[1:]))+((1-u[-1])*y[-1]/2 if endpoint else 0)
 w=[(u[1]-u[0])/2]+[(u[j+1]-u[j-1])/2 for j in range(1,len(u)-1)]+[(u[-1]-u[-2])/2]
 if endpoint:w[-1]+=(1-u[-1])/2
 return sum(a*b for a,b in zip(w,y))

def mat(p):return [[Q(x) for x in row] for row in p]
def sym(p):return [[(p[j][k]+p[k][j])/2 for k in I] for j in I]
def tr(p):return sum(p[j][j] for j in I)
def dot(a,b):return sum(a[j]*b[j] for j in I)
def bil(p,a,b):return sum(p[j][k]*a[j]*b[k] for j in I for k in I)
def add(p,t):return [[p[j][k]+t*(j==k) for k in I] for j in I]
def psd(p):
 assert p==sym(p)
 a,b,c=p[0][0],p[1][1],p[2][2];u,v,w=p[0][1],p[0][2],p[1][2]
 # independently evaluate determinant by either term expansion or Laplace expansion.
 det=a*b*c+2*u*v*w-a*w*w-b*v*v-c*u*u
 alt=a*(b*c-w*w)-u*(u*c-w*v)+v*(u*w-b*v);assert det==alt
 return min(a,b,c,a*b-u*u,a*c-v*v,b*c-w*w,det)>=0

def anis(p,e):return (3*bil(p,e,e)/dot(e,e)-tr(p))/2

def sqrtup(x):
 assert x>=0;k=10**14;j=math.isqrt(x.numerator*k*k//x.denominator);z=Q(j,k)
 if z*z<x:z+=Q(1,k)
 assert z*z>=x;return z

def outer(n,h,V,v2,P,e):
 # Adapt exact prior arbitrary-mean bound directly to squared radius, no sqrt of v2.
 T=tr(P);E=dot(e,e);m=n-h;A=anis(P,e);p=bil(P,e,e)/E
 if h==0:return A,A
 alpha=n*h/m;V2=dot(V,V);VPV=bil(P,V,V);Av2=dot(e,V)**2/E;pp=T-p;Vperp2=V2-Av2
 assert min(Vperp2,pp)>=0
 tmax=min(T,K*h*(v2-V2+2*sqrtup(VPV/(K*alpha)))+h/n*T)
 dmax=min(p,tmax,K*h*(v2-Av2+2*sqrtup(Av2*p/(K*alpha)))+h/n*p)
 perpmax=min(pp,tmax,K*h*(v2-Vperp2+2*sqrtup(Vperp2*pp/(K*alpha)))+h/n*pp)
 assert min(tmax,dmax,perpmax)>=0
 return A-dmax,A+perpmax/2

for f in sorted(pins):
 p=O/('aux-'+mode)/(f+'.json');out=OUT/p.name
 if not p.exists() or out.exists():continue
 other=O/('aux-'+('independent' if mode=='first' else 'first'))/p.name;assert other.exists() and other.read_bytes()==p.read_bytes()
 rows=json.load(open(p));indices=[a['row'] for a in rows];i0,i1=min(indices),max(indices);outrows=[]
 with TemporaryDirectory(prefix='mms54-feasible-') as name:
  a=CDF(fetch(manifest[f.replace('dis-moms','dis-momsaux')],Path(name)));P=probe+'_dis_'
  def get(k):return np.asarray(a.varget(P+k+'_fast',startrec=i0,endrec=i1))
  U,N,F,T=get('ugrid_int'),get('numberdensity_int'),get('numberflux_int_dbcs'),get('prestensor_int_dbcs')
  for rr in rows:
   j=rr['row'];k=j-i0;ok=(U[k]>0)&(U[k]<1);ug=[q(x) for x in U[k,ok]];den=[q(x) for x in N[k,ok]];fl=[[q(v) for v in x] for x in F[k,ok]];tt=[[[q(v) for v in x] for x in y] for y in T[k,ok]]
   n=integ(ug,den,True);nr=integ(ug,den,False);h=n-nr;ff=[integ(ug,[x[a] for x in fl],True) for a in I];fr=[integ(ug,[x[a] for x in fl],False) for a in I];fh=[ff[a]-fr[a] for a in I];V=[a/n for a in ff]
   pfull=sym(mat(rr['full_pressure_exact']));pret=sym(mat(rr['retained_pressure_exact']));b=[q(x) for x in rr['official_bhat']];old=prior[(f,j)];rot=rr['official_rotation'];bobs=[sum(q(rot[a][b])*q(old['Bmean'][a]) for a in I) for b in I]
   assert anis(pfull,b)==Q(rr['full_signed_anis']) and anis(pret,b)==Q(rr['retained_signed_anis']) and anis(pret,bobs)==Q(rr['mean_retained_signed_anis'])
   if not(psd(pfull) and psd(pret)):
    outrows.append(dict(row=j,status='rounded integral not PSD'));continue
   if h==0:
    if pret!=pfull or any(fh):outrows.append(dict(row=j,status='zero-density endpoint mismatch'));continue
    outrows.append(dict(row=j,status='zero endpoint',shift_over_scalar=0.,full_anis=str(anis(pfull,b)),retained_anis=str(anis(pret,b)),official_outer=[str(anis(pret,b)),str(anis(pret,b))],mean_outer=[str(anis(pret,bobs)),str(anis(pret,bobs))]));continue
   assert h>0 and nr>0
   dh=(1-ug[-1])/2;assert h==dh*den[-1] and fh==[dh*x for x in fl[-1]]
   # Direct and difference constructions of the endpoint central matrix.
   Th=sym([[dh*tt[-1][a][b] for b in I] for a in I]);ptail=[[Th[a][b]-K*fh[a]*fh[b]/h for b in I] for a in I]
   w=[fh[a]/h-fr[a]/nr for a in I];between=[[K*h*nr/n*w[a]*w[b] for b in I] for a in I]
   assert pfull==[[pret[a][b]+ptail[a][b]+between[a][b] for b in I] for a in I]
   # Compute exact dyadic isotropic repair preserving full tensor. Pick from a fixed grid.
   tau=Q(0)
   if not psd(ptail):
    for power in range(60,-1,-1):
     candidate=tr(pfull)/2**power
     if psd(add(ptail,candidate)):tau=candidate;break
    else:outrows.append(dict(row=j,status='no repair'));continue
   ptrep=add(ptail,tau);rrep=add(pret,-tau)
   if not psd(rrep):outrows.append(dict(row=j,status='repair exceeds retained PSD'));continue
   assert psd(ptrep) and pfull==[[rrep[a][b]+ptrep[a][b]+between[a][b] for b in I] for a in I]
   # Shell equivalent radius with exact raw trace; retained support ball iff raw second trace <= nr*K*v².
   v2=(tr(ptrep)+K*dot(fh,fh)/h)/(K*h);ret_trace=tr(rrep)+K*dot(fr,fr)/nr
   if v2<=0 or ret_trace>K*nr*v2:outrows.append(dict(row=j,status='retained ball fails'));continue
   assert anis(rrep,b)==anis(pret,b) and anis(rrep,bobs)==anis(pret,bobs)
   lo,hi=outer(n,h,V,v2,pfull,b);l2,h2=outer(n,h,V,v2,pfull,bobs);ar=anis(rrep,b);am=anis(rrep,bobs)
   assert lo<=ar<=hi and l2<=am<=h2
   outrows.append(dict(row=j,status='feasible',shift_over_scalar=float(3*tau/tr(pfull)),effective_radius2_shift=float(3*tau/tr(Th)),retained_ball_slack=float(1-ret_trace/(K*nr*v2)),full_anis=str(anis(pfull,b)),retained_anis=str(ar),official_outer=[str(lo),str(hi)],mean_outer=[str(l2),str(h2)]))
 out.write_text(json.dumps(outrows,indent=2,allow_nan=False)+'\n');print('FEASIBLE',mode,i,f,len(outrows),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
