"""Exact fractional endpoint sensitivity of civilian MMS ion pressure.
Retain a fraction lambda of the algorithmic upper trapezoid, recenter the
pressure at each resulting mean. This is not an instrumental uncertainty law.
"""
from pathlib import Path
from fractions import Fraction as Q
from urllib.request import urlopen
from urllib.parse import urlencode
from tempfile import TemporaryDirectory
from cdflib import CDF
from mva_recovery import ROOT
import json,sys,hashlib,math,numpy as np,shutil,time
R=Path('.recovery49');O=Path('.recovery54');mode=sys.argv[1];assert mode in ('first','independent');i=int(sys.argv[2]);OUT=O/('fractional-'+mode);OUT.mkdir(exist_ok=True)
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

def sg(x):return (x>0)-(x<0)
def polynomial(nr,h,fr,fh,Tr,Th,b):
 # Multiply the anisotropy by positive density. In both forward and reverse
 # expansion, the result must coincide at every checked rational node.
 def anraw(F):return (3*dot(F,b)**2/dot(b,b)-dot(F,F))/2
 def acr(F,G):return (3*dot(F,b)*dot(G,b)/dot(b,b)-dot(F,G))/2
 ar,ah=anis(Tr,b),anis(Th,b)
 c=nr*ar-K*anraw(fr);d=nr*ah+h*ar-2*K*acr(fr,fh);e=h*ah-K*anraw(fh)
 def p(x):return c+d*x+e*x*x
 for x in [Q(0),Q(1,7),Q(1,2),Q(6,7),Q(1)]:
  N=nr+x*h;F=[fr[a]+x*fh[a] for a in I];T=[[Tr[a][b]+x*Th[a][b] for b in I] for a in I]
  P=[[T[a][b]-K*F[a]*F[b]/N for b in I] for a in I]
  assert p(x)==N*anis(P,b)
 knots=[Q(0),Q(1)]
 if e and 0<(-d/(2*e))<1:knots.insert(1,-d/(2*e))
 if c==d==e==0:return dict(coefficients=[str(c),str(d),str(e)],zero_everywhere=True,roots=[],interior_sign_reversals=0)
 roots=[];interior=0
 for j,x in enumerate(knots):
  if p(x)==0:
   # An interior vertex is a tangent (double) root, not a sign reversal.
   roots.append({'lo':str(x),'hi':str(x),'kind':'boundary' if x in (0,1) else 'tangent'})
 for l,r in zip(knots,knots[1:]):
  a,b0=p(l),p(r)
  if not(a*b0<0):continue
  # Each segment is monotone. Independent bisection endpoints retain opposite signs.
  for _ in range(45):
   x=(l+r)/2;y=p(x)
   if y==0:l=r=x;break
   if sg(y)==sg(a):l=x;a=y
   else:r=x;b0=y
  assert (l==r and p(l)==0) or p(l)*p(r)<0
  roots.append({'lo':str(l),'hi':str(r),'kind':'crossing'});interior+=1
 return dict(coefficients=[str(c),str(d),str(e)],zero_everywhere=False,roots=sorted(roots,key=lambda r:Q(r['lo'])),interior_sign_reversals=interior)

for f in sorted(pins):
 p=O/('aux-'+mode)/(f+'.json');out=OUT/p.name
 if not p.exists() or out.exists():continue
 other=O/('aux-'+('independent' if mode=='first' else 'first'))/p.name;assert other.exists() and other.read_bytes()==p.read_bytes()
 rows=json.load(open(p));indices=[a['row'] for a in rows];i0,i1=min(indices),max(indices);outrows=[]
 with TemporaryDirectory(prefix='mms54-fractional-') as name:
  a=CDF(fetch(manifest[f.replace('dis-moms','dis-momsaux')],Path(name)));P=probe+'_dis_'
  def get(k):return np.asarray(a.varget(P+k+'_fast',startrec=i0,endrec=i1))
  U,N,F,T=get('ugrid_int'),get('numberdensity_int'),get('numberflux_int_dbcs'),get('prestensor_int_dbcs')
  for rr in rows:
   j=rr['row'];k=j-i0;ok=(U[k]>0)&(U[k]<1);ug=[q(x) for x in U[k,ok]];den=[q(x) for x in N[k,ok]];fl=[[q(v) for v in x] for x in F[k,ok]];tt=[[[q(v) for v in x] for x in y] for y in T[k,ok]]
   nr=integ(ug,den,False);h=(1-ug[-1])*den[-1]/2;fr=[integ(ug,[x[a] for x in fl],False) for a in I];fh=[(1-ug[-1])*v/2 for v in fl[-1]]
   assert nr>0 and h>=0
   Tr=[[integ(ug,[x[a][b] for x in tt],False) for b in I] for a in I];Th=[[(1-ug[-1])*v/2 for v in row] for row in tt[-1]]
   b=[q(x) for x in rr['official_bhat']];old=prior[(f,j)];rot=rr['official_rotation'];bobs=[sum(q(rot[a][b])*q(old['Bmean'][a]) for a in I) for b in I]
   outrow={'row':j}
   for name,B in [('official',b),('mean',bobs)]:
    z=polynomial(nr,h,fr,fh,Tr,Th,B);c,d,e=map(Q,z['coefficients']);prefix='' if name=='official' else 'mean_'
    assert c/nr==Q(rr[prefix+'retained_signed_anis']) and (c+d+e)/(nr+h)==Q(rr[prefix+'full_signed_anis'])
    # Opposite endpoint signs imply exactly one interior crossing; same sign may have two.
    if c*(c+d+e)<0:assert z['interior_sign_reversals']==1
    outrow[name]=z
   outrows.append(outrow)
 out.write_text(json.dumps(outrows,indent=2,allow_nan=False)+'\n');print('FRACTIONAL',mode,i,f,len(outrows),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
