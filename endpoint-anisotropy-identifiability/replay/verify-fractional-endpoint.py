"""Independent exact check of polynomial endpoint fraction root intervals.
Only matching first/independent replay files; no physical interpretation."""
from pathlib import Path
from fractions import Fraction as Q
import json,collections,hashlib,numpy as np
R=Path('.recovery54');counts=collections.Counter();roots_by_frame=collections.defaultdict(list);rare=[];receipts={}
def sign(x):return (x>0)-(x<0)
for p in sorted((R/'fractional-first').glob('*.json')):
 q=R/'fractional-independent'/p.name
 if not q.exists():continue
 assert p.read_bytes()==q.read_bytes();receipts[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 a=json.load(open(R/'aux-first'/p.name));aux={z['row']:z for z in a};rows=json.load(open(p));assert len(rows)==len(a)
 for r in rows:
  for frame,prefix in [('official',''),('mean','mean_')]:
   z=r[frame];c,b,e=map(Q,z['coefficients']);f=lambda x:c+b*x+e*x*x
   counts[frame,'rows']+=1
   if c==b==e==0:assert z['zero_everywhere'];counts[frame,'zero_everywhere']+=1;continue
   assert not z['zero_everywhere'];dis=b*b-4*e*c;vertex=-b/(2*e) if e and 0<-b/(2*e)<1 else None
   ep=(sign(c),sign(c+b+e));x=aux[r['row']];assert ep==(sign(Q(x[prefix+'retained_signed_anis'])),sign(Q(x[prefix+'full_signed_anis'])))
   # Independent root count based on endpoints and vertex discriminant, not bisection.
   if vertex is not None:
    sv=sign(-dis/e);assert sv==sign(f(vertex));n=(ep[0]*sv<0)+(ep[1]*sv<0)
   else:n=int(ep[0]*ep[1]<0)
   assert z['interior_sign_reversals']==n;counts[frame,'crossings']+=n;counts[frame,'opposite_endpoints']+=ep[0]*ep[1]<0
   counts[frame,'same_endpoints_two_crossings']+=n==2
   if n==2:rare.append((p.name,r['row'],frame,z['roots']))
   nr=0;last=Q(-1)
   for root in z['roots']:
    l,h=Q(root['lo']),Q(root['hi']);assert 0<=l<=h<=1 and l>=last;last=h
    if root['kind']=='crossing':
     assert h-l<=Q(1,2**45) and ((l==h and f(l)==0) or f(l)*f(h)<0);nr+=1;roots_by_frame[frame].append(float(1-(l+h)/2))
    if root['kind']=='boundary':assert l==h and l in [0,1] and f(l)==0
    if root['kind']=='tangent':assert l==h==vertex and f(l)==0 and dis==0
   assert nr==n
out=dict(counts={'|'.join(k):v for k,v in counts.items()},removal_fraction_quantiles={k:np.quantile(v,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist() for k,v in roots_by_frame.items()},rare_double_crossings=rare,receipts=receipts)
(R/'fractional-summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out['counts']);print(out['removal_fraction_quantiles']);print('double crossings',len(rare))
