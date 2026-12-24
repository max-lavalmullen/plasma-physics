"""Alternative exact full-tensor sign certificates for the civilian DIS
endpoint decomposition; allocate shell covariance first to the Schur
complement orthogonal to the measured field, or first to its rank-one
complement. Both components retain the same full mean."""
import json,sys,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as Q
import numpy as np
from cdflib import CDF
from hubbert2024_dis_tensor_sign_feasible import K,q,mat,tr,psd,sub,add,scale,anis,fetch
MODE=sys.argv[1];assert MODE in ('first','independent')
R=Path('.recovery48');OUT=R/('schur-'+MODE);OUT.mkdir(exist_ok=True)
def exact_schur(n,h,V,v,P,e):
 n,h,v=q(n),q(h),q(v);V=list(map(q,V));e=list(map(q,e));P=mat(P)
 m=n-h;sv=v*v-sum(x*x for x in V);s=K*h*sv;T=tr(P);E=sum(x*x for x in e)
 if not (h>0 and m>0 and sv>=0 and E>0 and T>0 and psd(P) and 0<=s<=T and T-s<=K*m*sv):return dict(abstention='common mean feasibility')
 w=[sum(P[i][j]*e[j] for j in range(3)) for i in range(3)];den=sum(e[i]*w[i] for i in range(3))
 if den<=0:return dict(abstention='directional quadratic form zero')
 Qp=[[w[i]*w[j]/den for j in range(3)] for i in range(3)];Qc=sub(P,Qp)
 assert psd(Qp) and psd(Qc)
 assert all(sum(Qc[i][j]*e[j] for j in range(3))==0 for i in range(3))
 results=[]
 for name,A,B in [('orthogonal_first',Qc,Qp),('rank_one_first',Qp,Qc)]:
  a,b=tr(A),tr(B);x=min(a,s);y=s-x
  assert 0<=x<=a and 0<=y<=b
  U=add(scale(A,x/a if a else Q(0)),scale(B,y/b if b else Q(0)))
  W=sub(P,U);assert tr(U)==s and tr(W)==T-s and psd(U) and psd(W)
  an=anis(W,e)
  results.append(dict(template=name,anis=float(an),anis_over_original_scalar=float(an/(T/3)),sign=(an>0)-(an<0),
    first_weight=str(x/a if a else 0),second_weight=str(y/b if b else 0)))
 lo,hi=min(x['anis'] for x in results),max(x['anis'] for x in results)
 return dict(witnesses=results,both_signs=lo<0<hi,margin_over_original_scalar=float(min(-lo,hi)/(T/3)))
for group in json.load(open('.recovery47/pins.json')):
 probe,day=group['probe'],group['day'];nm=probe+'-'+day;dest=OUT/(nm+'.json')
 if dest.exists():continue
 rows=json.load(open(Path('.recovery47')/MODE/(nm+'.json')))['rows']
 prior=json.load(open(Path('.recovery46')/('cohort-'+MODE)/(nm+'.json')))['rows']
 prior={f:{z['row']:z for z in zs} for f,zs in prior.items()};pins={e['pin']['file_name']:e['pin'] for e in group['events']}
 out=[]
 with TemporaryDirectory(prefix='mms48-schur-') as d0:
  for f,pin in pins.items():
   c=CDF(fetch(pin,Path(d0)))
   def vs(key):return c.varget(probe+'_dis_'+key+'_fast').astype(float)
   P,V,n,h=vs('prestensor_gse'),vs('bulkv_gse'),vs('numberdensity'),vs('densityextrapolation_high')
   for r in rows:
    if r['file']!=f:continue
    rec={k:r[k] for k in ('event','probe','file','row','start_ns')}
    if 'remaining_anis' not in r:out.append(rec|{'abstention':'prior FGM/FPI gate'});continue
    i=r['row'];z=prior[f][i];assert n[i]==z['n'] and h[i]==z['high_n'] and np.array_equal(V[i],z['V'])
    out.append(rec|exact_schur(n[i],h[i],V[i],z['bounds']['good']['speed'],P[i],r['Bmean']))
 dest.write_text(json.dumps({'probe':probe,'day':day,'rows':out},indent=2,allow_nan=False)+'\n')
 print(nm,len(out),sum('both_signs' in z for z in out),sum(z.get('both_signs',False) for z in out),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
