"""Frozen civilian MMS magnetotail DIS auxiliary audit; exact independent
interval vs nodal integration from pinned public aux CDFs. No interpretation
as physical pressure errors, instability, or actual missing populations."""
from pathlib import Path
from fractions import Fraction as Q
from urllib.request import urlopen
from urllib.parse import urlencode
from tempfile import TemporaryDirectory
from datetime import date,timedelta
from cdflib import CDF,cdfepoch
from mva_recovery import ROOT
import numpy as np,sys,json,hashlib,time,shutil
R=Path('.recovery49');O=Path('.recovery54');mode=sys.argv[1];assert mode in ('first','independent');i=int(sys.argv[2]);OUT=O/('aux-'+mode);OUT.mkdir(exist_ok=True)
g=json.load(open(R/'holdout-inputs.json'))['groups'][i];probe,day=g['probe'],g['day'];nm=probe+'-'+day;prior=json.load(open(R/mode/(nm+'.json')))['rows'];sha=json.load(open(R/'run50-compact-summary.json'))['group_counts'][nm+'.json']['sha']['first'];assert hashlib.sha256((R/mode/(nm+'.json')).read_bytes()).hexdigest()==sha
C=json.load(open(Path('.recovery46')/('cohort-'+mode)/(nm+'.json')))['rows'];coh={(f,x['row']):x for f,rows in C.items() for x in rows}
manifest_path=R/'aux-validation-pins.json';manifest=json.load(open(manifest_path));pins={e['pin']['file_name']:e['pin'] for e in g['events']}
q=lambda x:Q(float(x));K=Q('1.6726e-6');QE=Q('1.602176634e-19');MP=Q('1.6726e-27')
def download(pin,d):
 f=d/pin['file_name'];assert shutil.disk_usage(d).free>pin['file_size']+1100*2**20
 for j in range(3):
  try:
   h=hashlib.sha256();n=0
   with urlopen(ROOT+'download/science?'+urlencode({'file':f.name}),timeout=120) as a,f.open('wb') as b:
    while z:=a.read(1024*1024):h.update(z);n+=len(z);assert n<=pin['file_size'];b.write(z)
   assert n==pin['file_size'] and ('sha256' not in pin or h.hexdigest()==pin['sha256']);return f,pin|{'sha256':h.hexdigest()}
  except (OSError,TimeoutError):
   f.unlink(missing_ok=True)
   if j==2:raise
   time.sleep(j+1)
 raise AssertionError

def metadata():
 p=dict(start_date=day,end_date=str(date.fromisoformat(day)+timedelta(days=1)),sc_id=probe,instrument_id='fpi',data_rate_mode='fast',data_level='l2',descriptor='dis-momsaux')
 r=json.load(urlopen(ROOT+'file_info/science?'+urlencode(p),timeout=45));assert not r['files_were_truncated'];return {x['file_name']:x for x in r['files']}

def integrate(u,y,endpoint):
 if mode=='first':
  return sum((b-a)*(x+v)/2 for a,b,x,v in zip(u,u[1:],y,y[1:]))+((1-u[-1])*y[-1]/2 if endpoint else 0)
 # independent nodal quadrature: endpoints and internal weights.
 w=[(u[1]-u[0])/2]+[(u[j+1]-u[j-1])/2 for j in range(1,len(u)-1)]+[(u[-1]-u[-2])/2]
 if endpoint:w[-1]+=(1-u[-1])/2
 return sum(a*b for a,b in zip(w,y))

def moment(u,n,f,t,endpoint):
 D=integrate(u,n,endpoint);F=[integrate(u,[w[j] for w in f],endpoint) for j in range(3)];T=[[integrate(u,[w[j][k] for w in t],endpoint) for k in range(3)] for j in range(3)]
 assert D>0
 V=[a/D for a in F];P=[[T[j][k]-K*F[j]*F[k]/D for k in range(3)] for j in range(3)]
 return D,F,T,V,P

def trace(P):return sum(P[j][j] for j in range(3))
def anis(P,b):return (3*sum(P[j][k]*b[j]*b[k] for j in range(3) for k in range(3))/sum(v*v for v in b)-trace(P))/2

def psd(P):
 # Integral arrays have finite recorded precision. Symmetrize if necessary,
 # preserve residuals; exact PSD diagnostic on the symmetric part only.
 a=[[ (P[i][j]+P[j][i])/2 for j in range(3)] for i in range(3)];A,B,C=a[0][0],a[1][1],a[2][2];u,v,w=a[0][1],a[0][2],a[1][2]
 return min(A,B,C,A*B-u*u,A*C-v*v,B*C-w*w,A*B*C+2*u*v*w-A*w*w-B*v*v-C*u*u)>=0

def sign(x):return (x>0)-(x<0)
meta=None
for f,p in sorted(pins.items()):
 out=OUT/(f+'.json');rows=[r for r in prior if r['file']==f and 'Bmean' in r and r['Bmag']>=1 and r['coherence']>=.95]
 # Include precisely the original directional gate, avoiding re-selection on endpoint sign.
 expected=[r for r in prior if r['file']==f and 'Bmean' in r and r['Bmag']>=1 and r['coherence']>=.95];assert rows==expected
 if out.exists():continue
 if not rows:continue
 with TemporaryDirectory(prefix='mms54-aux-') as name:
  d=Path(name);mf,_=download(p,d);afn=f.replace('dis-moms','dis-momsaux');pin=manifest.get(afn)
  if pin is None:
   assert mode=='first'
   if meta is None:meta=metadata()
   pin=meta.get(afn)
   if pin is None:
    # Absence is an explicit availability gate, not a version substitution.
    print('NO SAME VERSION AUX',i,afn,len(rows),flush=True);continue
  af,pin2=download(pin,d)
  if afn in manifest:assert manifest[afn]==pin2
  else:manifest[afn]=pin2;manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
  m,a=CDF(mf),CDF(af);assert np.array_equal(m.varget('Epoch'),a.varget('Epoch')) and a.varget('Epoch_plus_var')==m.varget('Epoch_plus_var')==4.5
  indices=[r['row'] for r in rows];i0,i1=min(indices),max(indices);P=probe+'_dis_'
  def get(c,k):return np.asarray(c.varget(P+k+'_fast',startrec=i0,endrec=i1))
  common=['errorflags','energy','numberdensity','densityextrapolation_high','bulkv_dbcs','bulkv_gse','prestensor_dbcs','prestensor_gse','temppara','tempperp'];cc={k:get(m,k) for k in common};assert all(np.array_equal(cc[k],get(a,k)) for k in common)
  U,N,F,T,B,X,Pot=[get(a,k) for k in ('ugrid_int','numberdensity_int','numberflux_int_dbcs','prestensor_int_dbcs','bhat_dbcs','gse_xform','scpot_mean')]
  outrows=[]
  for rr in rows:
   j=rr['row'];k=j-i0;old=coh[(f,j)];u=U[k];ok=(u>0)&(u<1);ug=[q(v) for v in u[ok]];den=[q(v) for v in N[k,ok]];fl=[[q(v) for v in x] for x in F[k,ok]];tt=[[[q(v) for v in x] for x in y] for y in T[k,ok]]
   assert len(ug)>=2 and all(a<b for a,b in zip(ug,ug[1:])) and min(den)>=0
   full=moment(ug,den,fl,tt,True);ret=moment(ug,den,fl,tt,False);n,fv,tv,v,pf=full;nr,fr,tr,vr,pr=ret;h=n-nr;assert h==(1-ug[-1])*den[-1]/2 and h>=0
   bh=[q(v) for v in B[k]];Omat=X[k].T.astype(float);p0=cc['prestensor_dbcs'][k].astype(float);g0=cc['prestensor_gse'][k].astype(float);v0=cc['bulkv_dbcs'][k].astype(float);vg=cc['bulkv_gse'][k].astype(float)
   err=float(np.linalg.norm(np.array(pf,dtype=float)-p0)/np.linalg.norm(p0));terr=float(np.linalg.norm(Omat@p0@Omat.T-g0)/np.linalg.norm(g0));verr=float(np.linalg.norm(Omat@v0-vg));z=Omat.T@np.asarray(rr['Bmean']);angle=float(np.rad2deg(np.arccos(np.clip(np.dot(np.array(bh,dtype=float),z)/(np.linalg.norm(np.array(bh,dtype=float))*np.linalg.norm(z)),-1,1))))
   # Mean direction using exact rounded rotation entries, not a second fit.
   zg=[sum(q(Omat[a,b])*q(rr['Bmean'][a]) for a in range(3)) for b in range(3)]
   af,ar=anis(pf,bh),anis(pr,bh);ag,rg=anis(pf,zg),anis(pr,zg)
   tail=None
   if h>0:
    tf=[[tv[a][b]-tr[a][b] for b in range(3)] for a in range(3)];ff=[fv[a]-fr[a] for a in range(3)];tailp=[[tf[a][b]-K*ff[a]*ff[b]/h for b in range(3)] for a in range(3)]
    vr2=trace(tf)/(K*h);grid=Q(100)*ug[-1]/(1-ug[-1]);eg=vr2*MP*10**6/(2*QE);oldspeed2=q(old['bounds']['good']['speed'])**2
    tail=dict(energy_from_moment_eV=float(eg),energy_from_grid_eV=float(grid),energy_rel_grid=float((eg-grid)/grid),speed2_ratio_old=float(vr2/oldspeed2),retained_ball_slack=float((K*nr*vr2-trace(tr))/(K*nr*vr2)),endpoint_PSD=psd(tailp))
   outrows.append(dict(row=j,full_signed_anis=str(af),retained_signed_anis=str(ar),mean_full_signed_anis=str(ag),mean_retained_signed_anis=str(rg),full_pressure_exact=[[str(x) for x in y] for y in pf],retained_pressure_exact=[[str(x) for x in y] for y in pr],official_rotation=Omat.tolist(),official_bhat=B[k].astype(float).tolist(),potential=float(Pot[k]),prior_potential=old['potential'],density_ratio=float(n/q(cc['numberdensity'][k])),density_endpoint_error=float(h-q(cc['densityextrapolation_high'][k])),velocity_error=float(np.linalg.norm(np.asarray(v,dtype=float)-v0)),pressure_relative_error=err,transform_relative_error=terr,velocity_transform_error=verr,field_angle=angle,full_PSD=psd(pf),retained_PSD=psd(pr),tail=tail))
  out.write_text(json.dumps(outrows,indent=2,allow_nan=False)+'\n');print('AUX',mode,i,f,len(outrows),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
