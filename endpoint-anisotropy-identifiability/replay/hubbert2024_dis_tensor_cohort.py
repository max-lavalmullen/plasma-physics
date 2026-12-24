"""Fixed cohort of all earlier eligible center spins, both MMS2/MMS3.
Moment-only analytic algorithm-endpoint bounds; no physical missing pressure.
Files hash checked; exact EDP name from moments metadata; no gate relaxation.
"""
import json,hashlib,sys,shutil,time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.parse import urlencode
from datetime import date,timedelta
from collections import defaultdict,Counter
import numpy as np
from scipy.constants import elementary_charge as QE,proton_mass as MP
from cdflib import CDF,cdfepoch
from mva_recovery import ROOT
from hubbert2024_dis_tensor_tail import tensor_bounds
R=Path('.recovery46');mode=sys.argv[1];assert mode in ('first','independent')
stage=R/('cohort-'+mode);stage.mkdir(exist_ok=True)
spinpaths=[Path('.recovery36/hubbert-completion-spins.json'),Path('.recovery44/new-strict-spins.json')]
spins=defaultdict(list)
for f in spinpaths:
 for r in json.load(open(f)):
    if r['window']=='center':spins[r['event'],r['probe']].append(r)
assert sum(map(len,spins.values()))==1974 and len(spins)==63
# Freeze known source file identities and group by UTC day & spacecraft.
groups=defaultdict(list);missing=[]
for (e,probe),S in sorted(spins.items()):
    m=[p for p in json.load(open(e+'-pressure-fpi-files.json')) if p.get('file_name','').startswith(probe+'_') and '_dis-moms_' in p['file_name']]
    if len(m)!=1:missing.append(dict(event=e,probe=probe,spins=len(S),reason='no unique previously pinned DIS file'));continue
    p,=m;assert 'sha256' in p
    groups[probe,S[0]['day']].append(dict(event=e,probe=probe,pin=p,spins=S))
inp=dict(spin_sources=[dict(path=str(p),sha=hashlib.sha256(p.read_bytes()).hexdigest()) for p in spinpaths],groups=[dict(probe=k[0],day=k[1],events=[dict(event=z['event'],pin=z['pin'],n_spins=len(z['spins'])) for z in v]) for k,v in sorted(groups.items())],missing=missing)
target=R/'cohort-inputs.json'
if target.exists():assert json.load(open(target))==inp
else:target.write_text(json.dumps(inp,indent=2)+'\n')

def fetch(p,d,pinned=True):
    n=p['file_name'];f=d/n;url=ROOT+'download/science?'+urlencode({'file':n})
    if f.exists():
        h=hashlib.sha256(f.read_bytes()).hexdigest();assert f.stat().st_size==p['file_size'] and (not pinned or h==p['sha256']);return f,h
    assert shutil.disk_usage(d).free>p['file_size']+2050*2**20,('tmp floor',n)
    for it in range(3):
        try:
            h=hashlib.sha256();size=0
            with urlopen(url,timeout=120) as a,f.open('wb') as b:
                while q:=a.read(1024*1024):h.update(q);size+=len(q);assert size<=p['file_size'];b.write(q)
            assert size==p['file_size']
            if pinned:assert h.hexdigest()==p['sha256']
            return f,h.hexdigest()
        except (OSError,TimeoutError) as err:
            if it==2:raise
            f.unlink(missing_ok=True);time.sleep(2+it)
    raise AssertionError

def edp_metadata(name):
    probe=name.split('_')[0];ds=name.split('_')[5][:8];day=date(int(ds[:4]),int(ds[4:6]),int(ds[6:]))
    q=dict(start_date=str(day),end_date=str(day+timedelta(days=1)),sc_id=probe,instrument_id='edp',data_rate_mode='fast',data_level='l2',descriptor='scpot')
    data=json.load(urlopen(ROOT+'file_info/science?'+urlencode(q),timeout=45));assert not data['files_were_truncated']
    p,=[p for p in data['files'] if p['file_name']==name];return p

def readmom(c,probe):
    pre=probe+'_dis_';defv=lambda k:c.varget(pre+k+'_fast').astype(float)
    t0=c.varget('Epoch');assert np.all(np.diff(t0)>0)
    t=cdfepoch.to_datetime(t0).astype('datetime64[ns]').astype('int64')
    assert c.varget('Epoch_plus_var')==4.5 and c.varget('Epoch_minus_var')==0
    lo=t.copy();hi=t+4500000000;lo[1:]=np.maximum(lo[1:],hi[:-1]);assert (lo<hi).all()
    ok=defv('errorflags')==0
    for k in ('numberdensity','temppara','tempperp'):
        X=defv(k);at=c.varattsget(pre+k+'_fast');ok &= np.isfinite(X)&(X>0)&(X!=at['FILLVAL'])&(X<=at['VALIDMAX'])
    k='prestensor_gse';T=defv(k);at=c.varattsget(pre+k+'_fast');diag=np.diagonal(T,axis1=1,axis2=2);fp=diag.mean(axis=1)
    ok &= (np.isfinite(T)&(T!=at['FILLVAL'])&(T>=at['VALIDMIN'])&(T<=at['VALIDMAX'])).all(axis=(1,2))&(diag>0).all(axis=1)&(np.max(abs(T-T.transpose(0,2,1)),axis=(1,2))<1e-6)
    return dict(t0=t0,lo=lo,hi=hi,ok=ok,fp=fp,n=defv('numberdensity'),h=defv('densityextrapolation_high'),l=defv('densityextrapolation_low'),V=defv('bulkv_gse'),T=T,energy=defv('energy'),flags=defv('errorflags'),bg=defv('pres_bg'))

def rowbound(d,i,pt,pot,quality):
    t0=d['t0'][i];a,b=np.searchsorted(pt,[t0,t0+4500000000]);p=pot[a:b];q=quality[a:b];finite=np.isfinite(p)&(np.abs(p)<100);good=finite&(q>=2)&(q<=3)
    r=dict(row=int(i),flags=int(d['flags'][i]),n=float(d['n'][i]),high_n=float(d['h'][i]),p=float(d['fp'][i]),potential_count=int(len(p)),potential_good=int(good.sum()),potential_finite=int(finite.sum()))
    if len(p)<130 or good.sum()<.9*len(p):return r|dict(abstention='potential support')
    n,h,v=d['n'][i],d['h'][i],d['V'][i];T=d['T'][i];E=d['energy'][i]
    if not (np.isfinite(n) and np.isfinite(h) and 0<=h<n and np.isfinite(v).all() and np.max(np.abs(v))<1e5 and np.isfinite(E).all() and (np.diff(E)>0).all() and np.isfinite(T).all()):return r|dict(abstention='invalid moment values')
    if abs(d['l'][i])>1e-8:return r|dict(abstention='nonzero low extrapolation')
    nominal=E[(E>=10)&(E<=30000)]
    if not len(nominal):return r|dict(abstention='no nominal channels')
    rho=float(p[good].mean());allp=float(p[finite].mean());r.update(potential=rho,potential_all_finite=allp,top_nominal_eV=float(nominal[-1]),V=v.tolist())
    P=float(np.trace(T)/3)
    if P<=0:return r|dict(abstention='nonpositive pressure')
    result={}
    for tag,potv in [('good',rho),('all_finite',allp),('nominal',0.)]:
        Et=float(nominal[-1]+potv)
        if Et<=0:return r|dict(abstention='invalid corrected endpoint')
        speed=float(np.sqrt(2*QE*Et/MP)/1000)
        B=tensor_bounds(float(n),float(h),v,speed,T)
        result[tag]=B|dict(top_eV=Et,speed=speed)
    r['bounds']=result;r['pbg']=float(d['bg'][i]);return r

def cls(S,P):
    E,B=S['E'],S['B']
    if E is None or B is None:return 'unknown'
    return 'below' if E-.21*(B+P)<-1e-12*max(1,E,B+P) else 'unknown'
def group(probe,day,entries):
    name=probe+'-'+day;dest=stage/(name+'.json');pind=R/('edp-'+name+'.json')
    if dest.exists():
        a=json.load(open(dest));assert a['probe']==probe and a['day']==day;return a
    with TemporaryDirectory(prefix='mms46-cohort-') as name0:
        d=Path(name0);mom={};edps={}
        for ent in entries:
            p=ent['pin'];n=p['file_name']
            if n not in mom:
                f,h=fetch(p,d);c=CDF(f);g=c.globalattsget();data=readmom(c,probe)
                expected=[('Low_energy_extrapolation','Disabled'),('High_energy_extrapolation','Enabled'),('Energy_e0','100.00eV'),('Lower_energy_integration_limit','10.00eV'),('Upper_energy_integration_limit','30000.00eV'),('Spacecraft_potential_scaling_factor','1.0'),('Spacecraft_potential_offset','0.0')]
                mismatch=[(k,g.get(k)) for k,v in expected if g.get(k)!=[v]]
                ds=day.replace('-','');ep=[x for x in g.get('Spacecraft_potential_filenames',[''])[0].split() if '_'+ds in x]
                data['metadata_mismatch']=mismatch;data['edp_name']=ep[0] if len(ep)==1 else None
                mom[n]=data
        oldpins=json.load(open(pind)) if pind.exists() else {}
        newpins={}
        for en in sorted(set(mom[n]['edp_name'] for n in mom if mom[n]['edp_name'] and not mom[n]['metadata_mismatch'])):
            if mode=='independent':assert en in oldpins
            p=oldpins.get(en)
            if p is None:p=edp_metadata(en)
            f,h=fetch(p,d,pinned='sha256' in p);r=p|{'sha256':h,'url':ROOT+'download/science?'+urlencode({'file':en})}
            newpins[en]=r
            c=CDF(f);pre=probe+'_edp_';pt=c.varget(pre+'epoch_fast_l2');pot=c.varget(pre+'scpot_fast_l2').astype(float);quality=c.varget(pre+'quality_fast_l2');assert (np.diff(pt)>0).all() and len(pt)==len(pot)==len(quality)
            edps[en]=(pt,pot,quality)
        if pind.exists():assert oldpins==newpins
        else:pind.write_text(json.dumps(newpins,indent=2)+'\n')
        rows={};results=[]
        for ent in entries:
            e=ent['event'];n=ent['pin']['file_name'];data=mom[n];lo,hi,ok,fp=[data[k] for k in ('lo','hi','ok','fp')];tab=rows.setdefault(n,{})
            for S in ent['spins']:
                a,b=S['absolute_start_ns'],S['absolute_end_ns'];w=np.maximum(0,np.minimum(b,hi)-np.maximum(a,lo));idx=np.flatnonzero(ok&(w>0))
                prior=float(np.sum(w[idx]*fp[idx])/(b-a));diff=prior-S['partial']['dis']
                if abs(diff)>1e-9:
                    results.append(dict(event=e,probe=probe,spin=S['spin'],old=S['unrestricted_class'],abstention='prior partial mismatch',prior=prior,expected=S['partial']['dis'],diff=diff));continue
                if data['metadata_mismatch'] or data['edp_name'] not in edps:
                    for i in idx:tab.setdefault(int(i),dict(row=int(i),abstention='metadata or EDP unsupported'))
                else:
                    for i in idx:
                        if int(i) not in tab:tab[int(i)]=rowbound(data,int(i),*edps[data['edp_name']])
                low=high=tl=th=0.;unbounded=0.;ns=b-a
                for i in idx:
                    wt=w[i]/ns;P=fp[i];r=tab[int(i)]
                    if 'bounds' not in r:
                        high+=wt*P;th+=wt*P;unbounded+=wt*P;continue
                    B=r['bounds']['good'];low+=wt*max(0,P-B['scalar_hi']);high+=wt*max(0,P-B['scalar_lo'])
                    if B['tensor_valid']:tl+=wt*max(0,P-B['tensor_hi']);th+=wt*max(0,P-B['tensor_lo'])
                    else:tl+=wt*max(0,P-B['scalar_hi']);th+=wt*max(0,P-B['scalar_lo'])
                des=S['partial']['des'];assert cls(S,prior+des)==S['unrestricted_class'];assert low<=high+1e-7*max(1,prior) and tl<=th+1e-7*max(1,prior)
                results.append(dict(event=e,probe=probe,spin=S['spin'],old=S['unrestricted_class'],prior=prior,des=des,covered_rows=len(idx),unbounded_partial=unbounded,measured_interval=[low,high],tensor_interval=[tl,th],scalar_below_low=cls(S,low+des),scalar_below_high=cls(S,high+des),tensor_below_low=cls(S,tl+des),tensor_below_high=cls(S,th+des),no_des_tensor_low=cls(S,tl)))
        payload=dict(probe=probe,day=day,results=results,rows={k:[v for _,v in sorted(x.items())] for k,x in sorted(rows.items())})
        # independently fetch exact raw bytes next pass; no retention of raw.
        dest.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
        print(name,len(results),'rows',sum(map(len,rows.values())),'valid',sum('bounds' in r for x in rows.values() for r in x.values()),'prior_mismatch',sum('abstention' in r for r in results),'sha',hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
        return payload

if __name__=='__main__':
    todo=sorted(groups.items())
    if len(sys.argv)>2:todo=[(k,v) for k,v in todo if k[0]+'-'+k[1] in sys.argv[2:]]
    for (p,d),entries in todo:
        try:group(p,d,entries)
        except Exception as x:
            print('GROUP ERROR',p,d,type(x).__name__,str(x),flush=True)
            raise
    print('completed',len(list(stage.glob('*.json'))),'of',len(groups),'groups; missing',missing,flush=True)
