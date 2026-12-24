"""Frozen pilot and holdout on actual MMS DIS central pressure tensor and
same-window GSE FGM field: projected-relaxation interval for measured-only
pressure anisotropy after algorithmic endpoint removal. No onset inference."""
import json,sys,hashlib,time,shutil
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.parse import urlencode
from cdflib import CDF,cdfepoch
from mva_recovery import ROOT
from hubbert2024_dis_directional_tail import direction_bound
R=Path('.recovery47');mode=sys.argv[1];assert mode in ('first','independent')
out=R/mode;out.mkdir(exist_ok=True)
def fetch(p,d):
    f=d/p['file_name']
    if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==p['sha256'];return f
    assert shutil.disk_usage(d).free>p['file_size']+1920*2**20
    for it in range(3):
        try:
            h=hashlib.sha256();s=0
            with urlopen(ROOT+'download/science?'+urlencode({'file':f.name}),timeout=100) as a,f.open('wb') as b:
                while q:=a.read(1024*1024):h.update(q);s+=len(q);b.write(q);assert s<=p['file_size']
            assert s==p['file_size'] and h.hexdigest()==p['sha256'];return f
        except (OSError,TimeoutError):
            f.unlink(missing_ok=True)
            if it==2:raise
            time.sleep(2+it)
    raise AssertionError
def field_segment(t,B,ok,a,b):
    # Times represented as relative ns integers; independent trapezoid mean,
    # exact piecewise-linear squared field moment. Require coherent field.
    i=np.searchsorted(t,a,side='right')-1;j=np.searchsorted(t,b,side='left')
    if i<0 or j>=len(t) or j<=i or not ok[i:j+1].all() or np.max(np.diff(t[i:j+1]))>70000000:return None
    local=t[i:j+1]-a;grid=np.r_[0,local[(local>0)&(local<b-a)],b-a]
    z=np.stack([np.interp(grid,local,B[i:j+1,k]) for k in range(3)],axis=1)
    w=np.diff(grid)/(b-a);x,y=z[:-1],z[1:];mean=w@((x+y)/2);mag=np.linalg.norm(mean)
    mean2=float(w@(np.sum(x*x,axis=1)+np.sum(x*y,axis=1)+np.sum(y*y,axis=1))/3)
    assert mean2+1e-8>=mag*mag
    coherence=mag/np.sqrt(mean2) if mean2>0 else 0
    return mean,float(mag),float(coherence)
base=Path('.recovery46')
groups=json.load(open(base/'cohort-inputs.json'))['groups']
todo=[]
for g in groups:
    selected=[e for e in g['events'] if e['event'][-3:] in ['077','080','081','084']]
    if not selected:continue
    for e in selected:
        p,=[p for p in json.load(open(e['event']+'-pressure-fgm-files.json')) if p['file_name'].startswith(g['probe']+'_')]
        e['fgm_pin']=p
    todo.append(dict(probe=g['probe'],day=g['day'],events=selected))
pinfile=R/'pins.json'
if pinfile.exists():assert json.load(open(pinfile))==todo
else:pinfile.write_text(json.dumps(todo,indent=2)+'\n')
for g in todo:
    probe,day=g['probe'],g['day'];name=probe+'-'+day;dest=out/(name+'.json')
    if dest.exists():continue
    prior=json.load(open(base/('cohort-'+mode)/(name+'.json')))
    with TemporaryDirectory(prefix='mms47-direction-') as d0:
        d=Path(d0);fgmpins={e['fgm_pin']['file_name']:e['fgm_pin'] for e in g['events']};assert len(fgmpins)==1
        fp,=fgmpins.values();f=fetch(fp,d);c=CDF(f)
        t=cdfepoch.to_datetime(c.varget('Epoch')).astype('datetime64[ns]').astype('int64');assert (np.diff(t)>0).all()
        # Read only actual DIS event windows from the FGM daily file.
        rows=[]
        for e in g['events']:
            p=e['pin'];path=fetch(p,d);m=CDF(path);vs=lambda k:m.varget(probe+'_dis_'+k+'_fast').astype(float)
            tm=cdfepoch.to_datetime(m.varget('Epoch')).astype('datetime64[ns]').astype('int64')
            rawT=vs('prestensor_gse');rawV=vs('bulkv_gse');rawN=vs('numberdensity');rawH=vs('densityextrapolation_high')
            rr=prior['rows'][p['file_name']];inds=[z['row'] for z in rr]
            start=max(0,np.searchsorted(t,tm[min(inds)])-2);end=min(len(t)-1,np.searchsorted(t,tm[max(inds)]+4500000000)+2)
            local=t[start:end+1];B=c.varget(probe+'_fgm_b_gse_srvy_l2',startrec=int(start),endrec=int(end)).astype(float)
            qs=c.varget(probe+'_fgm_flag_srvy_l2',startrec=int(start),endrec=int(end));ok=(qs==0)&np.isfinite(B).all(axis=1)&(np.abs(B)<20000).all(axis=1)
            assert np.allclose(np.linalg.norm(B[ok,:3],axis=1),B[ok,3],atol=2e-5,rtol=2e-6)
            for z in rr:
                i=z['row'];a=int(tm[i]);b=a+4500000000;rec=dict(event=e['event'],probe=probe,file=p['file_name'],row=i,start_ns=a)
                if 'bounds' not in z:rows.append(rec|dict(abstention='prior FPI gate'));continue
                got=field_segment(local,B[:,:3],ok,a,b)
                if got is None:rows.append(rec|dict(abstention='FGM support'));continue
                mean,mag,coh=got;rec.update(Bmean=mean.tolist(),Bmag=mag,coherence=coh)
                # Predeclared strict gates, not fit to a desired anisotropy count.
                if mag<1 or coh<.95:rows.append(rec|dict(abstention='field magnitude/coherence'));continue
                P=rawT[i];V=rawV[i];n=float(rawN[i]);h=float(rawH[i]);assert n==z['n'] and h==z['high_n'] and np.array_equal(V,z['V']) and abs(np.trace(P)/3-z['p'])<1e-10
                bb=z['bounds']['good'];v=bb['speed']
                r=direction_bound(n,h,V,v,P,mean,[bb['tensor_lo'],bb['tensor_hi']])
                orig=r['old_anis'];lo,hi=r['remaining_anis'];tol=1e-9*max(1,np.trace(P))
                sign=lambda a:'parallel' if a>tol else 'perpendicular' if a<-tol else 'zero'
                state='parallel' if lo>tol else 'perpendicular' if hi<-tol else 'unresolved'
                assert state=='unresolved' or state==sign(orig) or (lo>tol and orig<0) or (hi<-tol and orig>0)
                rows.append(rec|r|dict(original_sign=sign(orig),remaining_sign=state,old_Pscalar=z['p'],removed_scalar_bounds=[bb['tensor_lo'],bb['tensor_hi']]))
            path.unlink()
        dest.write_text(json.dumps(dict(probe=probe,day=day,rows=rows),indent=2,allow_nan=False)+'\n')
        print(name,len(rows),'accepted',sum('remaining_sign' in z for z in rows),'sha',hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
print('COMPLETE',len(list(out.glob('*.json'))),'groups',flush=True)
