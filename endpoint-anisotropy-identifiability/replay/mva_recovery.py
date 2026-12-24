"""Reproduce the two June 17 fits and test the fixed window contrast on May 28."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import sys
import numpy as np
from cdflib import CDF, cdfepoch

ROOT="https://lasp.colorado.edu/mms/sdc/public/files/api/v1/"
HERE=Path(__file__).resolve().parent
DATA=HERE/'recovery-cdf'
MAN=HERE/'mva-recovery-files.json'
TIMES={'june':'2017-06-17T20:24:07.500','may':'2017-05-28T03:58:45'}
# Independent test before inspecting magnetic data: same +/-2.5 and +/-30 s windows
# around published ion-flow marker; fixed GSE X mask within +/-4 s. No threshold inference.
WINDOWS={'june':[(-2.5,2.5),(-37.5,22.5)],'may':[(-2.5,2.5),(-30,30)]}
PROBES=[f'mms{i}' for i in range(1,5)]

def fetch(pair):
    event,p=pair
    center=datetime.fromisoformat(TIMES[event]); day=center.date()
    q=dict(start_date=str(day),end_date=str(day+timedelta(days=1)),sc_id=p,
           instrument_id='fgm',data_rate_mode='brst',data_level='l2')
    with urlopen(ROOT+'file_info/science?'+urlencode(q),timeout=30) as r:
        rows=json.load(r)['files']
    if event=='june':
        names={f'{p}_fgm_brst_l2_20170617202223_v5.92.0.cdf'}
        rows=[r for r in rows if r['file_name'] in names]
        assert len(rows)==1
    else:
        def t(r):return datetime.fromisoformat(r['timetag'])
        earlier=[r for r in rows if center-timedelta(minutes=6)<=t(r)<=center-timedelta(seconds=35)]
        later=[r for r in rows if center-timedelta(seconds=35)<t(r)<=center+timedelta(seconds=35)]
        rows=([max(earlier,key=t)] if earlier else [])+sorted(later,key=t)
    out=[]
    for row in rows:
        path=DATA/row['file_name']
        with urlopen(ROOT+'download/science?'+urlencode({'file':path.name}),timeout=45) as r:
            assert 0<row['file_size']<20_000_000
            blob=r.read(row['file_size']+1)
        assert len(blob)==row['file_size']
        path.write_bytes(blob)
        out.append(dict(row,sha256=sha256(blob).hexdigest()))
    return event,p,out

def read(rows,p,event,frame):
    T=[];B=[]
    for x in rows:
        path=DATA/x['file_name']
        assert sha256(path.read_bytes()).hexdigest()==x['sha256']
        c=CDF(path,validate=True)
        a=cdfepoch.to_datetime(c.varget('Epoch'))
        t=(a-np.datetime64(TIMES[event],'ns')).astype('int64')*1e-9
        key=f'{p}_fgm_b_{frame}_brst_l2'
        assert c.varattsget(key)['UNITS']=='nT'
        b=c.varget(key)[:,:3].astype(float)
        v=(abs(t)<=40)&(c.varget(f'{p}_fgm_flag_brst_l2')==0)&(np.max(abs(b),axis=1)<20000)
        T.extend(t[v]);B.extend(b[v])
    t,k=np.unique(T,return_index=True)
    return t,np.asarray(B).reshape(-1,3)[k]

def frame(t,b,l,h):
    s=t[(l<=t)&(t<=h)]
    if not (len(s)>2 and s[0]-l<=.016 and h-s[-1]<=.016 and max(np.diff(s))<=.016):
        return None
    d,v=np.linalg.eigh(np.cov(b[(l<=t)&(t<=h)].T))
    return v[:,0],d[1]/d[0]

def unit(v):
    v=np.array(v)
    return v/np.linalg.norm(v)

def angle(a,b):return np.degrees(np.arccos(np.clip(abs(a@b),0,1)))

def main():
    np.set_printoptions(precision=7)
    man=json.loads(MAN.read_text())
    for event in TIMES:
        for p in PROBES:
            coord='gsm' if event=='june' else 'gse'
            t,b=read(man[event][p],p,event,coord)
            pair=[frame(t,b,*w) for w in WINDOWS[event]]
            print(event,p,TIMES[event],'frames',coord,'available samples',len(t))
            if any(x is None for x in pair):
                print('coverage abstention',[x is not None for x in pair]); continue
            n5,n60=[x[0] for x in pair]
            if n5@n60<0:n5=-n5
            print('acute normal separation',angle(n5,n60),'eigengaps',[round(x[1],5) for x in pair])
            if event=='june' and p=='mms1':
                print('published Farrugia normal discrepancy',angle(n5,unit([-.242,.938,.245])))
            if event=='june' and p=='mms2':
                g,c=read(man[event][p],p,event,'gse')
                ng,r=frame(g,c,*WINDOWS[event][1])
                print('published Lu normal discrepancy',angle(ng,unit([-.3076,.9506,-.0408])))
            if event=='may':
                pick=(abs(t)<=4)&(abs(b[:,0])<3)
                f=np.flatnonzero(pick)
                print('fixed X mask',len(f),
                      'times', t[f[[0,-1]]] if len(f) else [],'segments',
                      1+np.sum(np.diff(f)>1) if len(f) else 0)
                if len(f):
                    print('abs(mean BN)',abs(np.mean(b[pick],axis=0)@n5),abs(np.mean(b[pick],axis=0)@n60))
                print('geometry diagnostic only; not a pre-onset threshold comparison')

if __name__=='__main__':
    if '--fetch' in sys.argv:
        DATA.mkdir(exist_ok=True)
        with ThreadPoolExecutor(4) as ex:
            results=list(ex.map(fetch,[(event,p) for event in TIMES for p in PROBES]))
        man={}
        for event,p,rows in results:man.setdefault(event,{})[p]=rows
        MAN.write_text(json.dumps(man,indent=2)+'\n')
    main()
