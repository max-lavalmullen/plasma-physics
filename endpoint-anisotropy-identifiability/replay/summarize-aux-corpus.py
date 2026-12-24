"""Summarize only byte-identical fresh pinned aux/path/feasibility replays.
Statuses compared only when each prior model phase matches archived exact SHA.
Rows and same-day groups descriptive; no independence or prevalence assumptions."""
import json,pathlib,collections,numpy as np,hashlib
from fractions import Fraction as Q
R=pathlib.Path('.recovery54');T=pathlib.Path('.recovery49');g=json.load(open(T/'holdout-inputs.json'))['groups'];summary=json.load(open(T/'run50-compact-summary.json'))['group_counts'];s=lambda q:(Q(q)>0)-(Q(q)<0);C=collections.Counter();gcount={};tail=[];records=[];feas=[];shifts=[];mism=[];receipts={};details=[]
def load(p):return json.load(open(p))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def same_pair(kind,f):
 a=R/(kind+'-first')/(f+'.json');b=R/(kind+'-independent')/(f+'.json')
 if not(a.exists() and b.exists()):return None
 assert a.read_bytes()==b.read_bytes(),(kind,f)
 receipts[str(a)]=sha(a)
 return load(a)
for i in range(len(g)):
 p=g[i];nm=p['probe']+'-'+p['day']+'.json';files={z['pin']['file_name'] for z in p['events']};prior=T/'first'/nm
 if not prior.exists():continue
 model=load(prior)['rows'];expected={(v['file'],v['row']) for v in model if 'Bmean' in v and v['Bmag']>=1 and v['coherence']>=.95};mc=collections.Counter();status={};phase=['first','outer-first','refine-first','quadratic-first','shifted-first']
 mc['frozen_rows']=len(model);mc['directional_accepted']=len(expected)
 if all((T/x/nm).exists() and (T/x.replace('first','independent')/nm).exists() for x in phase):
  for x in phase:
   assert sha(T/x/nm)==sha(T/x.replace('first','independent')/nm)==summary[nm]['sha'][x],(nm,x)
  groups=[{(z['file'],z['row']):z for z in load(T/x/nm)['rows']} for x in phase]
  for k,z in groups[0].items():
   if k not in groups[1]:status[k]='gated';continue
   a=groups[1][k]
   if a['exact_both']:status[k]='both'
   elif a['status'] in ['parallel','perpendicular']:status[k]=a['status']
   elif k in groups[2] and groups[2][k].get('status') in ['parallel','perpendicular']:status[k]=groups[2][k]['status']
   elif k in groups[3] and groups[3][k].get('status') in ['parallel','perpendicular']:status[k]=groups[3][k]['status']
   elif k in groups[4] and groups[4][k].get('both_signs'):status[k]='both'
   else:status[k]='unresolved'
  assert collections.Counter(status.values())==summary[nm]['counts'],(nm,collections.Counter(status.values()),summary[nm]['counts'])
 for f in files:
  rows=same_pair('aux',f)
  if rows is None:continue
  pa={z['row']:z for z in (same_pair('path',f) or [])};fa={z['row']:z for z in (same_pair('feasible',f) or [])}
  for z in rows:
   records.append(z);k=(f,z['row']);assert k in expected;mc['aux']+=1;af,ar=s(z['full_signed_anis']),s(z['retained_signed_anis']);mf,mr=s(z['mean_full_signed_anis']),s(z['mean_retained_signed_anis']);flip=af!=ar;mc['official_flip']+=flip;mc['mean_flip']+=mf!=mr;mc['basis_pair_change']+=(af,ar)!=(mf,mr);mc['psd']+=z['full_PSD'] and z['retained_PSD'];row=dict(file=f,row=z['row'],official_signs=[af,ar],mean_signs=[mf,mr],model=status.get(k),group=nm)
   if z['tail']:tail.append(z['tail']);mc['tail']+=1;mc['tail_nonpsd']+=not z['tail']['endpoint_PSD']
   if k in status:
    st=status[k];mc['classified']+=1;mc['model_'+st]+=1
    if st in ['parallel','perpendicular']:
     sn=1 if st=='parallel' else -1;mc['forced_mean_match']+=mr==sn;mc['forced_official_match']+=ar==sn
     if mr!=sn or ar!=sn:mism.append((k,st,af,ar,mf,mr,z['field_angle']))
   if z['row'] in pa:
    p0=pa[z['row']];mc['path']+=1;mc['seg']+=p0['segments'];mc['path_flip' if flip else 'path_nonflip']+=1;row['path']=p0
    for a0 in ['0','1/100','1/50','1/20']:
     if all(p0['strict_segment_counts'][a][a0]==p0['segments'] for a in ['full','retained']):mc['path_'+a0+'_'+str(flip)]+=1
   if z['row'] in fa:
    p0=fa[z['row']];feas.append(p0);mc['feas_'+p0['status']]+=1;row['feasibility']=p0['status']
    if p0.get('shift_over_scalar',0)>0:shifts.append(p0['shift_over_scalar']);mc['repair']+=1;row['shift_over_scalar']=p0['shift_over_scalar']
    if 'official_outer' in p0:
     lo,hi=map(Q,p0['official_outer']);ml,mh=map(Q,p0['mean_outer']);mc['matched_outer_official_force']+=lo>0 or hi<0;mc['matched_outer_mean_force']+=ml>0 or mh<0
   details.append(row)
 C.update(mc);gcount[nm]=dict(mc)
quant=lambda ar:np.quantile(ar,[0,.01,.5,.95,.99,1]).tolist() if len(ar) else []
quantiles={k:quant([a[k] for a in records]) for k in ['pressure_relative_error','transform_relative_error','velocity_transform_error','velocity_error','density_ratio','density_endpoint_error','field_angle']};quantiles.update({k:quant([a[k] for a in tail]) for k in ['energy_from_moment_eV','energy_from_grid_eV','energy_rel_grid','speed2_ratio_old','retained_ball_slack']});quantiles['potential_delta']=quant([a['potential']-a['prior_potential'] for a in records]);quantiles['repair_shift']=quant(shifts)
out=dict(counts=dict(C),groups=gcount,mismatches=mism,quantiles=quantiles,receipts=receipts,details=details)
(R/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False,sort_keys=True)+'\n');print('TOTAL',C);print('mismatches',mism);print('max repair',max(shifts) if shifts else None);print('quantiles',quantiles)
