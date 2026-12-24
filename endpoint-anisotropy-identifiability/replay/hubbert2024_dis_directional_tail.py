"""Conservative directional moment bounds for the civilian MMS natural-space
plasma DIS algorithmic high endpoint. Exact in the projected interval relaxation;
not a physical tail or a full tensor directional extremum."""
import numpy as np
from scipy.constants import proton_mass as MP
KM=MP*1e21

def projected(n,h,A,v,B):
    """Density n, shell h, scalar bulk A, speed cap v, projected central B
    in density*velocity^2. Both shell and remainder projections in [-v,v].
    Exact removal extrema for the 1D relaxed moment problem."""
    if h==0:return 0.,0.
    m=n-h
    raw=B+n*A*A
    assert 0<h<n and v>0 and B>=0 and raw<=n*v*v+1e-8*max(1,raw)
    rad=np.sqrt(B*h*m/n)
    lo=max(-h*v,n*A-m*v,h*A-rad)
    hi=min(h*v,n*A+m*v,h*A+rad)
    assert lo<=hi+1e-8*max(1,abs(lo),abs(hi))
    if lo>hi:lo=hi=(lo+hi)/2
    # Raw shell second Q between max(p^2/h, raw-m*v^2)
    # and min(h*v^2, raw-(n*A-p)^2/m).
    def lower(p):
        return max(n/(h*m)*(p-h*A)**2, B-m*v*v+(n*A-p)**2/m)
    def upper(p):
        return min(B,h*v*v-n*A*A+(n*A-p)**2/m)
    cand=[lo,hi,np.clip(h*A,lo,hi),np.clip(n*A,lo,hi)]
    x=h*(raw-m*v*v)
    if x>=0:
        q=np.sqrt(x);cand.extend([np.clip(q,lo,hi),np.clip(-q,lo,hi)])
    lower0=min(map(lower,cand));upper0=max(upper(lo),upper(hi))
    assert lower0<=upper0+1e-7*max(1,B)
    return max(0.,lower0),min(B,max(lower0,upper0))

def direction_bound(n,h,V,v,P,e,total_remove):
    V=np.asarray(V);P=np.asarray(P);e=np.asarray(e);e=e/np.linalg.norm(e)
    bp=float(e@P@e);tr=float(np.trace(P));A=float(e@V)
    dl,dh=projected(n,h,A,v,bp/KM);dl*=KM;dh*=KM
    # Removal covariance is PSD: parallel <= total removal, perpendicular >= 0.
    # Its complement, remaining covariance, is also PSD.
    tl,th=np.asarray(total_remove)*3
    dl=max(dl,tl-(tr-bp),0)
    dh=min(dh,th,bp)
    assert dl<=dh+1e-9*max(1,tr)
    plo=max(0,bp-dh);phi=min(bp,bp-dl)
    trlo=max(0,tr-th);trhi=min(tr,tr-tl)
    # anisotropy in central pressure: A = P_parallel-P_perp = (3 Ppar-tr)/2.
    # Accounting for 0 <= Ppar <= tr gives additional linear constraints.
    vertices=[(x,y) for x in [plo,phi] for y in [trlo,trhi] if x<=y]
    vertices.extend((q,q) for q in [max(plo,trlo),min(phi,trhi)] if plo<=q<=phi and trlo<=q<=trhi)
    assert vertices
    alo=min((3*x-y)/2 for x,y in vertices);ahi=max((3*x-y)/2 for x,y in vertices)
    # This is conservative because directional and trace extrema may not coexist.
    return dict(Ppar=bp,Pperp=(tr-bp)/2,old_anis=(3*bp-tr)/2,projected_remove=[dl,dh],remaining_parallel=[plo,phi],remaining_trace=[trlo,trhi],remaining_anis=[alo,ahi])

if __name__=='__main__':
    # Independent random realizable moment mixtures: endpoint on sphere, residual inside ball.
    rng=np.random.default_rng(20261224);N=5000;changed=0;worst=0
    for _ in range(N):
        m,h=10**rng.uniform(-1,1,2);n=m+h;v=10**rng.uniform(1,4)
        dirs=rng.normal(size=(11,3));dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        w=rng.dirichlet(np.ones(6));w0=rng.dirichlet(np.ones(5))
        X=v*dirs[:6];Y=v*dirs[6:]*rng.uniform(0,1,(5,1))
        U=w@X;W=w0@Y;V=(h*U+m*W)/n
        P0=KM*m*np.einsum('i,ij,ik->jk',w0,Y-W,Y-W)
        P=KM*(m*np.einsum('i,ij,ik->jk',w0,Y-V,Y-V)+h*np.einsum('i,ij,ik->jk',w,X-V,X-V))
        e=rng.normal(size=3);e/=np.linalg.norm(e)
        from hubbert2024_dis_tensor_tail import tensor_bounds
        T=tensor_bounds(n,h,V,v,P);r=direction_bound(n,h,V,v,P,e,[T['tensor_lo'],T['tensor_hi']])
        actual=float(e@P0@e);anis=float((3*actual-np.trace(P0))/2);tol=1e-8*max(1,np.trace(P))
        assert r['remaining_parallel'][0]-tol<=actual<=r['remaining_parallel'][1]+tol
        assert r['remaining_anis'][0]-tol<=anis<=r['remaining_anis'][1]+tol
        # Independently enumerate feasible projected means and check formula conservative.
        A=float(e@V);B=float(e@P@e)/KM;R=B+n*A*A
        p=np.linspace(-h*v,h*v,2001);qlo=np.maximum(p*p/h,R-m*v*v);qhi=np.minimum(h*v*v,R-(n*A-p)**2/m)
        mask=qlo<=qhi;z=(n*A-p[mask])**2/m-n*A*A
        if mask.any():
            lo,hi=projected(n,h,A,v,B)
            assert lo<=min(qlo[mask]+z)+1e-7*max(1,B) and hi>=max(qhi[mask]+z)-1e-7*max(1,B)
        changed+=r['remaining_anis'][0]<=0<=r['remaining_anis'][1]
    print(N,'independent realizable mixtures and projected grids checked;',changed,'anisotropy intervals contain zero')
