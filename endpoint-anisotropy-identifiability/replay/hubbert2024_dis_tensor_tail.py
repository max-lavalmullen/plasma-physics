"""Civilian MMS natural-space-plasma pressure bookkeeping.
Tensor-compatible high endpoint removal intervals: not a physical missing-tail
quantity. Positive shell quadrature and residual distribution assumed.
"""
import numpy as np
from scipy.constants import proton_mass as MP
from hubbert2024_dis_tail_bound import bounds
KM=MP*1e21 # nPa/(cm^-3*(km/s)^2)

def tensor_bounds(n,h,V,v,P):
    """Conservative closed-form tensor-conditioned interval.
    P must be full central pressure tensor, in nPa; V in km/s.
    The scalar-only interval is exact with no tensor constraint.
    Tensor interval is guaranteed but not necessarily sharp.
    """
    s=float(np.linalg.norm(V)); scalar_lo,scalar_hi=bounds(n,h,s,v)
    B=(P+P.T)/2/KM;eigs=np.linalg.eigvalsh(B)
    if eigs[0]<-1e-8*max(1.,eigs[-1]):return dict(scalar_lo=scalar_lo,scalar_hi=scalar_hi,tensor_valid=False)
    trace=float(np.trace(P)/3)
    if h==0:return dict(scalar_lo=0.,scalar_hi=0.,tensor_lo=0.,tensor_hi=0.,tensor_valid=True,lo_feasible=True,hi_feasible=True)
    m=n-h;alpha=n*h/m
    lam=float(max(0,eigs[-1]));rad=np.sqrt(lam/alpha)
    if s>0:
        q=V/s;parallel=max(0,float(q@B@q));parrad=np.sqrt(parallel/alpha)
        # Feasible u has u_parallel <= s + sqrt(B_parallel/alpha).
        top=min(v,s+parrad)
        dmin=max(0,n*s/h-top)
    else:dmin=0.
    lo=max(scalar_lo,(h*v*v-n*s*s+h*h/m*dmin*dmin)*KM/3)
    dmax=min(v+n*s/h,rad+m*s/h)
    hi=min(scalar_hi,trace,(h*v*v-n*s*s+h*h/m*dmax*dmax)*KM/3)
    # Check exact scalar-bound attaining means, constructive feasibility test.
    z=min(v,n*s/h)
    U=V/s*z if s else np.zeros(3)
    W=-V/s*v if s else np.array([v,0.,0.])
    def feasible(u):
        A=B-alpha*np.outer(u-V,u-V)
        tol=1e-8*max(1.,float(np.linalg.norm(B)),h*v*v)
        return bool(np.linalg.norm(u)<=v+1e-8*max(1.,v) and np.linalg.eigvalsh(A)[0]>=-tol and np.trace(A)>=h*max(0.,v*v-u@u)-tol)
    return dict(scalar_lo=scalar_lo,scalar_hi=scalar_hi,tensor_lo=lo,tensor_hi=hi,tensor_valid=bool(lo<=hi+1e-7*max(1.,trace)),lo_feasible=feasible(U),hi_feasible=feasible(W))

if __name__=='__main__':
    # Independent synthetic mixtures: use full covariance and shell component;
    # every generated actual shell/remnant satisfies the tensor feasibility.
    rng=np.random.default_rng(20261224);N=3000;improve_lo=improve_hi=0;worst=0
    for _ in range(N):
        m,h=10**rng.uniform(-1,1,2);n=m+h;v=10**rng.uniform(1,4)
        dirs=rng.normal(size=(8,3));dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        w=rng.dirichlet(np.ones(8));shell=v*dirs;u=w@shell
        f=rng.normal(size=(9,3))*10**rng.uniform(0,3)+rng.normal(size=3)*10**rng.uniform(0,3)
        w0=rng.dirichlet(np.ones(9));W=w0@f;V=(h*u+m*W)/n
        C0=KM*m*np.einsum('i,ij,ik->jk',w0,f-W,f-W)
        C=KM*(m*np.einsum('i,ij,ik->jk',w0,f-V,f-V)+h*np.einsum('i,ij,ik->jk',w,shell-V,shell-V))
        actual=np.trace(C-C0)/3
        a=tensor_bounds(n,h,V,v,C)
        assert a['tensor_valid'] and a['tensor_lo']-1e-8*max(1.,actual)<=actual<=a['tensor_hi']+1e-8*max(1.,actual),(a,actual)
        improve_lo+=a['tensor_lo']>a['scalar_lo']+1e-9*max(1.,actual)
        improve_hi+=a['tensor_hi']<min(a['scalar_hi'],np.trace(C)/3)-1e-9*max(1.,actual)
    print(N,'synthetic mixtures checked; strict lower improvement',improve_lo,'upper improvement beyond trace cap',improve_hi)
