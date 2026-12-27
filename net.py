"""Python interface to core.c, plus two independent reference solvers."""
import ctypes as ct, numpy as np, math
from fractions import Fraction as Fr
from pathlib import Path
_so=Path(__file__).with_name('core.so')
if not _so.exists():
    import subprocess; subprocess.run(['gcc','-O3','-march=native','-shared','-fPIC','-o',str(_so),str(_so.with_suffix('.c')),'-lm'],check=True)
_l=ct.CDLL(str(Path(__file__).with_name('core.so')))
dp=np.ctypeslib.ndpointer(np.float64,flags='C'); ip=np.ctypeslib.ndpointer(np.int32,flags='C'); bp=np.ctypeslib.ndpointer(np.uint8,flags='C')
_l.gamma_all.restype=ct.c_double; _l.gamma_all.argtypes=[ct.c_int,dp,dp,dp,dp,ip]
_l.obstacle.restype=ct.c_double; _l.obstacle.argtypes=[ct.c_int,dp,dp,dp,dp,ip]
_l.search.restype=ct.c_double; _l.search.argtypes=[ct.c_int,ct.c_int,ip,ct.c_int,ip,ct.c_double,ct.c_int,ct.c_int,ct.c_double,ct.c_uint64,dp,ct.c_void_p]
_l.tau.argtypes=[ct.c_int,bp,bp,ct.c_int,ct.c_long,ct.POINTER(ct.c_int)]
_l.orbits.restype=ct.c_long; _l.orbits.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
def mat(n,W):
    K=np.zeros((n,n))
    for (i,j),w in W.items(): K[i,j]=K[j,i]=float(w)
    return K
def gamma(h,E,F):
    """dict: gamma, k, green, entropy, contact"""
    n=len(h); o=np.zeros(4); C=np.zeros(n,np.int32)
    E=E if isinstance(E,np.ndarray) else mat(n,E); F=F if isinstance(F,np.ndarray) else mat(n,F)
    _l.gamma_all(n,np.array(h,float),E,F,o,C)
    return dict(gamma=o[0],k=int(o[1]),green=o[2],entropy=o[3],contact=C)
def obstacle(h,K,z):
    n=len(h); w=np.zeros(n); C=np.zeros(n,np.int32); return _l.obstacle(n,h,K,z,w,C),w,C
def search(n,e,f,kappa=0,restarts=8,evals=20000,range_=20.,seed=1,x0=None):
    xb=np.zeros(600); g=_l.search(n,len(e),np.array(e,np.int32).reshape(-1),len(f),np.array(f,np.int32).reshape(-1),kappa,restarts,evals,range_,seed,xb,None if x0 is None else np.ascontiguousarray(x0,dtype=float).ctypes.data)
    return g,xb[:len(e)+len(f)+(n if kappa>0 else 0)].copy()
def tau(n,E,F,limit=10**7):
    m=len(F); b=min(m,(n-1)//2); A=np.zeros((n,n),np.uint8); B=A.copy()
    for i,j in E: A[i,j]=A[j,i]=1
    for i,j in F: B[i,j]=B[j,i]=1
    ex=ct.c_int(); t=_l.tau(n,A,B,b,limit,ct.byref(ex)); return t,bool(ex.value)
def orbits(n,q):
    N=_l.orbits(n,q,None,None); r=np.zeros(N,np.int64); s=r.copy(); _l.orbits(n,q,r.ctypes.data,s.ctypes.data); return r,s
def pairs(n): return [(i,j) for i in range(n) for j in range(i+1,n)]
# ---------- reference 1: HiGHS on the primal linear programme
def highs(h,E,F):
    from scipy.optimize import linprog
    n=len(h); KE,KF=mat(n,E),mat(n,F); A=np.diag(np.array(h,float)+KE.sum(1))-KE; P=np.linalg.solve(A+np.diag(KF.sum(1))-KF,A); b=0
    for k in range(n):
        r=linprog(-P[k],A_ub=-A/np.diag(A)[:,None],b_ub=np.zeros(n),bounds=[(0,1)]*n,method='highs',options=dict(primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10)); assert r.status==0,r.message; b=max(b,-r.fun)
    return b
# ---------- reference 2: exact optimality certificate in rational arithmetic
def _solve(M,b):
    n=len(M); W=[r[:]+[x] for r,x in zip(M,b)]
    for c in range(n):
        p=next(r for r in range(c,n) if W[r][c]!=0); W[c],W[p]=W[p],W[c]; q=W[c][c]; W[c]=[x/q for x in W[c]]
        for r in range(n):
            if r!=c and W[r][c]!=0: f=W[r][c]; W[r]=[x-f*y for x,y in zip(W[r],W[c])]
    return [r[-1] for r in W]
def certify(h,E,F,k,contact):
    """Exact Gamma_k if primal T and dual w built from the contact set are feasible with equal values; else None."""
    n=len(h); A=[[Fr(0)]*n for _ in range(n)]
    for i in range(n): A[i][i]+=Fr(h[i])
    Ap=None
    def add(M,W):
        for (i,j),w in W.items(): w=Fr(w); M[i][i]+=w;M[j][j]+=w;M[i][j]-=w;M[j][i]-=w
    add(A,E); Ap=[r[:] for r in A]; add(Ap,F); z=_solve(Ap,[Fr(int(i==k)) for i in range(n)])
    I=lambda i:[Fr(int(i==j)) for j in range(n)]
    M=[I(i) if contact[i] else A[i] for i in range(n)]
    T=_solve(M,[Fr(int(contact[i]!=0)) for i in range(n)]); w=_solve(M,[z[i] if contact[i] else Fr(0) for i in range(n)])
    mv=lambda x:[sum(a*b for a,b in zip(r,x) if a) for r in A]; q=mv(T); y=mv(w)
    ok=min(q)>=0 and max(T)<=1 and min(T)>=0 and all(a>=b for a,b in zip(w,z)) and min(y)>=0
    p=sum(a*b for a,b in zip(z,q)); d=sum(Fr(a)*b for a,b in zip(h,w)); return p if ok and p==d else None

def contact_exact(h,E,F,k):
    """Contact set of vertex k found by the same active-set iteration in rational arithmetic."""
    n=len(h); A=[[Fr(0)]*n for _ in range(n)]
    for i in range(n): A[i][i]+=Fr(h[i])
    def add(M,W):
        for (i,j),w in W.items(): w=Fr(w); M[i][i]+=w;M[j][j]+=w;M[i][j]-=w;M[j][i]-=w
    add(A,E); Ap=[r[:] for r in A]; add(Ap,F); z=_solve(Ap,[Fr(int(i==k)) for i in range(n)]); C=[1]*n; w=z[:]
    while True:
        out=[i for i in range(n) if C[i] and sum(a*b for a,b in zip(A[i],w))<0]
        if not out: return C
        for i in out: C[i]=0
        w=_solve([[Fr(int(i==j)) for j in range(n)] if C[i] else A[i] for i in range(n)],[z[i] if C[i] else Fr(0) for i in range(n)])
