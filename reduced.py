"""Exact amplification by the reduced active-set method.
With G = A^{-1}, Z = A_+^{-1}, z = Z e_k: start from C = {k} + the vertices that receive net current
from the added edges under the potential z; solve G[C,C] y = z[C]; delete every index with y < 0; repeat.
At the end Gamma_k = sum(y).  At most m+1 solves per vertex k, none larger than m+1."""
import numpy as np
from fractions import Fraction as Fr
def matrices(h,E,F):
    n=len(h); A=np.diag(np.array(h,float))
    def add(M,W):
        for (i,j),w in W.items(): w=float(w); M[i,i]+=w; M[j,j]+=w; M[i,j]-=w; M[j,i]-=w
    add(A,E); B=A.copy(); add(B,F); return A,B
def gamma_reduced(h,E,F,detail=False):
    A,B=matrices(h,E,F); G=np.linalg.inv(A); Z=np.linalg.inv(B); best=(0,); fe=list(F.items())
    steps=[];sup=[]
    for k in range(len(h)):
        z=Z[:,k]; b={}; s=0
        for (i,j),w in fe: c=float(w)*(z[i]-z[j]); b[j]=b.get(j,0)+c; b[i]=b.get(i,0)-c
        C=np.array([k]+[v for v,x in b.items() if x>0 and v!=k])
        while True:
            y=np.linalg.solve(G[np.ix_(C,C)],z[C]); s+=1; keep=y>=-1e-13*np.abs(y).max()
            if keep.all(): break
            C=C[keep]
        steps.append(s); sup.append(int((y>1e-12*y.max()).sum()))
        if y.sum()>best[0]: best=(y.sum(),k,C)
    return (best[0],best[1],best[2],max(steps),max(sup)) if detail else best[0]
def gamma_exact(h,E,F):
    """The same method in rational arithmetic; returns Gamma, largest step count, largest support."""
    n=len(h); f=[Fr(x) for x in h]
    def inv(Ws):
        M=[[Fr(0)]*n+[Fr(int(i==j)) for j in range(n)] for i in range(n)]
        for i in range(n): M[i][i]+=f[i]
        for W in Ws:
            for (i,j),w in W.items(): w=Fr(w); M[i][i]+=w; M[j][j]+=w; M[i][j]-=w; M[j][i]-=w
        return [r[n:] for r in elim(M)]
    def elim(M):
        for c in range(len(M)):
            p=next(r for r in range(c,len(M)) if M[r][c]!=0); M[c],M[p]=M[p],M[c]; q=M[c][c]; M[c]=[x/q for x in M[c]]
            for r in range(len(M)):
                if r!=c and M[r][c]!=0: t=M[r][c]; M[r]=[x-t*y for x,y in zip(M[r],M[c])]
        return M
    G=inv([E]); Z=inv([E,F]); best=Fr(0); st=sp=0
    for k in range(n):
        s=0; b={}
        for (i,j),w in F.items(): c=Fr(w)*(Z[i][k]-Z[j][k]); b[j]=b.get(j,0)+c; b[i]=b.get(i,0)-c
        C=[k]+[v for v,x in b.items() if x>0 and v!=k]
        while True:
            y=[r[-1] for r in elim([[G[i][j] for j in C]+[Z[i][k]] for i in C])]; s+=1
            if min(y)>=0: break
            C=[c for c,v in zip(C,y) if v>=0]
        w=[sum(G[i][c]*v for c,v in zip(C,y)) for i in range(n)]; assert all(a>=Z[i][k] for i,a in enumerate(w))      # dual feasible
        st=max(st,s); sp=max(sp,sum(v>0 for v in y)); best=max(best,sum(y))
    return best,st,sp
