"""Sparsity of extremal forcing: exact checks of Proposition 7.13 (support <= rank(Delta L)+1) and of its sharpness.
Self-contained; rational arithmetic; writes data/sparsity_checks.csv."""
import random, csv, itertools
from pathlib import Path
from fractions import Fraction as Fr
def elim(M):
    n=len(M)
    for c in range(n):
        p=next(r for r in range(c,n) if M[r][c]!=0); M[c],M[p]=M[p],M[c]; q=M[c][c]; M[c]=[x/q for x in M[c]]
        for r in range(n):
            if r!=c and M[r][c]!=0: t=M[r][c]; M[r]=[x-t*y for x,y in zip(M[r],M[c])]
    return M
def lap(n,W,h=None):
    M=[[Fr(0)]*n for _ in range(n)]
    for i in range(n): M[i][i]+=(h[i] if h else 0)
    for (i,j),w in W.items(): M[i][i]+=w;M[j][j]+=w;M[i][j]-=w;M[j][i]-=w
    return M
def solve(M,b): return [r[-1] for r in elim([list(r)+[x] for r,x in zip(M,b)])]
def mv(M,x): return [sum(a*b for a,b in zip(r,x) if a) for r in M]
def rank(n,F):                                   # n minus number of components
    p=list(range(n))
    def f(x):
        while p[x]!=x: x=p[x]
        return x
    r=0
    for i,j in F:
        a,b=f(i),f(j)
        if a!=b: p[a]=b; r+=1
    return r
def allC(A,z):
    """Brute force: best value over T=1 on C, AT=0 off C, for every nonempty C; returns value and all optimal C."""
    n=len(A); c=mv(A,z); best=Fr(-1); arg=[]
    for m in range(1,2**n):
        C=[m>>i&1 for i in range(n)]; T=solve([[Fr(int(i==j)) for j in range(n)] if C[i] else A[i] for i in range(n)],[Fr(C[i]) for i in range(n)])
        v=sum(a*b for a,b in zip(c,T))
        if v>best: best=v;arg=[C]
        elif v==best: arg.append(C)
    return best,arg
if __name__=='__main__':
    rng=random.Random(7); out=[]; bad=0; tight=0; cyc=0
    for it in range(400):
        n=rng.randint(3,6); P=list(itertools.combinations(range(n),2)); w=lambda:Fr(10)**rng.randint(-2,2)*rng.randint(1,9)
        E={p:w() for p in P if rng.random()<.45}; F={p:w() for p in rng.sample(P,rng.randint(1,min(7,len(P))))}; h=[w() for _ in range(n)]
        A=lap(n,E,h); Ap=lap(n,E,h)
        for (i,j),x in F.items(): Ap[i][i]+=x;Ap[j][j]+=x;Ap[i][j]-=x;Ap[j][i]-=x
        r=rank(n,F); m=len(F); cyc+=r<m
        for k in range(n):
            z=solve(Ap,[Fr(int(i==k)) for i in range(n)]); c=mv(A,z); D=[i for i in range(n) if c[i]>0]; v,arg=allC(A,z); s=min(sum(C) for C in arg)
            ok= k in D and len(D)<=r+1 and any(all(i in D for i in range(n) if C[i]) for C in arg) and s<=r+1
            # sweeping: any admissible T can be replaced by one forced on D only without loss
            q=[Fr(rng.randint(0,9)) for _ in range(n)]; T=solve(A,q); S=solve([[Fr(int(i==j)) for j in range(n)] if i in D else A[i] for i in range(n)],[T[i] if i in D else Fr(0) for i in range(n)])
            ok&= all(a<=b for a,b in zip(S,T)) and min(mv(A,S))>=0 and sum(a*b for a,b in zip(c,S))>=sum(a*b for a,b in zip(c,T))
            bad+=not ok; tight+= s==r+1
            out.append(dict(test='random',n=n,m=m,r=r,k=k,gamma_k=float(v),min_support=s,bound=r+1,ok=ok))
    print('random: observation problems',len(out),'failures',bad,'bound attained',tight,'networks with r<m',cyc)
    # sharpness: k - j original; added graph connected on {j, i_1..i_r}
    for r in range(1,6):
        for kind in ('star','path','complete'):
            n=r+2; V=list(range(1,n)); F={'star':[(1,v) for v in V[1:]],'path':list(zip(V,V[1:])),'complete':list(itertools.combinations(V,2))}[kind]; F={e:Fr(1) for e in F}; E={(0,1):Fr(1)}; h=[Fr(1)]*n
            A=lap(n,E,h); Ap=lap(n,{**E,**F},h); res=[]
            for k in range(n): z=solve(Ap,[Fr(int(i==k)) for i in range(n)]); res.append(allC(A,z))
            g=max(v for v,_ in res); opt=[(k,C) for k,(v,a) in enumerate(res) if v==g for C in a]; ok=len(opt)==1 and opt[0][0]==0 and sum(opt[0][1])==r+1 and g>1
            print(kind,'r',r,'m',len(F),'Gamma',g,float(g),'optimal supports',[(k,sum(C)) for k,C in opt],ok)
            out.append(dict(test='sharp '+kind,n=n,m=len(F),r=r,k=opt[0][0],gamma_k=float(g),min_support=sum(opt[0][1]),bound=r+1,ok=ok))
    with open(Path(__file__).resolve().parent/'data'/'sparsity_checks.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
