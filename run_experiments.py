"""Main experiments. Usage: python run_experiments.py [stage letters]. Writes data/*.csv."""
import csv, math, random, sys, time, itertools, numpy as np
from fractions import Fraction as Fr
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import net
OUT=Path(__file__).with_name('data'); OUT.mkdir(exist_ok=True)
def save(name,rows):
    with open(OUT/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def blog(k): return 1+.25*math.log(k)

# ---------------------------------------------------------------- sharp weights (Theorem 3.3)
def longest(n,E,F):
    best=(0,[]); adj=[[(w,t) for w in range(n) for t,S in ((1,E),(2,F)) if (min(v,w),max(v,w)) in S] for v in range(n)]
    ub=min(len(F),(n-1)//2)
    def ext(v,seen,path,c):
        nonlocal best
        if c>best[0]: best=(c,path[:])
        if best[0]>=ub: return
        for w,t in adj[v]:
            if not seen>>w&1:
                path.append((v,w,t)); ext(w,seen|1<<w,path,c+(t==2 and len(path)>1 and path[-2][2]==1)); path.pop()
    for s in range(n): ext(s,1<<s,[],0)
    return best
def sharp(n,E,F,eps,path):
    while path[0][2]==2: path=path[1:]
    while path[-1][2]==1: path=path[:-1]
    d=eps**4; Ew={e:d for e in E}; Fw={f:d for f in F}; on={path[0][0]}|{v for _,v,_ in path}
    h=[eps if v in on else eps**0 for v in range(n)]
    for j,(u,v,t) in enumerate(path,1):
        (Ew if t==1 else Fw)[min(u,v),max(u,v)]=eps**(-2*j)
        if t==1 and path[j][2]==2: h[v]=eps**(-2*j-1)
    h[path[-1][1]]=eps**(-2*len(path)-2); return h,Ew,Fw
# ---------------------------------------------------------------- A-C exhaustive topologies
def topo(a):
    n,q,code,size,uni=a; P=net.pairs(n); E=[];F=[];x=code
    for p in P:
        d=x%q; x//=q
        if d in(1,3): E.append(p)
        if d in(2,3): F.append(p)
    t,path=longest(n,E,F); t2,ex=net.tau(n,E,F); assert t==t2 and ex
    r=dict(n=n,model='disjoint' if q==3 else 'overlap allowed',code=code,labelled=size,edges=len(E),added=len(F),tau=t)
    rng=random.Random(code*7+n); g=[];tb=tl=0;mx=0;ratio=0
    for _ in range(50):
        u=lambda:10**rng.uniform(-2,2); h=[u() for _ in range(n)]; o=net.gamma(h,{e:u() for e in E},{f:u() for f in F}); kap=sum(h)/min(h); g.append(o['gamma'])
        if o['gamma']>min(1+t,blog(kap))+1e-9 or o['gamma']>o['green']+1e-9 or o['gamma']>o['entropy']+1e-9: tb+=1
        tl+= blog(kap)<1+t
    r.update(random_mean=np.mean(g),random_max=max(g),violations=tb,log_smaller=tl)
    if t:
        for e in (2,3,4):
            h,Ew,Fw=sharp(n,E,F,10.0**-e,path); o=net.gamma(h,Ew,Fw); r[f'sharp_eps1e-{e}']=o['gamma']
        h,Ew,Fw=sharp(n,E,F,Fr(1,100),path); o=net.gamma([float(x) for x in h],Ew,Fw); c=net.certify(h,Ew,Fw,o['k'],o['contact'])
        if c is None: c=net.certify(h,Ew,Fw,o['k'],net.contact_exact(h,Ew,Fw,o['k']))
        r['exact_certificate_eps1e-2']= float(c) if c is not None else 'none'
        r['equal_grounding_best']=net.search(n,E,F,0,*uni,seed=code+1)[0] if uni else ''
        if uni and r['equal_grounding_best']<1.10102: r['equal_grounding_best']=net.search(n,E,F,0,12,20000,seed=code+2)[0]
    else: r.update({'sharp_eps1e-2':1,'sharp_eps1e-3':1,'sharp_eps1e-4':1,'exact_certificate_eps1e-2':1,'equal_grounding_best':1 if uni else ''})
    return r
def stageA(pool):
    jobs=[]
    for n,q,uni in ((3,3,(8,10000)),(4,3,(8,10000)),(5,3,(8,10000)),(6,3,(3,2500)),(3,4,None),(4,4,None),(5,4,None)):
        R,S=net.orbits(n,q); jobs+=[(n,q,int(a),int(b),uni) for a,b in zip(R,S)]
    save('A_topologies.csv',pool.map(topo,jobs,chunksize=50))
def best(a):
    n,seed=a; P=net.pairs(n); return n,net.search(n,P,P,0,12,40000 if n<8 else 60000,seed=seed)
def stageA2(pool):
    res={}
    for n,(g,x) in pool.map(best,[(n,s) for n in range(3,11) for s in range(1,5)],chunksize=1):
        if n not in res or g>res[n][0]: res[n]=(g,x)
    save('A_equal_grounding_best.csv',[dict(n=n,best_found=g,upper=blog(n),half=(n+1)//2) for n,(g,x) in res.items()])
# ---------------------------------------------------------------- random families
def family(name,n,rng):
    P=set()
    if name in('path','cycle'): P={(i,i+1) for i in range(n-1)}|({(0,n-1)} if name=='cycle' else set())
    elif name=='star': P={(0,i) for i in range(1,n)}
    elif name=='tree': P={(rng.randrange(i),i) for i in range(1,n)}
    elif name=='complete': P=set(net.pairs(n))
    elif name=='grid':
        a=max(d for d in range(1,int(n**.5)+1) if n%d==0); b=n//a
        P={(i*b+j,i*b+j+1) for i in range(a) for j in range(b-1)}|{(i*b+j,i*b+b+j) for i in range(a-1) for j in range(b)}
    else:
        p=4/(n-1); P={e for e in net.pairs(n) if rng.random()<p}
    return sorted(P)
def rand(a):
    fam,n,gr,ad,rep=a; rng=random.Random(f'{fam}{n}{gr}{ad}{rep}'); E=family(fam,n,rng); Es=set(E)
    m=dict(single=1,multiple=3,sparse=max(4,n//4),dense=n)[ad]; free=[p for p in net.pairs(n) if p not in Es]; F=rng.sample(free if len(free)>=m else net.pairs(n),m)
    w=dict(uniform=0,moderate=1,extreme=4)[gr]; h=[10**rng.uniform(-w,w) for _ in range(n)]; c=lambda:10**rng.uniform(-2,2)
    o=net.gamma(h,{e:c() for e in E},{f:c() for f in F}); kap=sum(h)/min(h); t,ex=net.tau(n,E,F,limit=300000); top=1+(t if ex else min(m,(n-1)//2))
    return dict(family=fam,n=n,grounding=gr,added=ad,rep=rep,m=m,ln_kappa=math.log(kap),gamma=o['gamma'],tau_lower=t,tau_exact=ex,B_top=top,B_log=blog(kap),B_joint=min(top,blog(kap)),B_green=o['green'],B_entropy=o['entropy'])
def stageF(pool):
    fams=('path','cycle','star','tree','grid','complete','random')
    save('F_random_networks.csv',pool.map(rand,[(f,n,g,a,r) for n in(200,100,50,20,10) for f in fams for g in('uniform','moderate','extreme') for a in('single','multiple','sparse','dense') for r in range(20)],chunksize=4))
# ---------------------------------------------------------------- D alternating paths
def chain(s,eps):
    n=2*s+1; h=[eps]*n; E={};F={}
    for j in range(1,2*s+1): (E if j%2 else F)[j-1,j]=eps**(-2*j)
    for j in range(1,2*s,2): h[j]=eps**(-2*j-1)
    h[2*s]=eps**(-4*s-2); return h,E,F
def pathrow(a):
    s,e=a; h,E,F=chain(s,e); o=net.gamma(h,E,F); kap=sum(h)/min(h)
    ex=''
    if s<=6 and e in(.1,.01,.001): f=Fr(1,round(1/e)); H,A,B=chain(s,f); c=net.certify(H,A,B,o['k'],o['contact']); ex=float(c) if c is not None else 'none'
    return dict(s=s,n=2*s+1,eps=e,gamma=o['gamma'],limit=1+s,deficit=1+s-o['gamma'],deficit_over_s_eps=(1+s-o['gamma'])/(s*e),ln_kappa=math.log(kap),B_log=blog(kap),exact=ex)
def stageD(pool): save('D_alternating_paths.csv',pool.map(pathrow,[(s,e) for s in list(range(1,11))+[15,20] for e in(.3,.2,.1,.05,.02,.01,.005,.002,.001)]))
# ---------------------------------------------------------------- E overlapping branches
def size(L,M,th,z,g):
    t=-math.log(th); a=2*(L+M-1)*t-math.log(z); b=math.log(g/z/(1-th*th))+(M+2*(L-1))*t; c=math.log(2+L*(M+1)); m=max(a,b,c); return m+math.log(sum(math.exp(x-m) for x in(a,b,c)))
def params(L,M,th,z):
    g0=(1-th)/((1+th)*(2-th)); P=z/th**2+(M+1)*z/(1-th*th)+L*g0*th**M; return g0*(1-P) if P<1 else 0
def bestbranch(lam,nmax=float('inf'),mmax=float('inf')):
    """best L*g over a parameter grid with ln(sum h)<=lam"""
    b=(0,)
    ths=1-np.geomspace(max(.3/lam,1e-7),.9,70)
    for th in ths:
        t=-math.log(th)
        for M in sorted({max(1,round(x)) for x in np.geomspace(1,max(3,4*math.log(lam+3)/t),40)}):
            for zf in np.geomspace(.3,1e-4 if lam<1e4 else 1e-7,24):
                z=zf/(th**-2+(M+1)/(1-th*th))
                top=int(min((lam+math.log(z))/(2*t)-M+1,(nmax-2)/(M+1),1e15))
                if mmax<float('inf'): top=min(top,int((mmax/2-2)/(M+1)))
                if top<1: continue
                for L in {top,max(1,top-1),max(1,int(top*.98)),max(1,int(top*.9))}:
                    g=params(L,M,th,z)
                    if g*L>b[0] and size(L,M,th,z,g)<=lam: b=(g*L,L,M,th,z)
    return b
def branchLP(L,M,th,z0):
    """Exact optimum for the observation vertex of the compressed network: the original graph is a union of paths."""
    g=params(L,M,th,z0); tot=0; hz=0; S=0; hm=1
    for i in range(L):
        z=np.array([z0*th**(2*(i+j)) for j in range(M+1)]); J=g/z[0]; h=np.ones(M+1); h[M]=math.floor(J/th**M)+1 if J/th**M<1e15 else J/th**M
        K=np.zeros((M+1,M+1))
        for j in range(M): K[j,j+1]=K[j+1,j]=J/(th**j*(1-th))
        v,w,C=net.obstacle(h,K,z); tot+=v; hz+=float(h@z); S+=h.sum()
    zk=z0/th**2; P=hz+zk; hs=(1-P)/(z0*th**(2*(L+M-1))); hs=math.floor(hs)+1 if hs<1e15 else hs
    return tot+zk+(1-P), math.log(S+1+hs), P       # k and s are isolated in the original graph
def erow(lam):
    b=bestbranch(lam); r=dict(ln_kappa_cap=lam,L=b[1],M=b[2],theta=b[3],zeta=b[4],vertices=b[1]*(b[2]+1)+2,Lg=b[0],upper=1+lam/4,Lg_over_quarter=b[0]/(lam/4),gap_over_lnln=(lam/4-b[0])/math.log(lam))
    if lam<=500 and b[2]<250:
        v,k,P=branchLP(*b[1:]); r.update(gamma_k_LP=v,ln_kappa_actual=k,LP_over_quarter=v/(k/4),sum_hz_without_sink=P)
    else: r.update(gamma_k_LP='',ln_kappa_actual='',LP_over_quarter='',sum_hz_without_sink='')
    return r
def stageE(pool): save('E_overlapping_branches.csv',pool.map(erow,[15,20,30,50,75,100,150,200,300,500,1000,2000,5000,1e4,3e4,1e5,1e6],chunksize=1))
# ---------------------------------------------------------------- G joint regime
def eps_for(s,lam):
    a,b=-250/(4*s+3)*2.3,0.
    f=lambda x:(lambda h:math.log(sum(h)/min(h)))(chain(s,math.exp(x))[0])
    if f(-1e-9)>lam: return None
    a=max(a,-700/(4*s+3))
    for _ in range(60):
        c=(a+b)/2
        if f(c)>lam: a=c
        else: b=c
    return math.exp(b)
def chain_opt(a):
    s,lam=a; n=2*s+1
    if math.exp(min(lam,700))<n: return (s,lam,None,None)
    E=[(j,j+1) for j in range(0,2*s,2)];F=[(j,j+1) for j in range(1,2*s,2)]; kap=math.exp(lam)
    e=eps_for(s,lam); x0=None; v=None
    if e and e<1:
        h,Ew,Fw=chain(s,e); v=net.gamma(h,Ew,Fw)['gamma']
        mh=min(h); x0=[math.log(Ew[p]/mh) for p in E]+[math.log(Fw[p]/mh) for p in F]+[math.log(max(x/mh-1,1e-9)) for x in h]
    if s>4: return (s,lam,v,max(net.search(n,E,F,kap,1,60000,range_=max(20,1.3*lam+5),seed=q,x0=x0)[0] for q in(1,2,3)) if s in(6,8,12,16) and x0 and 10<=lam<=240 else None)
    g=max(net.search(n,E,F,kap,12,30000,range_=max(20,1.3*lam+5),seed=q,x0=x0)[0] for q in(1,2))
    return (s,lam,v,max(g,v or 1))
LAM=[2,3,4,6,8,10,15,20,30,40,60,80,120,160,240,320,480,600]
def stageG(pool):
    ss=[1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64]; R={(a[0],a[1]):a[2:] for a in pool.map(chain_opt,[(s,l) for s in ss for l in LAM],chunksize=1)}
    save('G_chain_vs_kappa.csv',[dict(s=s,ln_kappa=l,gamma_theorem33_weights=v if v else '',gamma_optimized=o if o else '',B_top=1+s,B_log=1+l/4,B_joint=min(1+s,1+l/4)) for (s,l),(v,o) in R.items()])
    rows=[]
    S=[1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384]; cap={(s,l):b for (s,l),b in zip([(s,l) for s in S for l in LAM],pool.starmap(bestbranch,[(l,2*s+1,s) for s in S for l in LAM],chunksize=2))}
    for s in S:
        for l in LAM:
            if l<math.log(2*s+1): continue
            c=max([1]+[max(x or 1 for x in R[q,j]) for q in ss for j in LAM if q<=s and j<=l]); b=max(cap[s,j][0] for j in LAM if j<=l); lo=max(c,b); up=min(1+s,1+l/4)
            rows.append(dict(s=s,n=2*s+1,ln_kappa=l,best_chain=c,overlapping_Lg=b,lower=lo,upper=up,excess_ratio=(lo-1)/(up-1),winner='chain' if c>=b else 'branches',smaller_bound='topological' if s<l/4 else 'logarithmic'))
    save('G_joint_regime.csv',rows)
# ---------------------------------------------------------------- H collective safety
def stageH(pool):
    rows=[]; bad=0
    for a in range(0,61):
        for b in range(0,61):
            a_,b_=Fr(a,20),Fr(b,20); F={e:w for e,w in(((0,2),a_),((1,2),b_)) if w}; o=net.gamma([1,1,1],{(0,1):1},F); c=net.certify([1]*3,{(0,1):1},F,o['k'],o['contact']); s=(a==b==0) or (a_>=1 and b_>=1); bad+= (c is None) or (c==1)!=s
            rows.append(dict(a=float(a_),b=float(b_),gamma=float(c),safe=c==1))
    save('H_safety_region.csv',rows); print('region mismatches',bad)
    # proportional classes: sets that satisfy the condition, and the same after one conductance is changed
    rng=random.Random(11); out=[]
    for it in range(4000):
        n=rng.randint(4,9); part=[rng.randrange(max(2,n//2)) for _ in range(n)]; h=[2.0**rng.randint(-3,3) for _ in range(n)]; cl={};E={}
        for i,j in net.pairs(n):
            k=tuple(sorted((part[i],part[j]))); w=cl.setdefault(k,2.0**rng.randint(-3,3) if rng.random()<.6 else 0)
            if w: E[i,j]=w*h[i]*h[j]
        pool_=[p for p in net.pairs(n) if part[p[0]]==part[p[1]]]
        if not pool_ or not E: continue
        F=rng.sample(pool_,rng.randint(1,len(pool_))); broke=it%2
        if broke: e=rng.choice(list(E)); E[e]*=2.0**rng.choice((-2,-1,1,2))
        k=lambda r,s:E.get((min(r,s),max(r,s)),0); cond=all(k(r,i)*h[j]==k(r,j)*h[i] for i,j in F for r in range(n) if r not in(i,j))
        G=[net.gamma(h,E,{f:10**rng.uniform(-3,3) for f in F})['gamma'] for _ in range(60)]
        dom=max(net.gamma(h,E,{f:(1. if f==f0 else 1e-9) for f in F})['gamma'] for f0 in F)
        out.append(dict(n=n,m=len(F),condition=cond,gamma_one_dominant_edge=dom,amplifying=sum(g>1+1e-10 for g in G),assignments=60,max_gamma=max(G)))
    save('H_collective_safety.csv',out)
if __name__=='__main__':
    which=sys.argv[1] if len(sys.argv)>1 else 'DEHFGAB'
    with Pool(2) as pool:
        for c in which:
            t=time.time(); dict(A=stageA,B=stageA2,D=stageD,E=stageE,F=stageF,G=stageG,H=stageH)[c](pool); print('stage',c,round(time.time()-t,1),'s',flush=True)
