"""Algorithm audit: correctness, step counts, running time and extreme weights. Writes data/J_*.csv."""
import os
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,math,random,sys,time,numpy as np
from fractions import Fraction as Fr
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import net,highspy; from reduced import *; from run_experiments import family,save,eps_for,chain
def highs_all(h,E,F,form):
    """Gamma from HiGHS (one thread). form: 'primal cold', 'primal warm' (primal simplex), 'dual warm' (dual simplex)"""
    n=len(h); A,B=matrices(h,E,F); Z=np.linalg.inv(B); d=np.diag(A); S=A/d[:,None]; H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); inf=highspy.kHighsInf
    H.setOptionValue('primal_feasibility_tolerance',1e-9);H.setOptionValue('dual_feasibility_tolerance',1e-9)
    idx=np.arange(n,dtype=np.int32); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=n; dual=form=='dual warm'
    lp.col_cost_=np.array(h,float) if dual else np.zeros(n); lp.col_lower_=np.zeros(n); lp.col_upper_=np.full(n,inf) if dual else np.ones(n); lp.row_lower_=np.zeros(n); lp.row_upper_=np.full(n,inf)
    st=[0];ix=[];va=[]
    for i in range(n):
        nz=np.nonzero(S[i])[0]; ix+=nz.tolist(); va+=S[i,nz].tolist(); st.append(len(ix))
    lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=np.array(st); lp.a_matrix_.index_=np.array(ix); lp.a_matrix_.value_=np.array(va); H.passModel(lp)
    if form=='primal warm': H.setOptionValue('simplex_strategy',4)
    if form!='primal cold': H.setOptionValue('solver','simplex'); H.setOptionValue('presolve','off')
    best=0;fail=0
    for k in range(n):
        if form=='primal cold': H.clearSolver()
        if dual: H.changeColsBounds(n,idx,Z[:,k],np.full(n,inf))
        else: H.changeColsCost(n,idx,-(A@Z[:,k]))
        H.run()
        if H.getModelStatus()!=highspy.HighsModelStatus.kOptimal: fail+=1; continue
        best=max(best,abs(H.getInfo().objective_function_value))
    return best,fail
def netw(rng,n,m,fam,wc,wh):
    E=family(fam,n,rng); Es=set(E); free=[p for p in net.pairs(n) if p not in Es]; F=rng.sample(free,m); return [10**rng.uniform(-wh,wh) for _ in range(n)],{e:10**rng.uniform(-wc,wc) for e in E},{e:10**rng.uniform(-wc,wc) for e in F}
def correct():
    rng=random.Random(3); rows=[]
    for it in range(3000):
        n=rng.randint(3,8); m=rng.randint(1,min(5,n*(n-1)//2)); P=net.pairs(n); w=lambda:Fr(10)**rng.randint(-3,3)*rng.randint(1,9)
        E={p:w() for p in P if rng.random()<rng.choice((.25,.5,.8))}; F={p:w() for p in rng.sample(P,m)}; h=[w() for _ in range(n)]
        x,s,c=gamma_exact(h,E,F); o=net.gamma(h,E,F)['gamma']; r=gamma_reduced(h,E,F); rows.append(dict(n=n,m=m,exact=float(x),steps=s,support=c,step_bound=min(n,m+1),support_bound=min(n,m+1),full_method_diff=abs(o-float(x))/float(x),reduced_diff=abs(r-float(x))/float(x)))
    save('J_correctness.csv',rows)
def speed():
    rng=random.Random(4); rows=[]
    for n in (10,20,50,100,200,500,1000):
        for reg in('m = 5','m = n/4'):
            m=5 if reg=='m = 5' else max(2,n//4)
            for rep in range(5 if n<=200 else 3):
                h,E,F=netw(rng,n,m,'random',2,1); r=dict(n=n,regime=reg,m=m,rep=rep); t=time.perf_counter(); g,k,C,s,sp=gamma_reduced(h,E,F,True); r.update(reduced_s=time.perf_counter()-t,gamma=g,steps=s,support=sp)
                if n<=200:
                    t=time.perf_counter(); g2=net.gamma(h,E,F)['gamma']; r.update(full_c_s=time.perf_counter()-t,full_diff=abs(g2-g)/g)
                    for f in ('primal cold','primal warm','dual warm'):
                        if n==200 and rep>1 : continue
                        t=time.perf_counter(); g3,fl=highs_all(h,E,F,f); q=f.replace(' ','_'); r.update({f'highs_{q}_s':time.perf_counter()-t,f'highs_{q}_diff':abs(g3-g)/g,f'highs_{q}_fail':fl})
                rows.append(r); print({a:(round(b,4) if isinstance(b,float) else b) for a,b in r.items()},flush=True)
    keys=[]; [keys.append(k) for r in rows for k in r if k not in keys]; save('J_speed.csv',[{k:r.get(k,'') for k in keys} for r in rows])
def extreme():
    rng=random.Random(5); rows=[]
    for w in (1,2,4,6,8,12,20,30):
        for it in range(100):
            n=6; P=net.pairs(n); u=lambda:10**rng.uniform(-w,w); E={p:u() for p in P if rng.random()<.5}; F={p:u() for p in rng.sample(P,3)}; h=[u() for _ in range(n)]; x=float(gamma_exact(h,E,F)[0]); r=dict(half_range=w,exact=x)
            def tr(f):
                try: v=f(); return abs(v-x)/x if math.isfinite(v) else float('inf')
                except Exception: return float('inf')
            r['full_subtraction_free']=tr(lambda:net.gamma(h,E,F)['gamma']); r['reduced']=tr(lambda:gamma_reduced(h,E,F))
            def hi(f):
                v,fl=highs_all(h,E,F,f)
                if fl: raise ValueError
                return v
            r['highs_primal']=tr(lambda:hi('primal cold')); r['highs_dual']=tr(lambda:hi('dual warm')); rows.append(r)
    save('J_extreme_weights.csv',rows)
def equal():
    """Alternating paths with optimised weights, groundings rounded down to integers: by copying vertices each one is
    an equal-grounding network with n = sum(h) vertices and the same Gamma."""
    rows=[]
    for lam in (3,4,5,6,7,8,10,12,15,18,21,24,27,30):
        b=(0,)
        for s in range(1,9):
            n=2*s+1
            if math.exp(lam)<n: continue
            E=[(j,j+1) for j in range(0,2*s,2)];F=[(j,j+1) for j in range(1,2*s,2)]
            e=eps_for(s,lam); x0=None
            if e and e<1:
                q,Ew,Fw=chain(s,e); u=min(q); x0=[math.log(Ew[p]/u) for p in E]+[math.log(Fw[p]/u) for p in F]+[math.log(max(v/u-1,1e-9)) for v in q]
            for seed in (1,2):
                g,x=net.search(n,E,F,math.exp(lam),4,20000,range_=max(20,1.3*lam+5),seed=seed,x0=x0)
                y=x[2*s:]; m=max(0,y.max()); sh=np.exp(y-m)/(math.exp(-m)+np.exp(y-m).sum()); h=np.maximum(1,np.floor(1+(math.exp(lam)-n)*sh+1e-9))
                g=net.gamma(h,dict(zip(E,np.exp(x[:s]))),dict(zip(F,np.exp(x[s:2*s]))))['gamma']
                if g>b[0]: b=(g,s,h.sum())
        rows.append(dict(vertices=b[2],s=b[1],gamma=b[0],upper=1+.25*math.log(b[2]))); print(rows[-1],flush=True)
    save('K_equal_grounding_growth.csv',rows)
if __name__=='__main__':
    for f in (correct,extreme,speed,equal):
        if len(sys.argv)<2 or f.__name__ in sys.argv[1:]: t=time.time(); f(); print(f.__name__,round(time.time()-t,1),flush=True)
