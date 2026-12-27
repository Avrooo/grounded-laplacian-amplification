"""Checks of the bounds, written from the statements in the paper and not from core.c.
Usage: python check_bounds.py [dirichlet] [solver] [branches] [parameters] [majorization]     (no argument: all)
dirichlet     adds the bound B_Dir to data/F_random_networks.csv (same seeds, networks rebuilt)
solver        recomputes Gamma for the random networks by the least-element form of the dual (numpy only)
branches      builds the network of Theorem 5.1 and SOLVES for z, T and T_+ in rational arithmetic
parameters    evaluates the parameter choice at the end of the proof of Theorem 5.1 with 60 digits
majorization  exact tests of Corollary 7.2
The last four write data/second_solver.csv, branches_solved.csv, theorem51_parameters.csv and majorization.csv."""
import csv, math, random, sys
from fractions import Fraction as Fr
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); DATA = HERE/'data'

def network(fam, n, gr, ad, rep):
    """The random network with these labels; the generator is seeded with the concatenated labels."""
    import run_experiments as R
    rng = random.Random(f'{fam}{n}{gr}{ad}{rep}'); E = R.family(fam, n, rng); Es = set(E)
    m = dict(single=1, multiple=3, sparse=max(4, n//4), dense=n)[ad]; allp = [(i, j) for i in range(n) for j in range(i+1, n)]
    free = [p for p in allp if p not in Es]; F = rng.sample(free if len(free) >= m else allp, m)
    w = dict(uniform=0, moderate=1, extreme=4)[gr]; h = np.array([10**rng.uniform(-w, w) for _ in range(n)])
    K = {e: 10**rng.uniform(-2, 2) for e in E}; G = {f: 10**rng.uniform(-2, 2) for f in F}
    return h, K, G

def lap(n, W):
    L = np.zeros((n, n))
    for (i, j), w in W.items(): L[i, i] += w; L[j, j] += w; L[i, j] -= w; L[j, i] -= w
    return L

def dirichlet(key):
    h, K, G = network(*key); n = len(h); Z = np.linalg.inv(np.diag(h)+lap(n, K)+lap(n, G)); S = np.sqrt(np.maximum(Z, 0))
    if not K: return 1.0
    e = np.array(list(K)); w = np.array(list(K.values())); return 1+float((w[:, None]*(S[e[:, 0]]-S[e[:, 1]])**2).sum(0).max())

def gamma_dual(key):
    """max_k 1 + h.x, where x is the least element of {x >= 0, c + A x >= 0}, c = e_k - dL z."""
    h, K, G = network(*key); n = len(h); A = np.diag(h)+lap(n, K); dL = lap(n, G); C = np.eye(n)-dL@np.linalg.inv(A+dL); best = 1.0
    for k in range(n):
        c = C[:, k]; S = c < 0; x = np.zeros(n)
        while S.any():                                   # S grows; x increases to the least element
            I = np.flatnonzero(S); x = np.zeros(n); x[I] = np.linalg.solve(A[np.ix_(I, I)], -c[I]); new = (c+A@x < -1e-12*np.maximum(1, np.diag(A))) & ~S
            if not new.any(): break
            S |= new
        best = max(best, 1+float(h@x))
    return best

def keys(): return pd.read_csv(DATA/'F_random_networks.csv')
def K_(f): return list(f[['family', 'n', 'grounding', 'added', 'rep']].itertuples(index=False, name=None))
def write(name, rows):
    with open(DATA/name, 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def solve(M, B):
    """Sparse Gauss-Jordan elimination over the rationals; rows are dictionaries."""
    n = len(M); W = [dict(r) for r in M]; X = [list(b) for b in B]
    for c in range(n):
        d = W[c][c]
        for r in range(n):
            f = W[r].get(c) if r != c else None
            if f:
                f /= d
                for j, v in W[c].items(): W[r][j] = W[r].get(j, 0)-f*v
                W[r].pop(c, None); X[r] = [a-f*b for a, b in zip(X[r], X[c])]
    return [[x/W[i][i] for x in X[i]] for i in range(n)]

def branch_case(a):
    L, M, th, frac = a; g0 = (1-th)/((1+th)*(2-th)); zeta = frac/(1/th**2+(M+1)/(1-th**2)); P = zeta/th**2+(M+1)*zeta/(1-th**2)+L*g0*th**M
    if P >= 1: return None
    g = (1-P)*g0; zl = lambda l: zeta*th**(2*l); V = ['k']+[(i, j) for i in range(L) for j in range(M+1)]+['w']; ix = {v: a for a, v in enumerate(V)}; n = len(V)
    z = {v: zl(sum(v)) for v in V[1:-1]}; z['k'] = zeta/th**2; h = {v: Fr(1) for v in V}; E = {}
    for i in range(L):
        J = g/zl(i); h[i, M] = Fr(math.floor(J/th**M)+1)
        for j in range(M): E[ix[i, j], ix[i, j+1]] = J/(th**j-th**(j+1))
    used = sum(h[v]*z[v] for v in V if v != 'w'); h['w'] = Fr(math.floor((1-used)/zl(L+M-1))+1); z['w'] = (1-used)/h['w']
    H = [h[v] for v in V]
    def mat(*Ws):
        A = [{i: H[i]} for i in range(n)]
        for W in Ws:
            for (i, j), w in W.items(): A[i][i] += w; A[j][j] += w; A[i][j] = A[i].get(j, 0)-w; A[j][i] = A[j].get(i, 0)-w
        return A
    mul = lambda A, x: [sum(a*x[j] for j, a in r.items()) for r in A]
    A = mat(E); Z = [z[v] for v in V]; b = [Fr(int(v == 'k'))-y for v, y in zip(V, mul(A, Z))]
    lev = {'k': -1, 'w': L+M}; lev.update({v: sum(v) for v in V[1:-1]}); S = [[ix[v] for v in V if lev[v] == l] for l in range(-1, L+M+1)]
    F = {}; out = {ix['k']: b[ix['k']]}; ok = True
    for up, lo in zip(S, S[1:]):
        phi = sum(out[u] for u in up); D = sum(max(-b[v], 0) for v in lo); ok &= phi > D or (lo is S[-1] and phi == D); x = {v: max(-b[v], 0)+(phi-D)/len(lo) for v in lo}
        for u in up:
            for v in lo: F[u, v] = out[u]*x[v]/(phi*(Z[u]-Z[v])); ok &= F[u, v] > 0
        out = {v: x[v]+b[v] for v in lo}
    T = [Fr(0) if v in 'kw' else th**v[1] for v in V] if False else [Fr(0) if isinstance(v, str) else th**v[1] for v in V]
    q = mul(A, T); Tp = [r[0] for r in solve(mat(E, F), [[x] for x in q])]; zs = [r[0] for r in solve(mat(E, F), [[Fr(int(v == 'k'))] for v in V])]
    size = 2+L*(M+1)+g*th**(-M-2*(L-1))/(zeta*(1-th**2))+th**(-2*(L+M-1))/zeta
    return dict(L=L, M=M, theta=str(th), vertices=n, added=len(F), claim_holds=ok, q_nonnegative=min(q) >= 0, z_matches=zs == Z, peak_before=str(max(T)), response_k=float(Tp[0]), Lg=float(L*g), value_ok=Tp[0] >= L*g and max(Tp) >= Tp[0], size_ok=sum(H) <= size)

def main(what):
    with Pool(2) as pool:
        if 'dirichlet' in what:
            f = keys(); f['B_dirichlet'] = pool.map(dirichlet, K_(f), chunksize=20); f.to_csv(DATA/'F_random_networks.csv', index=False)
            print('hierarchy violated:', int(((f.gamma > f.B_dirichlet+1e-9) | (f.B_dirichlet > f.B_entropy+1e-9)).sum()), 'of', len(f), flush=True)
        if 'branches' in what:
            c = [(L, M, th, fr) for L in (1, 2, 3, 5) for M in (1, 2, 4, 6) for th in (Fr(1, 2), Fr(2, 3), Fr(4, 5)) for fr in (Fr(1, 10), Fr(1, 3))]
            rows = [r for r in pool.map(branch_case, c, chunksize=1) if r]; write('branches_solved.csv', rows); print('branches', len(rows), 'failures', sum(not all(r[k] for k in ('claim_holds', 'q_nonnegative', 'z_matches', 'value_ok', 'size_ok')) for r in rows), flush=True)
        if 'solver' in what:
            f = keys(); f = f[(f.n <= 100) | (f.rep % 5 == 0)].reset_index(drop=True); g = pool.map(gamma_dual, K_(f), chunksize=8); f = f[['family', 'n', 'grounding', 'added', 'rep', 'gamma']]; f['gamma_dual'] = g
            f['relative_difference'] = (f.gamma_dual/f.gamma-1).abs(); f.to_csv(DATA/'second_solver.csv', index=False); print('solver', len(f), 'largest relative difference', f.relative_difference.max(), flush=True)
    if 'parameters' in what:
        from mpmath import mp, mpf, log, floor, ceil, exp
        mp.dps = 60; rows = []
        for e in (2, 2.25, 2.5, 3, 4, 5, 6, 8, 10, 15):
            lam = mpf(10)**mpf(e); th = 1-1/lam; t = -log(th); M = ceil(2*lam*log(lam)); ze = 1/(lam**2*(M+2)); L = floor((lam-12*log(lam))/(2*t)); g0 = (1-th)/((1+th)*(2-th)); P = ze/th**2+(M+1)*ze/(1-th**2)+L*g0*exp(-M*t); g = (1-P)*g0
            a = 2*(L+M-1)*t-log(ze); b = log(g/(ze*(1-th**2)))+(M+2*(L-1))*t; c = log(2+L*(M+1)); top = max(a, b, c); size = top+log(exp(a-top)+exp(b-top)+exp(c-top))
            rows.append(dict(ln_kappa=float(lam), L=int(L), M=int(M), Pbar_times_lambda=float(P*lam), slack_in_ln_size=float(lam-size), Lg=float(L*g), needed_C=float(lam/4-3*log(lam)-L*g), ratio=float(L*g/(lam/4)), admissible=bool(L >= 1 and P < 1 and size <= lam)))
        write('theorem51_parameters.csv', rows); print(pd.DataFrame(rows).to_string(), flush=True)
    if 'majorization' in what:
        import check_safe_edges as S
        rng = random.Random(23); bad = n1 = 0; un = 0
        while n1 < 500:
            n, h, block, F, k = S.network(rng, True)
            if n1 % 2: h = [Fr(1)]*n; gam = {}; k = {}; [k.__setitem__((i, j), gam.setdefault(tuple(sorted((block[i], block[j]))), Fr(rng.randint(0, 3), 2))) for i in range(n) for j in range(i+1, n)]; k = {e: v for e, v in k.items() if v}
            if not F: continue
            w = {e: Fr(rng.randint(1, 50), rng.randint(1, 20)) for e in F}; R, _ = S.relative_inverse(n, h, k, w); T = [Fr(rng.randint(0, 30)) for _ in range(n)]; U = [sum(a*b for a, b in zip(r, T)) for r in R]
            ok = min(map(min, R)) >= 0 and [sum(h[i]*R[i][j] for i in range(n)) for j in range(n)] == h and all(sum(r) == 1 for r in R)
            ok &= all(sum(a*max(x-c, 0) for a, x in zip(h, U)) <= sum(a*max(x-c, 0) for a, x in zip(h, T)) for c in T+U)
            if len(set(h)) == 1: un += 1; a, b = sorted(U, reverse=True), sorted(T, reverse=True); ok &= all(sum(a[:i]) <= sum(b[:i]) for i in range(1, n+1)) and sum(a) == sum(b)
            n1 += 1; bad += not ok
        write('majorization.csv', [dict(cases=n1, equal_grounding=un, failures=bad)]); print('majorization', n1, un, 'failures', bad, flush=True)

if __name__ == '__main__': main(sys.argv[1:] or ['dirichlet', 'branches', 'solver', 'parameters', 'majorization'])
