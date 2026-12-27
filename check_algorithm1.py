"""Algorithm 1 and its checks; Algorithm 1 of the paper. Usage: python check_algorithm1.py
certify    Algorithm 1: classifies an augmentation as never safe, safe at every strength of the given pattern, or safe from t* on
main       exact tests (rational arithmetic) of Algorithm 1 and Corollary 7.10, larger floating-point tests of the bound,
           and the closed form of Example 7.12 against the computed amplification in data/H_safety_region.csv
Writes data/algorithm1_checks.csv and data/algorithm1_bound.csv."""
import csv, math, random, sys
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); DATA = HERE/'data'
import check_safe_edges as S, check_thresholds as V

def bound(h, k, w, comp):
    """the bound of Corollary 7.10 for t*, in floating point; condition (a) must hold"""
    n = len(h); h = np.array(h, float); A = np.diag(h); W = np.zeros((n, n)); best = 0.
    for M, d in ((A, k), (W, w)):
        for (i, j), v in d.items(): v = float(v); M[i, i] += v; M[j, j] += v; M[i, j] -= v; M[j, i] -= v
    for r in set(comp):
        I = [i for i in range(n) if comp[i] == r]
        if len(I) < 2: continue
        a = A[np.ix_(I, I)]; d = W[np.ix_(I, I)]; hb = h[I]; H = hb.sum(); al = a.sum()/H
        C = np.linalg.inv(np.linalg.cholesky(a)); mu = np.linalg.eigvalsh(C@d@C.T)[1]
        rho = H*math.sqrt((np.diag(np.linalg.inv(a))-1/(al*H)).max())*(np.sqrt(np.diag(a)-al*hb**2/H)/hb).max(); best = max(best, (rho-1)/mu)
    return best

def certify(h, k, w, eps, start=None):
    """Algorithm 1 in rational arithmetic. h: groundings; k, w: {(i, j): conductance}, i < j, original and added.
    Returns ('never', None), ('t*=0', 0) or ('threshold', (lower, upper, bound)) with lower < t* <= upper and upper-lower <= eps.
    The bound of the corollary may be irrational, so it is only used (in floating point) to choose a rational first endpoint.
    That endpoint is tested exactly and doubled until it is safe, so the result does not depend on the accuracy of the bound.
    start: another positive rational first endpoint, for tests."""
    n = len(h); F = list(w)
    if not V.between(n, h, F, k): return 'never', None
    L, d = S.laplacian(n, k), S.laplacian(n, w); K = S.solve([[L[i][j]+(h[i] if i == j else 0) for j in range(n)] for i in range(n)], d)
    if all(K[i][j] <= 0 for i in range(n) for j in range(n) if i != j): return 't*=0', Fr(0)
    lo, hi = Fr(0), start or max(Fr(1, 2**20), Fr(math.ceil(bound(h, k, w, V.components(n, F))*(1+1e-9)*2**20), 2**20)); up = hi
    safe = lambda t: V.safe(n, h, k, {e: t*v for e, v in w.items()})
    while not safe(hi): lo, hi = hi, 2*hi                       # ends by Theorem 7.8; an unsafe endpoint is a lower bound for t*
    while hi-lo > eps:
        mid = (lo+hi)/2
        if safe(mid): hi = mid
        else: lo = mid
    return 'threshold', (lo, hi, up)

def main():
    rng = random.Random(71); N = {}; ratio = []; T = [Fr(10)**e for e in (-6, -3, -1, 0, 1, 3)]
    def note(a, ok): N.setdefault(a, [0, 0]); N[a][0] += 1; N[a][1] += not ok
    while N.get('algorithm', [0])[0] < 3000:
        n, h, F, k = V.case(rng)
        if not F: continue
        w = {e: Fr(rng.randint(1, 30), rng.randint(1, 10)) for e in F}
        if k and rng.random() < .1: w = dict(k)                      # all original edges strengthened in proportion
        c, x = certify(h, k, w, Fr(1, 10**4)); note('algorithm', True); s = [V.safe(n, h, k, {e: t*v for e, v in w.items()}) for t in T]; note('class '+c, True)
        if c == 'never': note('never safe at six strengths', not any(s))
        elif c == 't*=0': note('t*=0: safe at six strengths', all(s))
        else:
            lo, hi, up = x; g = lambda t: V.safe(n, h, k, {e: t*v for e, v in w.items()})
            note('threshold: safe at upper, unsafe at lower', g(hi) and not (g(lo) if lo else g(Fr(1, 10**9)))); note('bound >= t*', up >= lo and g(up)); ratio.append((n, float(hi), float(up), float(up/hi)))
            _, (l2, h2, _) = certify(h, k, w, Fr(1, 10**4), Fr(1, 1000)); note('bad first endpoint 1/1000: same threshold', g(h2) and not (g(l2) if l2 else g(Fr(1, 10**9))) and max(lo, l2) < min(hi, h2) and h2-l2 <= Fr(1, 10**4))
    # larger networks in floating point: spanning added graph, so that there is one block
    r = np.random.default_rng(72)
    for n in (10, 30, 100):
        for _ in range(100):
            h = 10**r.uniform(-1, 1, n); k = {}; w = {}
            for i in range(1, n): k[int(r.integers(i)), i] = 10**r.uniform(-1, 1); w[int(r.integers(i)), i] = 10**r.uniform(-1, 1)
            up = bound(h, k, w, [0]*n); A = np.diag(h); W = np.zeros((n, n))
            for M, d in ((A, k), (W, w)):
                for (i, j), v in d.items(): M[i, i] += v; M[j, j] += v; M[i, j] -= v; M[j, i] -= v
            q = lambda t: np.linalg.solve(A+t*W, A).min(); note(f'bound, floating point, n={n}', q(up) > -1e-12); lo, hi = 0., up
            while hi-lo > 1e-6*hi:
                m = (lo+hi)/2; lo, hi = (lo, m) if q(m) >= 0 else (m, hi)
            ratio.append((n, hi, up, up/hi))
    d = pd.DataFrame(ratio, columns=['n', 't_star', 'bound', 'ratio']); d.to_csv(DATA/'algorithm1_bound.csv', index=False)
    z = pd.read_csv(DATA/'H_safety_region.csv'); a, b = z.a, z.b; f = 1+np.maximum(0, np.maximum(b*(1-a), a*(1-b)))/(2*(3*a*b+5*a+5*b+3)); e = np.abs(f-z.gamma)
    for v in e: note('closed form, three vertices', v < 1e-9)
    with open(DATA/'algorithm1_checks.csv', 'w', newline='') as o: c = csv.writer(o); c.writerow(['check', 'cases', 'failures']); c.writerows([x, *y] for x, y in N.items())
    for x, y in N.items(): print(x, *y)
    print('closed form: largest difference', e.max(), '| largest peak increase on the grid (%)', 100*(f.max()-1)); d['size'] = np.where(d.n < 10, 'n<=6', d.n.astype(str)); print(d.groupby('size').ratio.describe(percentiles=[.05, .5, .95]))

if __name__ == '__main__': main()
