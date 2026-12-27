"""Checks of the threshold results. Usage: python check_thresholds.py
threshold  exact tests (rational arithmetic) of the block criterion (Theorem 7.7) and of common strengthening (Theorem 7.8)
norm       adds the bound B_norm = (1+||R||_inf)/2 to data/F_random_networks.csv
regimes    data for Figures 5 and 6 (data/regimes.csv)
Writes data/threshold_checks.csv."""
import csv, random, sys
from fractions import Fraction as Fr
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); DATA = HERE/'data'
import check_safe_edges as S

def components(n, F):
    c = list(range(n))
    def f(i):
        while c[i] != i: i = c[i]
        return i
    for i, j in F: c[f(i)] = f(j)
    return [f(i) for i in range(n)]

def between(n, h, F, k):
    """k_ij = gamma h_i h_j for vertices in different components of the added graph"""
    b = components(n, F); g = {}
    return all(g.setdefault(tuple(sorted((b[i], b[j]))), k.get((i, j), 0)/(h[i]*h[j])) == k.get((i, j), 0)/(h[i]*h[j]) for i in range(n) for j in range(i+1, n) if b[i] != b[j])

def safe(n, h, k, w): return min(map(min, S.relative_inverse(n, h, k, w)[0])) >= 0

def blockwise(n, h, F, k, w):
    """criterion of the block theorem: proportional between blocks, and every diagonal block safe"""
    if not between(n, h, F, k): return False
    b = components(n, F)
    for r in set(b):
        V = [i for i in range(n) if b[i] == r]; ix = {v: a for a, v in enumerate(V)}
        hh = [h[i]+sum(v for (a, c), v in k.items() if (a == i) != (c == i) and b[a] != b[c]) for i in V]
        if not safe(len(V), hh, {(ix[i], ix[j]): v for (i, j), v in k.items() if i in ix and j in ix}, {(ix[i], ix[j]): v for (i, j), v in w.items() if i in ix}): return False
    return True

def case(rng):
    n = rng.randint(3, 6); mode = rng.randrange(3); h = [Fr(rng.randint(1, 5), rng.randint(1, 3)) for _ in range(n)]
    q = rng.randint(1, max(1, n-2)); b = [rng.randrange(q) for _ in range(n)]; F = []
    for r in set(b):
        V = [i for i in range(n) if b[i] == r]; F += [tuple(sorted((V[a], V[rng.randrange(a)]))) for a in range(1, len(V))]+[(i, j) for i in V for j in V if i < j and rng.random() < .3]
    F = sorted(set(F)); g = {}; k = {}
    for i in range(n):
        for j in range(i+1, n):
            key = tuple(sorted((b[i], b[j]))); g.setdefault(key, Fr(rng.randint(0, 3), 2)); v = g[key]*h[i]*h[j] if (mode and b[i] != b[j]) or mode == 2 else Fr(rng.choice((0, 0, 1, 2, 5)))
            if v: k[i, j] = v
    return n, h, F, k

def threshold():
    rng = random.Random(31); N = dict(criterion=[0, 0], never=[0, 0], half_line=[0, 0], finite=[0, 0], strengthened_original=[0, 0])
    def note(a, ok): N[a][0] += 1; N[a][1] += not ok
    T = [Fr(10)**e*m for e in range(-3, 7) for m in (1, 3)]
    while N['criterion'][0] < 6000:
        n, h, F, k = case(rng)
        if not F: continue
        w = {e: Fr(rng.randint(1, 30), rng.randint(1, 10)) for e in F}; P = between(n, h, F, k); s = []
        for t in T: s.append(safe(n, h, k, {e: t*v for e, v in w.items()}))
        for t in T[::5]: u = {e: t*v for e, v in w.items()}; note('criterion', safe(n, h, k, u) == blockwise(n, h, F, k, u))
        note('half_line', s == sorted(s)); note('finite' if P else 'never', any(s) == P)
        if k: note('strengthened_original', safe(n, h, k, {e: Fr(7, 3)*v for e, v in k.items()}))
    with open(DATA/'threshold_checks.csv', 'w', newline='') as f: c = csv.writer(f); c.writerow(['check', 'cases', 'failures']); c.writerows([a, *b] for a, b in N.items())
    print(N, flush=True)

def norm(key):
    import check_bounds as V
    h, K, G = V.network(*key); n = len(h); A = np.diag(h)+V.lap(n, K); R = np.eye(n)-np.linalg.solve(A+V.lap(n, G), V.lap(n, G)); return (1+np.abs(R).sum(1).max())/2

def regimes():
    import net
    rows = []; C = dict(uniform=({(0, 2): 1, (1, 2): 2}, {(0, 1): 1}), eventual=({(0, 2): 1, (1, 2): 1}, {(0, 1): 1, (1, 2): 1}), never=({(0, 2): 1, (1, 2): 1}, {(0, 1): 1}))
    for c, (E, F) in C.items(): rows += [dict(case=c, t=t, gamma=net.gamma([1, 2, 1], E, {e: t*w for e, w in F.items()})['gamma']) for t in np.geomspace(1e-2, 1e3, 241)]
    for q in (1, .5): rows += [dict(case=f'ray{q}', t=t, gamma=net.gamma([1, 1, 1], {(0, 1): 1}, {(0, 2): t, (1, 2): q*t})['gamma']) for t in np.linspace(.01, 3, 300)]
    pd.DataFrame(rows).to_csv(DATA/'regimes.csv', index=False)

if __name__ == '__main__':
    threshold(); regimes()
    f = pd.read_csv(DATA/'F_random_networks.csv')
    with Pool(2) as p: f['B_norm'] = p.map(norm, list(f[['family', 'n', 'grounding', 'added', 'rep']].itertuples(index=False, name=None)), chunksize=20)
    f.to_csv(DATA/'F_random_networks.csv', index=False); print('Gamma <= B_norm violated:', int((f.gamma > f.B_norm+1e-9).sum()))
    print(f.groupby('grounding')[['gamma', 'B_norm', 'B_dirichlet']].median()); print('B_norm < B_Dir:', (f.B_norm < f.B_dirichlet).groupby(f.grounding).mean().to_dict(), 'max', f.groupby('grounding').B_norm.max().to_dict())
