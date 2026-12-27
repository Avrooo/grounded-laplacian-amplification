"""Exact checks of the safe-edge theorem (Theorem 7.3). Rational arithmetic only.
Run: python check_safe_edges.py      Writes data/safe_edge_checks.csv."""
import csv, random
from fractions import Fraction as Fr
from pathlib import Path

def solve(M, N):
    n = len(M); W = [list(M[i])+list(N[i]) for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if W[r][c]); W[c], W[p] = W[p], W[c]
        d = W[c][c]; W[c] = [x/d for x in W[c]]
        for r in range(n):
            if r != c and W[r][c]:
                f = W[r][c]; W[r] = [x-f*y for x, y in zip(W[r], W[c])]
    return [w[n:] for w in W]

def laplacian(n, w):
    L = [[Fr(0)]*n for _ in range(n)]
    for (i, j), g in w.items():
        L[i][i] += g; L[j][j] += g; L[i][j] -= g; L[j][i] -= g
    return L

def network(rng, safe):
    n = rng.randint(3, 7); h = [Fr(rng.randint(1, 6), rng.randint(1, 4)) for _ in range(n)]
    block = [rng.randrange(max(1, n-2)) for _ in range(n)]; F = []
    for b in set(block):
        v = [i for i in range(n) if block[i] == b]
        F += [tuple(sorted((v[a], v[rng.randrange(a)]))) for a in range(1, len(v))]
        F += [(i, j) for i in v for j in v if i < j and rng.random() < .3]
    F = sorted(set(F)); gam = {}
    k = {}
    for i in range(n):
        for j in range(i+1, n):
            key = tuple(sorted((block[i], block[j])))
            gam.setdefault(key, Fr(rng.randint(0, 3), rng.randint(1, 3)))
            v = gam[key]*h[i]*h[j] if safe else Fr(rng.randint(0, 2))
            if v: k[i, j] = v
    return n, h, block, F, k

def condition(n, h, F, k):
    K = lambda a, b: k.get((min(a, b), max(a, b)), 0)
    return all(K(r, i)/h[i] == K(r, j)/h[j] for i, j in F for r in range(n) if r not in (i, j))

def relative_inverse(n, h, k, w):
    L, dL = laplacian(n, k), laplacian(n, w)
    A = [[L[i][j]+(h[i] if i == j else 0) for j in range(n)] for i in range(n)]
    return solve([[A[i][j]+dL[i][j] for j in range(n)] for i in range(n)], A), dL

if __name__ == '__main__':
    rng = random.Random(7); out = dict(condition=[0, 0], formula=[0, 0], nonnegative=[0, 0], necessity=[0, 0])
    def note(name, ok): out[name][0] += 1; out[name][1] += not ok
    while out['formula'][0] < 500:
        n, h, block, F, k = network(rng, True)
        if not F: continue
        note('condition', condition(n, h, F, k))
        w = {e: Fr(rng.randint(1, 50), rng.randint(1, 20)) for e in F}
        R, dL = relative_inverse(n, h, k, w)
        K = lambda a, b: k.get((min(a, b), max(a, b)), Fr(0))
        size = [block.count(b) for b in block]
        D = []
        for i in range(n):                                  # D_ii = h_i * alpha_B
            mate = [K(i, j)/(h[i]*h[j]) for j in range(n) if j != i and block[j] == block[i]]
            g = mate[0] if mate else Fr(0)
            D.append(h[i]*(1+g*sum(h[j] for j in range(n) if block[j] == block[i])
                           + sum(K(i, j)/h[i] for j in range(n) if block[j] != block[i])))
        M = [[dL[i][j]+(D[i] if i == j else 0) for j in range(n)] for i in range(n)]
        note('formula', R == solve(M, [[D[i] if i == j else Fr(0) for j in range(n)] for i in range(n)]))
        note('nonnegative', min(map(min, R)) >= 0)
    while out['necessity'][0] < 500:
        n, h, block, F, k = network(rng, False)
        bad = [e for e in F if not condition(n, h, [e], k)]
        if not bad: continue
        w = {e: Fr(1, 10**12) for e in F}; w[rng.choice(bad)] = Fr(1)
        note('necessity', min(map(min, relative_inverse(n, h, k, w)[0])) < 0)
    with open(Path(__file__).parent/'data'/'safe_edge_checks.csv', 'w', newline='') as f:
        c = csv.writer(f); c.writerow(['check', 'cases', 'failures']); c.writerows([a, *b] for a, b in out.items())
    print(out)
