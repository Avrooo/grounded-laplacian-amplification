"""Exact checks for the alternating-path and branch constructions. Every test uses rational arithmetic.
Run: python check_branch_certificates.py      Writes data/branch_certificates.csv."""
import csv, itertools, math, random
from fractions import Fraction as Fr
from pathlib import Path

rows = []
def record(item, check, cases, failures, detail=""):
    rows.append(dict(item=item, check=check, cases=cases, failures=failures, detail=detail))
    print("pass" if not failures else "FAIL", "|", item, "|", check, "|", cases, "|", detail, flush=True)

# ---------------------------------------------------------------- Theorem 5.1 certificate
def certificate(L, M, theta, zeta):
    """Build the repaired construction and verify A T = q >= 0 and A_+ z = e_k by multiplication.
    By symmetry (T_+)_k = z . q, so no linear system is solved."""
    base = (1-theta)/((1+theta)*(2-theta))
    Pbar = zeta/theta**2 + (M+1)*zeta/(1-theta**2) + L*base*theta**M
    if Pbar >= 1:
        return None
    g = base*(1-Pbar)                                   # fixed before any grounding is chosen
    lev = [zeta*theta**(2*l) for l in range(L+M)]
    V = [(i, j) for i in range(L) for j in range(M+1)]
    z = {(i, j): lev[i+j] for i, j in V}; T = {(i, j): theta**j for i, j in V}
    J = [g/lev[i] for i in range(L)]
    h = {(i, j): 1 for i, j in V}
    for i in range(L): h[i, M] = math.floor(J[i]/theta**M) + 1
    z['k'], h['k'], T['k'] = zeta/theta**2, 1, Fr(0)
    P = sum(h[v]*z[v] for v in h)
    h['s'] = math.floor((1-P)/lev[-1]) + 1; z['s'] = (1-P)/h['s']; T['s'] = Fr(0)
    AT = {v: h[v]*T[v] for v in h}; Az = {v: h[v]*z[v] for v in h}
    for i in range(L):
        for j in range(M):
            u, v = (i, j), (i, j+1); c = J[i]/(theta**j-theta**(j+1))
            f = c*(T[u]-T[v]); AT[u] += f; AT[v] -= f
            f = c*(z[u]-z[v]); Az[u] += f; Az[v] -= f
    b = {v: (v == 'k')-Az[v] for v in h}                # net outflow required on added edges
    S = [['k']]+[[(i, l-i) for i in range(L) if 0 <= l-i <= M] for l in range(L+M)]+[['s']]
    ok = P <= Pbar and sum(b.values()) == 0 and z['s'] < lev[-1]
    net = {v: Fr(0) for v in h}; m = 0; x = {'k': Fr(0)}; phi = Fr(0)
    for a in range(len(S)-1):
        phi += sum(b[v] for v in S[a]); need = {v: max(-b[v], 0) for v in S[a+1]}; D = sum(need.values())
        last = a == len(S)-2
        ok &= (phi == D) if last else (phi > D)          # the allocation condition
        y = {u: x[u]+b[u] for u in S[a]}; ok &= min(y.values()) > 0 and sum(y.values()) == phi
        x = {v: need[v]+(phi-D)/len(S[a+1]) for v in S[a+1]}
        # north-west-corner transport: at most |S_a|+|S_{a+1}|-1 added edges
        U, W = list(S[a]), list(S[a+1]); ru, rw = dict(y), dict(x); p = r = 0
        while p < len(U) and r < len(W):
            f = min(ru[U[p]], rw[W[r]])
            if f > 0:
                cond = f/(z[U[p]]-z[W[r]]); ok &= cond > 0; cur = cond*(z[U[p]]-z[W[r]])
                net[U[p]] += cur; net[W[r]] -= cur; m += 1
            ru[U[p]] -= f; rw[W[r]] -= f
            if ru[U[p]] == 0: p += 1
            else: r += 1
    ok &= all(Az[v]+net[v] == (v == 'k') for v in h)     # A_+ z = e_k exactly
    ok &= min(AT.values()) >= 0 and max(T.values()) == 1
    X = sum(z[v]*AT[v] for v in h); n = sum(h.values())
    lam = (n.bit_length()-1)*math.log(2)+math.log(n/2**(n.bit_length()-1)) if n.bit_length() < 1000 else n.bit_length()*math.log(2)
    return ok and X >= L*g, float(X), lam, len(h), m

for L, M, th, ze in [(3,2,Fr(1,2),Fr(1,40)), (12,5,Fr(1,2),Fr(1,60)), (60,9,Fr(1,2),Fr(1,200)), (60,14,Fr(7,10),Fr(1,400)),
                     (200,22,Fr(7,10),Fr(1,900)), (300,38,Fr(4,5),Fr(1,3000))]:
    r = certificate(L, M, th, ze)
    record("Theorem 5.1", f"certificate L={L} M={M} theta={th}", 1, int(not (r and r[0])),
           f"Gamma >= {r[1]:.4f}; ln(kappa)={r[2]:.1f}; ratio to ln/4 {r[1]/(r[2]/4):.3f}; {r[3]} weighted vertices, {r[4]} added edges" if r else "infeasible")
rng = random.Random(5); c = bad = 0
while c < 200:
    L, M = rng.randint(1, 8), rng.randint(1, 6); th = Fr(rng.randint(3, 9), 10); ze = Fr(1, rng.randint(20, 400))
    r = certificate(L, M, th, ze)
    if r is None: continue
    c += 1; bad += not r[0]
record("Theorem 5.1", "certificate for random parameters", c, bad)

# ---------------------------------------------------------------- linear algebra
def solve(Mx, B):
    n = len(Mx); W = [list(a)+list(b) for a, b in zip(Mx, B)]
    for c in range(n):
        p = next(r for r in range(c, n) if W[r][c] != 0); W[c], W[p] = W[p], W[c]; q = W[c][c]; W[c] = [x/q for x in W[c]]
        for r in range(n):
            if r != c and W[r][c] != 0:
                f = W[r][c]; W[r] = [x-f*y for x, y in zip(W[r], W[c])]
    return [r[n:] for r in W]
def mat(h, *D):
    n = len(h); A = [[Fr(0)]*n for _ in range(n)]
    for i in range(n): A[i][i] += h[i]
    for d in D:
        for (i, j), w in d.items(): A[i][i] += w; A[j][j] += w; A[i][j] -= w; A[j][i] -= w
    return A
def safe(h, E, F): return min(min(r) for r in solve(mat(h, E, F), mat(h, E))) >= 0
def edge_ok(h, E, i, j):
    k = lambda r, s: E.get((min(r, s), max(r, s)), 0)
    return all(k(r, i)*h[j] == k(r, j)*h[i] for r in range(len(h)) if r not in (i, j))

# ---------------------------------------------------------------- Theorem 7.3: safety for all added weights
rng = random.Random(6); fr = lambda: Fr(rng.randint(1, 9), rng.randint(1, 9)); pos = neg = bad = 0
for _ in range(1500):
    n = rng.randint(3, 6)
    part = [rng.randrange(rng.randint(1, n)) for _ in range(n)]           # proportional classes make safe cases common
    h = [fr() for _ in range(n)]; cls = {}
    E = {}
    for i, j in itertools.combinations(range(n), 2):
        a, b_ = sorted((part[i], part[j])); w = cls.setdefault((a, b_), fr() if rng.random() < .6 else 0)
        if w: E[i, j] = w*h[i]*h[j]
    if rng.random() < .4 and E: e = rng.choice(list(E)); E[e] *= 2
    P = list(itertools.combinations(range(n), 2)); same = [p for p in P if part[p[0]] == part[p[1]]]
    pool = same if same and rng.random() < .7 else P
    Fs = rng.sample(pool, min(len(pool), rng.randint(1, 4)))
    crit = all(edge_ok(h, E, *f) for f in Fs)
    if crit:
        pos += 1; bad += not all(safe(h, E, {f: fr()*Fr(10)**rng.randint(-3, 3) for f in Fs}) for _ in range(3))
    else:
        neg += 1; f0 = next(f for f in Fs if not edge_ok(h, E, *f))
        bad += safe(h, E, {f: Fr(1) if f == f0 else Fr(1, 10**12) for f in Fs})
record("Theorem 7.3", "safe for all weights iff every added edge satisfies the proportionality condition", pos+neg, bad, f"{pos} satisfy it, {neg} do not")

# ---------------------------------------------------------------- Theorem 3.3: chain estimate
bad = c = 0
for s in range(1, 9):
    for eps in (Fr(1, 4*s), Fr(1, 10*s), Fr(1, 100*s)):
        N = 2*s+1; h = [eps]*N; E = {}; F = {}
        for j in range(1, 2*s+1): (E if j % 2 else F)[j-1, j] = eps**(-2*j)
        for j in range(1, 2*s, 2): h[j] = eps**(-2*j-1)
        h[2*s] = eps**(-4*s-2); T = [eps if j % 2 else Fr(1) for j in range(N)]
        q = [sum(a*b for a, b in zip(r, T)) for r in mat(h, E)]; U = solve(mat(h, E, F), [[v] for v in q])[0][0]
        low = 1+(1-eps)*s*(1-s*(eps+eps**3)/(1-eps**2)); c += 1
        bad += not (min(q) >= 0 and U >= low and U >= 1+Fr(s, 2) and sum(h)/min(h) <= 2*eps**(-(4*s+3)))
record("Theorem 3.3", "chain estimate Gamma >= 1+s/2 with ln(kappa) <= ln 2+(4s+3)ln(1/eps)", c, bad, "s = 1..8")
# ---------------------------------------------------------------- joint safety of individually unsafe edges
bad = c = 0
for a in [Fr(i, 4) for i in range(0, 13)]:
    for b_ in [Fr(i, 4) for i in range(0, 13)]:
        F = {e: w for e, w in {(0, 2): a, (1, 2): b_}.items() if w}; c += 1
        bad += safe([Fr(1)]*3, {(0, 1): Fr(1)}, F) != ((a == 0 and b_ == 0) or (a >= 1 and b_ >= 1))
record("Example 7.12", "three vertices, h=1, k12=1, added 13 and 23: safe iff both 0 or both >= 1", c, bad, "grid of weights 0..3")
with open(Path(__file__).parent/"data"/"branch_certificates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
raise SystemExit(any(r["failures"] for r in rows))
