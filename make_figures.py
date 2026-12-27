"""Figures 1-7 of the paper and supplementary Figure S1 (number 8) as vector PDF. Usage: python make_figures.py [numbers]
Reads data/*.csv next to this file and writes figures/fig*.pdf. Needs numpy, pandas, matplotlib."""
import sys, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
HERE = Path(__file__).resolve().parent; DATA = HERE/'data'; OUT = HERE/'figures'; (OUT/'supplement').mkdir(parents=True, exist_ok=True)
W = 5.5                                             # text width of the journal page, inches
BLUE, RED, GREEN, ORANGE, PURPLE, SKY, GREY, INK = '#0072B2', '#C44E00', '#007F5F', '#E69F00', '#A8588A', '#56B4E9', '#6B6B6B', '#111111'
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7,
    'xtick.major.width': .7, 'ytick.major.width': .7, 'xtick.minor.width': .5, 'ytick.minor.width': .5, 'legend.frameon': False, 'lines.linewidth': 1.2, 'lines.markersize': 3.8,
    'pdf.fonttype': 42, 'savefig.bbox': 'standard', 'hatch.linewidth': .6, 'figure.constrained_layout.use': True})
def letter(ax, s, x=-0.02, y=1.03): ax.text(x, y, f'({s})', transform=ax.transAxes, ha='right', va='bottom', fontsize=10, fontweight='bold')
def vertex(ax, x, y, label='', r=8, fc='white', ec=INK, off=(0, 0), **k):
    ax.plot(x, y, 'o', ms=r*1.6, mfc=fc, mec=ec, mew=1, zorder=5, clip_on=False)
    if label: ax.text(x+off[0], y+off[1], label, ha='center', va='center', zorder=6, fontsize=k.get('fs', 9), color=k.get('color', INK))
def ground(ax, x, y, dy=.55, w=.16):
    ax.plot([x, x], [y, y-dy], color=GREY, lw=.8, zorder=1)
    for i, f in enumerate((1, .62, .25)): ax.plot([x-w*f, x+w*f], [y-dy-.075*i]*2, color=GREY, lw=.9, zorder=1)

def fig1():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.15), width_ratios=(1.05, 1.25, .95))
    a.axis('off'); a.set_xlim(-.4, 2.4); a.set_ylim(-1.05, 1.25)
    a.plot([0, 1], [0, 0], color=BLUE, lw=2); a.plot([1, 2], [0, 0], color=RED, lw=2, ls=(0, (3, 1.6)))
    for i, q in enumerate((20, 8, 15)):
        ground(a, i, 0); vertex(a, i, 0, str(i+1)); a.annotate('', (i, .2), (i, .72), arrowprops=dict(arrowstyle='-|>', color=INK, lw=.9, mutation_scale=8)); a.text(i, .77, f'$q_{i+1}={q}$', ha='center', va='bottom', fontsize=8)
    a.text(.5, -.2, 'original', color=BLUE, ha='center', va='top', fontsize=8); a.text(1.5, -.2, 'added', color=RED, ha='center', va='top', fontsize=8); letter(a, 'a', .06)
    T, U = np.array([16, 12, 15]), np.array([16.375, 12.75, 13.875]); x = np.arange(3)
    b.axhline(16, color=BLUE, lw=.7, ls=':'); b.axhline(16.375, color=RED, lw=.7, ls=':')
    for i in x: b.annotate('', (i+.12, U[i]), (i-.12, T[i]), arrowprops=dict(arrowstyle='-', color='.7', lw=.8))
    b.plot(x-.12, T, 'o', color=BLUE, label='before'); b.plot(x+.12, U, 's', color=RED, label='after')
    b.set(xticks=x, xticklabels=['1', '2', '3'], xlabel='Vertex', ylabel='Response $T_i$', ylim=(11.3, 17.6), xlim=(-.45, 2.7)); b.set_yticks([12, 13, 14, 15, 16])
    b.text(2.7, 16.47, 'peak 16.375', color=RED, ha='right', va='bottom', fontsize=8); b.text(2.7, 15.92, 'peak 16', color=BLUE, ha='right', va='top', fontsize=8)
    b.legend(loc='upper left', ncols=2, borderaxespad=0, handletextpad=.1, columnspacing=.8, bbox_to_anchor=(0, 1.04)); letter(b, 'b', -.12)
    v = [100*(637.625/641-1), 100*(16.375/16-1)]
    c.bar([0, 1], v, width=.55, color=[SKY, RED], hatch=['///', None], edgecolor='k', linewidth=.6); c.axhline(0, color='k', lw=.7)
    c.text(0, v[0]-.12, f'{v[0]:.2f}%'.replace('-', '\u2212'), ha='center', va='top', fontsize=8); c.text(1, v[1]+.08, f'+{v[1]:.2f}%', ha='center', va='bottom', fontsize=8)
    c.set(xticks=[0, 1], xticklabels=['Energy\n$q^{\\top}T$', 'Peak\n$\\|T\\|_\\infty$'], ylabel='Change (%)', ylim=(-1.2, 2.9), xlim=(-.6, 1.6)); letter(c, 'c', -.12)
    return fig

def fig2():
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.1), height_ratios=(.8, 2)); a.axis('off')
    s = 3; a.set_xlim(-.5, 6.75); a.set_ylim(-1.05, 1.0)
    for j in range(1, 7):
        o = j % 2; a.plot([j-1, j], [0, 0], color=BLUE if o else RED, lw=2, ls='-' if o else (0, (3, 1.6))); a.text(j-.5, .16, f'$\\varepsilon^{{-{2*j}}}$', ha='center', va='bottom', fontsize=8, color=BLUE if o else RED)
    for j in range(7):
        low = j % 2 == 1; ground(a, j, 0, .5, .1); vertex(a, j, 0, f'$v_{j}$', fc='#DDE9F3' if low else 'white', fs=8)
        h = '\\varepsilon' if j % 2 == 0 and j < 6 else f'\\varepsilon^{{-{2*j+1 if j < 6 else 14}}}'
        a.text(j, -.72, f'${h}$', ha='center', va='top', fontsize=8, color=GREY)
        a.text(j, .5, '$\\varepsilon$' if low else '$1$', ha='center', va='bottom', fontsize=8)
    a.text(-.42, .5, '$T$:', ha='right', va='bottom', fontsize=8); a.text(-.42, -.72, '$h$:', ha='right', va='top', fontsize=8, color=GREY); letter(a, 'a', .0, .92)
    d = pd.read_csv(DATA/'D_alternating_paths.csv')
    for s, col, mk in zip((1, 2, 4, 8), (SKY, ORANGE, RED, INK), 'osD^'):
        k = d[(d.s == s) & (d.eps <= .1)].sort_values('eps'); b.loglog(k.eps, k.deficit, color=col, marker=mk, label=f'$\\tau={s}$: limit {1+s}')
        e = np.geomspace(.001, .1, 50); b.loglog(e, s*(s+3)/2*e, color=col, lw=.8, ls=':')
    b.set(xlabel='$\\varepsilon$', ylabel='Distance to the limit, $1+\\tau-\\Gamma$', xlim=(8e-4, .13)); b.legend(loc='lower right', handlelength=2.2, title='Dotted: $\\frac{1}{2}\\tau(\\tau+3)\\,\\varepsilon$', title_fontsize=8); letter(b, 'b', -.03, 1.0)
    return fig

def fig3():
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 5.0), height_ratios=(1.45, 1)); a.axis('off')
    L, M, th = 5, 4, .5; cm = LinearSegmentedColormap.from_list('t', ['#FFFFFF', '#5A9FD4', '#08306B']); lev = {l: [] for l in range(-1, L+M+1)}
    for i in range(L):
        for j in range(M+1): lev[i+j].append((i+j, -i, th**j, i, j))
    lev[-1] = [(-1.0, -2, 0, None, None)]; lev[L+M] = [(L+M+.0, -2, 0, None, None)]
    for l in range(-1, L+M):
        for u in lev[l]:
            for v in lev[l+1]: a.plot([u[0], v[0]], [u[1], v[1]], color=RED, lw=.55, ls=(0, (3, 2)), alpha=.75, zorder=1)
    for i in range(L): a.plot([i, i+M], [-i, -i], color=BLUE, lw=2.2, zorder=2)
    for l in range(L+M):
        for x, y, t, i, j in lev[l]: a.plot(x, y, 'o', ms=8.5, mfc=cm(t), mec=INK, mew=.8, zorder=4)
    for x, s in ((-1, 'k'), (L+M, 'w')): vertex(a, x, -2, f'${s}$', r=7.5, fs=10)
    for i in range(L): a.text(i-.28, -i+.05, f'$i={i}$' if i else '$i=0$', ha='right', va='bottom', fontsize=8, color=BLUE, zorder=3, bbox=dict(fc='w', ec='none', pad=.6))
    a.annotate('', (L+M, -5.05), (1.6, -5.05), arrowprops=dict(arrowstyle='-|>', color=INK, lw=.8, mutation_scale=9)); a.text((L+M+1.6)/2, -5.15, 'level $\\ell=i+j$:  $z_\\ell=\\zeta\\,\\theta^{2\\ell}$ decreases', ha='center', va='top', fontsize=8.5)
    a.text(L+M+.35, .62, 'original branch', color=BLUE, ha='right', va='center', fontsize=8.5); a.text(L+M+.35, .17, 'added edges between levels', color=RED, ha='right', va='center', fontsize=8.5)
    a.set_xlim(-1.35, L+M+.4); a.set_ylim(-5.75, .85)
    ca = a.inset_axes([.015, .085, .2, .035]); g = np.linspace(0, 1, 100)[None]; ca.imshow(g, aspect='auto', cmap=cm, extent=(0, 1, 0, 1)); ca.set_yticks([]); ca.set_xticks([0, 1], ['0', '1']); ca.tick_params(length=2, pad=1, labelsize=8); ca.set_title('$T=\\theta^{\\,j}$', fontsize=8.5, pad=2)
    for s_ in ca.spines.values(): s_.set_visible(True); s_.set_linewidth(.5)
    letter(a, 'a', .0, .95)
    b.axis('off'); b.set_xlim(-3.4, 6.6); b.set_ylim(-1.05, 3.05)
    X, Y = 0, 3.2; U = [(X, 2.3), (X, 1.25), (X, .2)]; V = [(Y, 1.8), (Y, .7)]
    for u in U:
        for v in V: b.plot([u[0], v[0]], [u[1], v[1]], color=RED, lw=1.1, ls=(0, (4, 2)), zorder=1)
    for i, (x, y) in enumerate(U):
        b.annotate('', (x-.2, y), (x-1.0, y), arrowprops=dict(arrowstyle='-|>', color=INK, lw=.9, mutation_scale=8)); vertex(b, x, y, f'$u_{i+1}$', fs=9); b.text(x-1.1, y, f'$y_{{u_{i+1}}}=x_{{u_{i+1}}}+b_{{u_{i+1}}}$', ha='right', va='center', fontsize=8.5)
    for i, (x, y) in enumerate(V):
        vertex(b, x, y, f'$v_{i+1}$', fs=9); b.annotate('', (x+1.0, y), (x+.2, y), arrowprops=dict(arrowstyle='-|>', color=INK, lw=.9, mutation_scale=8)); b.text(x+1.1, y, f'$x_{{v_{i+1}}}\\;\\to\\;y_{{v_{i+1}}}=x_{{v_{i+1}}}+b_{{v_{i+1}}}$', ha='left', va='center', fontsize=8.5)
    b.text(X, 2.83, 'level $\\ell$', ha='center', fontsize=8.5); b.text(Y, 2.83, 'level $\\ell+1$', ha='center', fontsize=8.5)
    b.text(1.6, 2.36, 'current $y_u x_v/\\varphi_\\ell$', color=RED, ha='center', va='bottom', fontsize=8.5)
    b.text(X, -.45, '$\\sum_u y_u=\\varphi_\\ell$', ha='center', va='center', fontsize=9); b.text(Y, -.45, '$\\sum_v x_v=\\varphi_\\ell$', ha='center', va='center', fontsize=9); b.text(1.6, -.95, 'positive if $\\varphi_\\ell>D_{\\ell+1}$', ha='center', va='center', fontsize=8.5, color=RED)
    letter(b, 'b', .0, .92)
    return fig

def fig4():
    fig, m = plt.subplot_mosaic([['a', 'b'], ['d', 'd'], ['c', 'c']], figsize=(W, 6.6), height_ratios=(1.05, .72, 1.1)); a, b, d, c = m['a'], m['b'], m['d'], m['c']
    n = np.geomspace(3, 1e13, 300); e = pd.read_csv(DATA/'A_equal_grounding_best.csv'); k = pd.read_csv(DATA/'K_equal_grounding_growth.csv')
    q = pd.concat([e.rename(columns={'n': 'vertices', 'best_found': 'gamma'})[['vertices', 'gamma']], k[k.vertices > 10][['vertices', 'gamma']]])
    N = np.arange(3, 101); a.plot(N, np.ceil(N/2), color=RED, lw=1.4); a.plot(N, 1+.25*np.log(N), color=BLUE, ls='--', lw=1.4)
    a.text(60, 36, 'adjustable grounding:\n$\\lceil n/2\\rceil$, exact', color=RED, ha='right', va='bottom', fontsize=8); a.text(100, 4.2, 'equal grounding: at most $1+\\frac{1}{4}\\ln n$', color=BLUE, ha='right', va='bottom', fontsize=8)
    a.set(xlabel='Vertices $n$', ylabel='Largest amplification', xlim=(0, 101), ylim=(0, 52)); letter(a, 'a', -.08)
    b.semilogx(n, 1+.25*np.log(n), color=BLUE, ls='--', lw=1.4); b.semilogx(q.vertices, q.gamma, 'o-', color=INK, lw=.9)
    b.text(1e8, 6.2, 'upper bound\n$1+\\frac{1}{4}\\ln n$', color=BLUE, ha='right', va='bottom', fontsize=8); b.text(2e12, 3.05, 'best network\nfound', color=INK, ha='right', va='top', fontsize=8)
    b.set(xlabel='Vertices $n$, equal grounding', ylabel='Amplification', ylim=(.8, 8.6), xlim=(2, 3e13)); b.set_xticks([1e1, 1e4, 1e7, 1e10, 1e13]); b.minorticks_off(); letter(b, 'b', -.08)
    g = pd.read_csv(DATA/'G_joint_regime.csv'); Z = g.pivot(index='s', columns='ln_kappa', values='excess_ratio'); lx = np.array(Z.columns, float)
    im = c.pcolormesh(np.arange(len(lx)+1)-.5, np.arange(len(Z)+1)-.5, np.ma.masked_invalid(Z.values), cmap='cividis', vmin=0, vmax=1, rasterized=True); c.set_facecolor('.9')
    c.plot(np.arange(len(lx)), np.log2(lx/4), color='w', lw=1.8); c.set_ylim(-.5, 14.5); c.set_xlim(-.5, len(lx)-.5)
    xi = [list(lx).index(v) for v in (2, 4, 8, 15, 30, 60, 120, 240, 480)]; c.set_xticks(xi, [f'{lx[i]:.0f}' for i in xi]); yi = range(0, 15, 2); c.set_yticks(yi, ['1', '4', '16', '64', '256', '1024', '4096', '16384'])
    c.set(xlabel='Grounding unevenness $\\ln\\kappa$', ylabel='Added edges $s$'); cb = fig.colorbar(im, ax=c, pad=.02); cb.set_label('Share of the joint bound attained'); cb.outline.set_linewidth(.5)
    c.text(16.9, .9, 'smaller bound: $1+s$', ha='right', fontsize=8.5, color='k'); c.text(8.5, 9.3, 'smaller bound: $1+\\frac{1}{4}\\ln\\kappa$', ha='center', fontsize=8.5, color='w'); c.text(.0, 12.3, 'not shown:\n$\\kappa<2s+1$', fontsize=8, va='center'); letter(c, 'd', -.03)
    z = pd.read_csv(DATA/'E_overlapping_branches.csv'); d.axhline(1, color=INK, ls='--', lw=1); d.semilogx(z.ln_kappa_cap, z.Lg_over_quarter, 'o-', color=RED); y = z[z.LP_over_quarter.notna()]; d.plot(y.ln_kappa_actual, y.LP_over_quarter, 's-', color=GREEN)
    d.text(1e3, .84, 'constructive lower bound, $Lg$', color=RED, fontsize=8.5, va='top'); d.annotate('same networks,\nworst forcing', (52, .6), (220, .42), color=GREEN, fontsize=8.5, va='center', arrowprops=dict(arrowstyle='-', color=GREEN, lw=.6, shrinkB=3)); d.text(1.2e6, 1.03, 'proved limit', ha='right', va='bottom', fontsize=8.5)
    d.set(xlabel='$\\ln\\kappa$ (equal grounding: $\\ln n$)', ylabel='$\\Gamma\\,/\\,(\\frac{1}{4}\\ln\\kappa)$', ylim=(.15, 1.3), xlim=(10, 2e6)); letter(d, 'c', -.03, 1.0)
    return fig

def fig5():
    fig, ax = plt.subplots(3, 3, figsize=(W, 4.75), height_ratios=(.98, 1, 1.15)); q = pd.read_csv(DATA/'regimes.csv'); P = {0: (0, 0), 1: (1.3, 0), 2: (.65, 1.05)}
    gs = ax[0, 0].get_gridspec(); [x.remove() for x in ax[0]]; d = fig.add_subplot(gs[0, :]); d.axis('off'); d.set_xlim(0, 3); d.set_ylim(0, 1)
    box = dict(boxstyle='round,pad=.35', fc='w', ec=INK, lw=.8); arrow = dict(arrowstyle='-|>', color=INK, lw=.9, mutation_scale=9)
    d.text(1.78, .86, 'Is $k_{ij}=\\gamma\\,h_ih_j$ between all blocks?', ha='center', va='center', fontsize=8.5, bbox=box); d.text(1.02, .43, 'Also inside the blocks?', ha='center', va='center', fontsize=8.5, bbox=box)
    for a, b, t, x, y in (((1.4, .74), (1.12, .55), 'yes', 1.17, .66), ((2.2, .74), (2.5, .13), 'no', 2.44, .45), ((.82, .31), (.5, .13), 'yes', .58, .25), ((1.22, .31), (1.5, .13), 'no', 1.44, .25)):
        d.annotate('', b, a, arrowprops=arrow); d.text(x, y, t, ha='center', va='center', fontsize=8.5, color=GREY)
    for x, t, col in ((.5, 'always safe: $t^*=0$', GREEN), (1.5, 'safe for $t\\geq t^*$; $t^*$ depends on $\\Delta L$', '#8A5F00'), (2.5, 'never safe', RED)): d.text(x, .03, t, ha='center', va='center', fontsize=8.5, color=col)
    S = (('uniform', 2, [(0, 1)]), ('eventual', 1, [(0, 1), (1, 2)]), ('never', 1, [(0, 1)]))
    for c, (n, k2, F) in enumerate(S):
        a = ax[1, c]; a.axis('off'); a.set_aspect('equal'); a.set_xlim(-.55, 1.85); a.set_ylim(-.62, 1.4)
        for u, v, w, off in ((0, 2, 1, (-.2, .08)), (1, 2, k2, (.2, .08))):
            bend = .09 if (1, 2) in F and u == 1 else 0; a.plot([P[u][0]-bend, P[v][0]-bend], [P[u][1]-bend*.4, P[v][1]-bend*.4], color=BLUE, lw=2); a.text((P[u][0]+P[v][0])/2+(off[0] if not bend else -.27), (P[u][1]+P[v][1])/2+(off[1] if not bend else -.12), f'${w}$', color=BLUE, ha='center', va='center', fontsize=9)
        for u, v in F:
            bend = .07 if (u, v) == (1, 2) else 0; a.plot([P[u][0]+bend, P[v][0]+bend], [P[u][1]+bend*.4, P[v][1]+bend*.4], color=RED, lw=2, ls=(0, (3, 1.6))); a.text((P[u][0]+P[v][0])/2+(.24 if bend else 0), (P[u][1]+P[v][1])/2+(.12 if bend else .15), '$t$', color=RED, ha='center', va='center', fontsize=10)
        for v in P: vertex(a, *P[v], str(v+1), fs=8.5)
        a.text(P[0][0], -.3, '$h=1$', ha='center', va='top', fontsize=8, color=GREY); a.text(P[1][0], -.3, '$h=2$', ha='center', va='top', fontsize=8, color=GREY); a.text(P[2][0]+.23, P[2][1]+.12, '$h=1$', ha='left', va='center', fontsize=8, color=GREY); letter(a, 'abc'[c], .1, .9)
        b = ax[2, c]; k = q[q.case == n]; b.semilogx(k.t, 100*(k.gamma-1), color=INK, lw=1.5); b.set(xlabel='Strength $t$', ylim=(-.25, 5), xlim=(.01, 1000)); b.set_xticks([.01, 1, 100], ['$10^{-2}$', '$1$', '$10^{2}$']); b.minorticks_off()
        if n == 'eventual': b.axvline(2, color=GREEN, lw=1, ls=':'); b.text(2.6, 2.6, '$t^*=2$', color=GREEN, fontsize=9)
        if c: b.set_yticklabels([])
    ax[2, 0].set_ylabel('Peak increase\n$100(\\Gamma-1)$ (%)'); return fig

def fig6():
    from matplotlib.colors import LightSource
    fig = plt.figure(figsize=(W, 5.15), layout='none'); a = fig.add_axes([.02, .655, .235, .25]); b = fig.add_axes([.40, .60, .37, .37]); cax = fig.add_axes([.79, .60, .022, .37]); c = fig.add_axes([-.045, -.035, .64, .55], projection='3d', computed_zorder=False); e = fig.add_axes([.68, .095, .30, .36])
    a.axis('off'); a.set_xlim(-.3, 1.3); a.set_ylim(-.75, 1.15); a.set_aspect('equal'); P = [(0, 0), (1, 0), (.5, .87)]; a.plot([0, 1], [0, 0], color=BLUE, lw=2)
    for i in (0, 1): a.plot([P[i][0], .5], [P[i][1], .87], color=RED, lw=2, ls=(0, (3, 1.6)))
    a.text(.12, .5, '$a$', color=RED, fontsize=11, ha='center'); a.text(.88, .5, '$b$', color=RED, fontsize=11, ha='center'); a.text(.5, .09, '1', color=BLUE, ha='center', fontsize=9)
    for i, (x, y) in enumerate(P): vertex(a, x, y, str(i+1))
    a.text(.5, -.3, '$h=1$ at all vertices', ha='center', va='top', fontsize=8, color=GREY)
    r = pd.read_csv(DATA/'H_safety_region.csv'); Z = r.pivot(index='b', columns='a', values='gamma'); v = Z.columns.values
    cm = LinearSegmentedColormap.from_list('u', ['#FFF3E6', '#F0A35E', '#8C2D04']); X = np.ma.masked_where(Z.values <= 1, 100*(Z.values-1)); d = v[1]-v[0]; top = X.max()
    im = b.pcolormesh(np.append(v, v[-1]+d)-d/2, np.append(v, v[-1]+d)-d/2, X, cmap=cm, vmin=0, vmax=top, rasterized=True); b.fill_between([1, 3], 1, 3, facecolor='#CFE8DE', edgecolor=GREEN, hatch='///', lw=0, zorder=2); b.plot([1, 1, 3], [3, 1, 1], color=GREEN, lw=1.6, zorder=3)
    b.plot(0, 0, 'o', color=GREEN, ms=6, zorder=5, clip_on=False); b.text(1.5, 2.55, 'safe:\n$a,b\\geq1$', ha='center', va='center', fontsize=8, bbox=dict(fc='#CFE8DE', ec='none', pad=1.5), zorder=4); b.annotate('safe: $a=b=0$', (0, 0), (1.0, .22), fontsize=8, va='center', arrowprops=dict(arrowstyle='-', lw=.7, shrinkB=4))
    b.set(xlabel='Conductance $a$ of edge 13', ylabel='Conductance $b$ of edge 23', xlim=(-d/2, 3), ylim=(-d/2, 3), xticks=[0, 1, 2, 3], yticks=[0, 1, 2, 3]); cb = fig.colorbar(im, cax=cax); cb.set_label('Peak increase (%)'); cb.outline.set_linewidth(.5)
    f = lambda x, y: 50*np.maximum(0, np.maximum(y*(1-x), x*(1-y)))/(3*x*y+5*x+5*y+3); x, y = np.meshgrid(v, v); z = f(x, y); assert np.abs(z-100*(Z.values-1)).max() < 1e-9
    m = (x[:-1, :-1]+x[1:, 1:])/2, (y[:-1, :-1]+y[1:, 1:])/2; col = cm(f(*m)/top); col[(m[0] > 1) & (m[1] > 1)] = (.72, .87, .80, 1); shade = LightSource(azdeg=200, altdeg=60).hillshade(f(*m), vert_exag=.15, dx=d, dy=d); col[..., :3] *= (.86+.14*shade)[..., None]
    c.plot_surface(x, y, z, facecolors=col, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False, rasterized=True, zorder=1)
    for q in range(0, len(v), 10): c.plot(v, np.full_like(v, v[q]), f(v, v[q]), color=INK, lw=.35, alpha=.45, zorder=2); c.plot(np.full_like(v, v[q]), v, f(v[q], v), color=INK, lw=.35, alpha=.45, zorder=2)
    c.plot([3, 1, 1], [1, 1, 3], [0, 0, 0], color=GREEN, lw=1.6, zorder=3); c.text(1.55, 2.45, .1, 'safe', color='#00543F', fontsize=9, ha='center', va='center', zorder=6)
    q = pd.read_csv(DATA/'regimes.csv')
    for n, rho, k, ls, lab in (('ray1', 1, BLUE, '-', '$b=a$'), ('ray0.5', .5, PURPLE, '--', '$b=a/2$')):
        g = q[q.case == n]; b.plot([0, 3], [0, 3*rho], color=k, ls=ls, lw=1.3, zorder=6); b.plot(1/rho, 1, 'o', color=k, ms=4.5, zorder=7); e.plot(g.t, 100*(g.gamma-1), color=k, ls=ls, lw=1.5, label=lab); e.plot(1/rho, 0, 'o', color=k, ms=4.5, zorder=5, clip_on=False)
        t = np.linspace(0, 3, 200); c.plot(t, rho*t, f(t, rho*t)+.05, color=k, ls=ls, lw=1.6, zorder=4); c.plot([1/rho], [1], [.05], 'o', color=k, ms=4.5, zorder=5)
    c.view_init(elev=34, azim=38); c.set_box_aspect((1, 1, .62), zoom=.86); c.set(xlim=(0, 3), ylim=(0, 3), zlim=(0, 9), xticks=[0, 1, 2], yticks=[0, 1, 2, 3], zticks=[0, 3, 6, 9])
    c.set_xlabel('$a$', labelpad=-6); c.set_ylabel('$b$', labelpad=-6); c.set_zlabel('Peak increase (%)', labelpad=-6); c.tick_params(pad=-2)
    for w in (c.xaxis, c.yaxis, c.zaxis): w.pane.set_facecolor((1, 1, 1, 0)); w.pane.set_edgecolor('.75'); w._axinfo['grid'].update(color='.88', linewidth=.4)
    e.set(xlabel='Strength $t=a$', ylabel='Peak increase (%)', xlim=(0, 3), ylim=(0, 3.3), xticks=[0, 1, 2, 3], yticks=[0, 1, 2, 3]); e.legend(loc='upper right', borderaxespad=0, handlelength=2.2); e.text(1.05, .16, '$t^*=1$', color=BLUE, fontsize=8, ha='left', va='bottom'); e.text(2.05, .16, '$t^*=2$', color=PURPLE, fontsize=8, ha='left', va='bottom')
    for s, u, w in (('a', .02, .965), ('b', .315, .965), ('c', .02, .475), ('d', .60, .475)): fig.text(u, w, f'({s})', fontsize=10, fontweight='bold', va='center')
    return fig

def fig7():
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(W, 5.0)); g = pd.read_csv(DATA/'G_chain_vs_kappa.csv'); f = pd.read_csv(DATA/'F_random_networks.csv')
    x = np.linspace(1, 90, 200); a.plot(x, 1+x/4, color=BLUE, ls='--', lw=1.4); a.text(17.5, 7.6, '$1+\\frac{1}{4}\\ln\\kappa$', color=BLUE, ha='right', fontsize=8.5)
    for s, col, mk in zip((1, 2, 4, 8), (SKY, ORANGE, RED, INK), 'osD^'):
        k = g[(g.s == s) & (g.ln_kappa <= 80) & g.gamma_optimized.notna()]; a.axhline(1+s, color='.75', lw=.7, zorder=0); a.plot(k.ln_kappa, k.gamma_optimized, color=col, marker=mk, ms=3.2, lw=1); a.text(84, s+.8 if s < 8 else 8.1, f'$\\tau={s}$', ha='right', va='top', fontsize=8)
    a.set(xlabel='Grounding unevenness $\\ln\\kappa$', ylabel='Amplification of paths', ylim=(.7, 9.9), xlim=(0, 85), yticks=[1, 2, 3, 5, 7, 9]); letter(a, 'a', -.1)
    S = [('gamma', '$\\Gamma$', '#8F8F8F', None), ('B_norm', '$B_{\\mathrm{norm}}$', RED, '----'), ('B_dirichlet', '$B_{\\mathrm{Dir}}$', BLUE, '++++'), ('B_entropy', '$B_{\\mathrm{ent}}$', GREEN, '////'), ('B_green', '$B_{\\mathrm{Green}}$', ORANGE, '....'), ('B_log', '$1+\\frac{1}{4}\\ln\\kappa$', SKY, '\\\\\\\\'), ('B_top', '$1+\\tau$', PURPLE, 'xxxx')]
    for i, r in enumerate(('uniform', 'moderate', 'extreme')):
        for j, (n, l, col, h) in enumerate(S): b.boxplot(f[f.grounding == r][n], positions=[i+(j-3)*.128], widths=.105, whis=(5, 95), showfliers=False, patch_artist=True, medianprops=dict(color='k', lw=1.1), boxprops=dict(facecolor=col, lw=.5, hatch=h), whiskerprops=dict(lw=.6), capprops=dict(lw=.6))
    b.set_yscale('log'); b.set_yticks([1, 2, 5, 10, 50, 100], ['1', '2', '5', '10', '50', '100']); b.minorticks_off(); b.set_xticks(range(3), ['equal', 'moderate', 'extreme']); b.set(xlabel='Grounding of random networks', ylabel='$\\Gamma$ or bound', ylim=(.93, 900), xlim=(-.5, 2.5))
    b.legend(handles=[Patch(facecolor=col, hatch=h, label=l, ec='k', lw=.4) for _, l, col, h in S], ncols=2, loc='upper left', handlelength=1.3, columnspacing=.8, labelspacing=.25, borderaxespad=0); letter(b, 'b', -.1)
    u = f[f.grounding == 'uniform'].groupby('family')[['gamma', 'B_norm', 'B_dirichlet', 'B_entropy', 'B_green', 'B_log']].median().sort_values('gamma'); y = np.arange(len(u))
    for (n, l, col, _), mk in zip(S[:6], 'ovPsD^'): c.plot(u[n], y, mk, color=col, mec='k', mew=.4, ms=5, label=l)
    c.hlines(y, u.gamma, u.B_log, color='.8', lw=.8, zorder=0); c.set_yticks(y, u.index); c.set(xlabel='Median, equal grounding', xlim=(.95, 2.15), ylim=(-.5, 9.3)); c.legend(ncols=2, loc='upper left', handletextpad=.1, columnspacing=.8, labelspacing=.25, borderaxespad=0); letter(c, 'c', -.1)
    f['B_best'] = f[['B_norm', 'B_dirichlet']].min(axis=1)
    for n, l, col, ls in (('B_log', '$1+\\frac{1}{4}\\ln\\kappa$', SKY, '-.'), ('B_entropy', '$B_{\\mathrm{ent}}$', GREEN, '--'), ('B_dirichlet', '$B_{\\mathrm{Dir}}$', BLUE, (0, (5, 1, 1, 1, 1, 1))), ('B_norm', '$B_{\\mathrm{norm}}$', RED, ':'), ('B_best', '$\\min\\{B_{\\mathrm{norm}},B_{\\mathrm{Dir}}\\}$', INK, '-')):
        v = np.sort((f.gamma-1)/(f[n]-1)); d.plot(v, np.arange(1, len(v)+1)/len(v), color=col, ls=ls, lw=1.6, label=l)
    d.set(xlabel='Tightness $(\\Gamma-1)/(B-1)$', ylabel='Share of networks', xlim=(0, 1), ylim=(0, 1.01)); d.legend(loc='lower right', handlelength=2.6); letter(d, 'd', -.1)
    return fig

def fig8():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.75)); q = pd.read_csv(DATA/'J_speed.csv'); q['warm'] = q[['highs_primal_warm_s', 'highs_dual_warm_s']].min(axis=1)
    for r, ls, fill in (('m = 5', '-', True), ('m = n/4', ':', False)):
        k = q[q.regime == r].groupby('n').median(numeric_only=True)
        for n, col, mk in (('highs_primal_cold_s', ORANGE, '^'), ('warm', RED, 's'), ('reduced_s', BLUE, 'o')):
            v = k[n].dropna(); a.loglog(v.index, 1000*v, color=col, marker=mk, ls=ls, mfc=col if fill else 'w', mec=col)
    a.text(240, 1050, 'LP, new\nstart', color='#8A5F00', fontsize=8, va='center'); a.text(12, 9, 'LP, warm\nstart', color=RED, fontsize=8, va='bottom'); a.text(110, .95, 'reduced\nmethod', color=BLUE, fontsize=8, va='center')
    a.plot([], [], '-', color=GREY, marker='o', label='$m=5$'); a.plot([], [], ':', color=GREY, marker='o', mfc='w', label='$m=n/4$'); a.legend(loc='upper left', borderaxespad=0, handlelength=2.4, ncols=2, columnspacing=1)
    a.set(xlabel='Vertices $n$', ylabel='Time for $\\Gamma$ (ms)', ylim=(.2, 9000)); a.set_xticks([10, 100, 1000], ['10', '100', '1000']); letter(a, 'a', -.12)
    e = pd.read_csv(DATA/'J_extreme_weights.csv')
    for n, l, col, mk, ls in (('highs_dual', 'LP, dual form', ORANGE, '^', '--'), ('highs_primal', 'LP, primal form', RED, 's', '--'), ('reduced', 'reduced method', BLUE, 'o', '-'), ('full_subtraction_free', 'full, subtraction-free', GREEN, 'D', '-')):
        v = 100*(e[n].astype(float) > 1e-6).groupby(e.half_range).mean(); b.plot(v.index, v, color=col, marker=mk, ls=ls, label=l)
    b.set(xlabel='$W$, for weights from $10^{-W}$ to $10^{W}$', ylabel='Runs that failed (%)', ylim=(-2, 100), xlim=(0, 31)); b.legend(loc='upper left', borderaxespad=0); letter(b, 'b', -.12)
    return fig

NAMES = {1: 'fig1_paradox', 2: 'fig2_sharpness', 3: 'fig3_branches', 4: 'fig4_growth', 5: 'fig5_regimes', 6: 'fig6_threshold', 7: 'fig7_bounds', 8: 'supplement/figS1_algorithm'}
def draw(i): return globals()[f'fig{i}']()
if __name__ == '__main__':
    for i in ([int(x) for x in sys.argv[1:]] or NAMES): f = draw(i); f.savefig(OUT/f'{NAMES[i]}.pdf', dpi=600, metadata={'CreationDate': None}); plt.close(f); print(NAMES[i])
