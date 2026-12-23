"""Reproduce Fig. 6 of Thermodynamic Irreversibility from Inaccessible Endogenous Quantum Histories.

Run python fig6_free_expansion_revised.py or paste the entire script into a
Jupyter cell. Requires Python 3.8+, NumPy, SciPy and Matplotlib. The sole
output file is fig6_free_expansion_revised.pdf. No input files or caches.

Section VI compares three finite chains. The four-cell record and H_mix are
defined in Sec. V. The Supplementary Material notes on random-phase trace
estimation and simultaneous dilution describe the largest calculation.
Units: hbar = J = k_B = 1. No coarse-grained state replaces the evolved state.
"""
from itertools import combinations
from math import comb, log, prod, sqrt
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D


SYSTEMS = ((8, 2), (20, 3), (40, 4))
DT = 0.3
TIMES = np.arange(101)*DT   # Jt = 0, 0.3, ..., 30
NTRACE = 4
SEED = 20260854             # Original Fig. 6 phase sample for (N,Q) = (40,4)


def endpoint_ratio(N, Q):
    """Panel (c). The ratio uses exact counts, independently of any trajectory.

    D = C(N,Q) and D_left = C(N/2,Q) count configurations at the two
    reference endpoints. D/D_left is also the product of (N-m)/(N/2-m)
    for m = 0,...,Q-1. Compare log(D/D_left) with Q log(2).
    """
    assert N % 2 == 0 and 1 <= Q <= N//2
    return log(comb(N, Q)/comb(N//2, Q)) / (Q*log(2.))


def reference_sequences():
    """Both auxiliary sets in (c) use counting alone. No dynamics is assumed."""
    fixed = [(N, 2) for N in (8, 12, 16, 20, 24, 32, 40, 64, 100, 200)]
    growing = [(2*Q**2, Q) for Q in (5, 10, 20, 40, 80, 160)]
    def series(pairs):
        filling = np.array([2*Q/N for N, Q in pairs])
        ratios = np.array([endpoint_ratio(N, Q) for N, Q in pairs])
        return filling, ratios
    return series(fixed), series(growing)


def chain_and_record(N, Q):
    """Open hard-core chain in a fixed-Q occupation basis.

    A tuple (j1,...,jQ) lists the occupied sites in increasing order, with
    sites numbered from zero. The order also fixes the assignment of the
    random phases for the largest system.
    """
    basis = list(combinations(range(N), Q))
    index = {state: n for n, state in enumerate(basis)}
    dim = len(basis)
    positions = np.asarray(basis)
    assert dim == comb(N, Q) and N % 4 == 0

    # The diagonal interaction in H_mix counts occupied pairs at distances
    # one and two. The interaction energies are V1/J = 1 and V2/J = 0.7.
    diagonal = np.zeros(dim)
    for a, b in combinations(range(Q), 2):
        separation = positions[:, b] - positions[:, a]
        diagonal += (separation == 1) + 0.7*(separation == 2)

    # Move one excitation one site to the right if that site is free. The
    # transpose supplies the reverse hop. Each allowed hop has amplitude -J.
    rows, cols = [], []
    for col, state in enumerate(basis):
        for k, site in enumerate(state):
            target = site+1
            if target == N or target in state:
                continue
            moved = state[:k] + (target,) + state[k+1:]
            rows.append(index[moved])
            cols.append(col)
    right = coo_matrix((-np.ones(len(rows)), (rows, cols)), shape=(dim, dim)).tocsr()
    H = right + right.T
    H.setdiag(diagonal)
    H.sort_indices()

    # Each outcome R contains only the occupation of each of four equal cells.
    ell = N//4
    counts = np.eye(4, dtype=int)[positions//ell].sum(axis=1)
    records, membership = np.unique(counts, axis=0, return_inverse=True)
    membership = membership.ravel()
    omega = np.bincount(membership)
    assert np.array_equal(omega, [prod(comb(ell, int(n)) for n in r) for r in records])
    left = np.flatnonzero(positions[:, -1] < N//2)
    assert len(left) == comb(N//2, Q)
    return H, membership, omega, left


def initial_columns(N, dim, left):
    """Columns have equal weights and start in the left half.

    For N=8 and 20, each column is a different allowed occupation state.
    For N=40, four normalized random-phase vectors estimate the same trace.
    Each has support on all 4,845 allowed configurations. The phase sampling
    is a numerical device, with no noise added during the evolution.
    """
    if N < 40:
        psi = np.zeros((dim, len(left)), complex)
        psi[left, np.arange(len(left))] = 1.
        return psi
    rng = np.random.default_rng(SEED)
    phase = 2*np.pi*rng.random((NTRACE, len(left)))
    psi = np.zeros((dim, NTRACE), complex)
    psi[left, :] = np.exp(1j*phase.T)/sqrt(len(left))
    return psi


def record_at_time(psi, H, membership, omega):
    """Evaluate the entropy and instantaneous rate without time differencing."""
    # Average the probabilities first, then evaluate the entropy of that record.
    prob = np.mean(np.abs(psi)**2, axis=1)
    p = np.bincount(membership, weights=prob)
    assert abs(p.sum()-1.) < 2e-11

    # The Schrodinger equation gives d|psi_j|^2/dt = 2 Re(psi_j* dpsi_j/dt).
    # Summing within cells cancels all contributions from internal hops.
    dpsi = -1j*(H @ psi)
    dprob = 2*np.mean((psi.conj()*dpsi).real, axis=1)
    dp = np.bincount(membership, weights=dprob)
    assert abs(dp.sum()) < 2e-11
    log_density = np.zeros_like(p)
    np.log(p/omega, out=log_density, where=p > 0.)
    # Zero-probability outcomes give zero terms at t=0. The contribution
    # proportional to the sum of the probability derivatives also vanishes.
    return p, -p @ log_density, -dp @ log_density


def trajectory(N, Q):
    """Panels (a,b,d). Propagate the original columns without re-preparing them."""
    H, membership, omega, left = chain_and_record(N, Q)
    psi = initial_columns(N, H.shape[0], left)
    p = np.zeros((len(TIMES), len(omega)))
    entropy = np.zeros(len(TIMES))
    rate = np.zeros(len(TIMES))
    # Short blocks bound memory use. Each new block continues from the full
    # complex amplitudes at the end of the preceding one.
    block = 4 if N == 40 else 5
    generator = -1j*H
    for start in range(0, len(TIMES)-1, block):
        steps = min(block, len(TIMES)-1-start)
        states = expm_multiply(generator, psi, start=0., stop=steps*DT, num=steps+1)
        for k in range(0 if start == 0 else 1, steps+1):
            j = start+k
            p[j], entropy[j], rate[j] = record_at_time(states[k], H, membership, omega)
        psi = states[-1].copy()

    # The reference entropy change concerns the two volumes and is not the
    # largest entropy difference attained on this finite time grid.
    s0 = log(len(left))
    delta_max = log(H.shape[0]/len(left))
    assert abs(entropy[0]-s0) < 1e-11 and abs(rate[0]) < 1e-11
    entropy[0], rate[0] = s0, 0.
    sigma = (entropy-s0)/delta_max
    assert np.max(sigma) <= 1.+1e-11

    # Each chain has its own first-passage window. Both endpoint samples
    # belong to it. The minimum uses all sampled instantaneous derivatives.
    lo = int(np.flatnonzero(sigma >= .10)[0])
    hi = int(np.flatnonzero(sigma >= .90)[0])
    k = lo + int(np.argmin(rate[lo:hi+1]))
    return dict(p=p, entropy=entropy, sigma=sigma, rate=rate, lo=lo, hi=hi, k=k,
                filling=2*Q/N, ratio=endpoint_ratio(N, Q))


def summarize(N, Q, run):
    """Report the window and minimum used in the figure."""
    lo, hi, k = run['lo'], run['hi'], run['k']
    print(f"({N},{Q}): filling = {run['filling']:.2f}, endpoint ratio = {run['ratio']:.4f}, "
          f"primary Jt = {TIMES[lo]:.1f} to {TIMES[hi]:.1f} ({hi-lo+1} samples), "
          f"minimum rate/(k_B J) = {run['rate'][k]:.4f} at Jt = {TIMES[k]:.1f}")


# Vector artwork in points before scaling to a journal column.
W, HEIGHT = 552, 824
INK, RULE = '#111E2B', '#435263'
NAVY, PLUM, TEAL = '#134D86', '#8B3261', '#00655C'
COLORS = (NAVY, PLUM, TEAL)
SYMBOLS = ('o', 's', (3, 0, 180))
STYLES = ('-', (0, (4.2, 1.65)), (0, (3.4, 1.4, 1.1, 1.4)))


def draw_figure(runs):
    """Match the markers across time traces, counting ratios and sampled minima."""
    fig = plt.figure(figsize=(W/72, HEIGHT/72))
    left, right = 99, 537

    def text(x, y, label, size=18, **options):
        fig.text(x/W, 1-y/HEIGHT, label, size=size, ha='center', va='center', **options)

    def marker(ax, x, y, j, size=8.):
        ax.plot(x, y, marker=SYMBOLS[j], ms=size*(1.21 if j == 2 else 1.), mfc=COLORS[j], mec='white',
                mew=.85, ls='none', zorder=5, clip_on=False)

    def axes(letter, top, height, ylabel, ylim, ticks, ticklabels):
        text(10, top+3, '('+letter+')', 20, fontweight='bold')
        ax = fig.add_axes([left/W, 1-(top+height)/HEIGHT, (right-left)/W, height/HEIGHT])
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_yticklabels(ticklabels)
        ax.tick_params(direction='out', length=4, width=1., pad=2, labelsize=18, color=RULE)
        ax.set_ylabel(ylabel, size=19)
        ax.yaxis.set_label_coords((47-left)/(right-left), .5)
        for spine in ax.spines.values():
            spine.set_color(RULE)
            spine.set_linewidth(1.)
        return ax

    text(55, 16, r'$(N,Q)$', 19)
    for j, (N, Q) in enumerate(SYSTEMS):
        x = 119 + j*148
        fig.add_artist(Line2D(np.array([x, x+23, x+46])/W, [1-16/HEIGHT]*3,
                              transform=fig.transFigure, color=COLORS[j],
                              ls=STYLES[j], lw=2.2, markevery=[1], marker=SYMBOLS[j],
                              ms=10. if j == 2 else 8., mec='white', mew=.85))
        text(x+88, 16, rf'$({N},{Q})$', 19)

    a = axes('a', 41, 154, r'$\Sigma_R(t)$', (-.055, 1.075),
             [0., .5, 1.], ['0', '0.5', '1'])
    b = axes('b', 210, 149, r'$\dot S_R/(k_{\rm B}J)$', (-.30, 1.02),
             [-.2, 0., .4, .8], ['−0.2', '0', '0.4', '0.8'])
    for ax in (a, b):
        ax.set_xlim(0., 30.)
        ax.set_xticks(np.arange(0, 31, 5))
    a.tick_params(labelbottom=False)
    b.set_xlabel(r'$Jt$', size=20, labelpad=0)
    a.axhline(1., color=RULE, lw=1.2, ls=(0, (1.4, 2.3)), zorder=1)
    b.axhline(0., color=RULE, lw=1.25, zorder=1)

    # In (a) mark the first sample at or above 90%. In (b) mark the actual
    # minimizer on each interval, which is not assumed to be the last sample.
    a.text(.735, .682, r'Primary windows in $Jt$', transform=a.transAxes,
           ha='center', va='center', size=18)
    for j, run in enumerate(runs):
        lo, hi, k = run['lo'], run['hi'], run['k']
        y = .528 - .154*j
        a.plot([.582], [y], ls='none', marker=SYMBOLS[j], ms=10. if j == 2 else 8.,
               color=COLORS[j], transform=a.transAxes)
        a.text(.735, y, f'{TIMES[lo]:.1f} – {TIMES[hi]:.1f}',
               transform=a.transAxes, ha='center', va='center', size=18, color=COLORS[j])
        for ax, key in [(a, 'sigma'), (b, 'rate')]:
            ax.plot(TIMES, run[key], color=COLORS[j], lw=2.15, ls=STYLES[j])
        marker(a, TIMES[hi], run['sigma'][hi], j)
        marker(b, TIMES[k], run['rate'][k], j)

    # Magnify the late-time rates, keeping the very same samples as in (b).
    inset = fig.add_axes([331/W, 1-286/HEIGHT, 191/W, 69/HEIGHT])
    inset.set_xlim(12., 30.)
    inset.set_ylim(-.072, .116)
    inset.set_xticks([12, 18, 24, 30])
    inset.set_yticks([-.05, 0., .05, .1])
    inset.set_yticklabels(['−0.05', '0', '0.05', '0.10'])
    inset.tick_params(direction='out', pad=2, labelsize=16, width=.9, length=3)
    inset.axhline(0., color=RULE, lw=1.)
    late = TIMES >= 12.
    for j, run in enumerate(runs):
        inset.plot(TIMES[late], run['rate'][late], color=COLORS[j], lw=1.7, ls=STYLES[j])
    for spine in inset.spines.values():
        spine.set_color(RULE)
        spine.set_linewidth(.95)

    c = axes('c', 417, 178, r'$\Delta S_{\rm max}/(Qk_{\rm B}\ln 2)$',
             (.991, 1.129), [1., 1.04, 1.08, 1.12], ['1', '1.04', '1.08', '1.12'])
    c.set_xlim(-.009, .524)
    c.set_xticks([0., .1, .2, .3, .4, .5])
    c.set_xticklabels(['0', '0.1', '0.2', '0.3', '0.4', '0.5'])
    c.set_xlabel(r'Initial filling $Q/L_i$', size=19, labelpad=1)
    c.axhline(1., color=RULE, lw=1.2, ls=(0, (1.4, 2.3)))
    fixed, growing = reference_sequences()
    c.plot(*fixed, color=RULE, lw=1.45, marker='o', ms=4.4, mfc='white',
           label=r'Fixed $Q=2$')
    c.plot(*growing, color=RULE, lw=1.45, ls=(0, (4., 1.6)), marker='o',
           ms=3.1, markeredgewidth=0., mfc=RULE, label=r'$L_i=Q^2$')
    c.legend(loc='upper left', frameon=False, handlelength=2.1, handletextpad=.5,
             borderpad=.1, labelspacing=.24, fontsize=17.5)
    # At filling 0.50 the (8,2) point belongs to the fixed-Q series.
    # At 0.20 the three counts for Q=2,4,5 are distinct. Keep their true
    # abscissae. The Q=5 symbol is just above the Q=4 triangle.
    for j, run in enumerate(runs):
        marker(c, run['filling'], run['ratio'], j, (8.5, 8., 6.6)[j])
        x, y = run['filling'], run['ratio']
        alignment = 'right' if j != 2 else 'left'
        shift = (-.019, -.012, .010)[j]
        c.text(x+shift, y+(.0045 if j == 0 else .0), f"{y:.4f}", ha=alignment, va='center',
               color=COLORS[j], size=17.)

    # The abscissa in (d) identifies finite systems. Avoid fitting or
    # interpolating a rate as a function of system size.
    d = axes('d', 657, 119, r'$\min_{\rm first}\,\dot S_R/(k_{\rm B}J)$',
             (-.022, .355), [0., .15, .30], ['0', '0.15', '0.30'])
    d.set_xlim(-.42, 2.57)
    d.set_xticks(range(len(SYSTEMS)))
    d.set_xticklabels([rf'$({N},{Q})$' for N, Q in SYSTEMS])
    d.set_xlabel(r'$(N,Q)$', fontsize=19, labelpad=1)
    d.axhline(0., color=RULE, lw=1.)
    for j, run in enumerate(runs):
        value = run['rate'][run['k']]
        d.vlines(j, 0., value, color=COLORS[j], lw=1.7)
        marker(d, j, value, j, 9.5)
        d.text(j+.075, value, f'{value:.4f}', ha='left', va='center',
               color=COLORS[j], size=18)
    return fig


def make_fig6(folder=None):
    """Generate only Fig. 6 beside the script or in the notebook's working directory."""
    if folder is None:
        folder = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    dest = Path(folder) / 'fig6_free_expansion_revised.pdf'
    runs = []
    for N, Q in SYSTEMS:
        print(f'Computing Fig. 6 for N = {N}, Q = {Q}...', flush=True)
        run = trajectory(N, Q)
        summarize(N, Q, run)
        runs.append(run)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = next(s for s in ['Liberation Serif', 'STIXGeneral'] if s in fonts)
    style = {'font.family': serif, 'font.size': 18, 'mathtext.fontset': 'stix',
             'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': INK,
             'xtick.color': INK, 'ytick.color': INK, 'text.usetex': False,
             'axes.grid': False, 'figure.autolayout': False, 'path.simplify': False,
             'savefig.transparent': False, 'figure.facecolor': 'white',
             'axes.facecolor': 'white', 'figure.constrained_layout.use': False}
    with plt.rc_context(style):
        fig = draw_figure(runs)
        fig.savefig(dest, bbox_inches='tight', pad_inches=.10,
                    metadata={'Title': 'Figure 6. Free expansion in three interacting hard-core chains',
                              'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    return dest


if __name__ == '__main__':
    print(make_fig6())
