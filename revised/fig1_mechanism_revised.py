"""Reproduce Fig. 1 of Thermodynamic Irreversibility from Inaccessible Endogenous Quantum Histories.

Run python fig1_mechanism_revised.py, or run this file in a Jupyter cell.
Dependencies: NumPy and Matplotlib. The script writes only fig1_mechanism_revised.pdf.
The two steps compare mixing with engineered return. No cached
simulation or other project files are needed. Units: hbar = J = 1.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


# Basis |a,b>, 1 <= a < b <= N. The sites are numbered as in the paper.
N = 16
PAIRS = list(combinations(range(1, N + 1), 2))
INDEX = {pair: j for j, pair in enumerate(PAIRS)}
LEFT = [j for j, (a, b) in enumerate(PAIRS) if b <= N // 2]


def cell_counts(pair):
    """Return R = (N1,N2,N3,N4) in the four consecutive cells of four sites."""
    cells = [(s - 1) // 4 for s in pair]
    return tuple(cells.count(c) for c in range(4))


# Each column of READOUT maps a microscopic configuration to one outcome.
LABELS = [cell_counts(pair) for pair in PAIRS]
RECORDS = sorted(set(LABELS))
READOUT = np.array([[r == lab for lab in LABELS] for r in RECORDS], float)
OMEGA = READOUT.sum(axis=1).astype(int)
PI = OMEGA / len(PAIRS)
assert READOUT.shape == (10, 120) and len(LEFT) == 28
assert sorted(OMEGA) == [6] * 4 + [16] * 6


def hamiltonian(model):
    """Two hard-core excitations, open ends. H_mix or H_ret in the manuscript."""
    if model not in ('mixing', 'engineered'):
        raise ValueError('Choose mixing or engineered.')
    H = np.zeros((len(PAIRS), len(PAIRS)))
    for i, (a, b) in enumerate(PAIRS):
        # Eq. (17). The two diagonal terms of H_mix count particle pairs at distance
        # one (V1 = J) and two (V2 = 0.7 J). H_ret has no interaction term.
        if model == 'mixing':
            H[i, i] = 1.0 * (b - a == 1) + 0.7 * (b - a == 2)

        # The exchange operators move one excitation across a bond (j,j+1).
        # Each allowed move to the right supplies the reverse move by symmetry.
        for j, target in ((a, (a + 1, b)), (b, (a, b + 1))):
            if j == N or j + 1 in (a, b):
                continue
            # Eq. (19) uses a bond-dependent hopping amplitude.
            Jj = 1.0 if model == 'mixing' else 2 * np.sqrt(j * (N-j)) / N
            k = INDEX[target]
            H[i, k] = H[k, i] = -Jj
    return H


def distributions(model, times):
    """Uninterrupted unitary evolution of the 28 equally weighted left-half pairs."""
    E, V = np.linalg.eigh(hamiltonian(model))
    result = []
    for t in times:
        # Column k is the state evolved from the kth allowed initial pair.
        psi = (V * np.exp(-1j * E * t)) @ V[LEFT, :].T
        p = READOUT @ np.mean(np.abs(psi)**2, axis=1)
        assert np.isclose(p.sum(), 1, rtol=0, atol=1e-12)
        result.append(p / p.sum())
    return result


def lorenz(p):
    """Generalized Lorenz knots. Use integer counts for a common exact x grid."""
    order = np.argsort(-p / PI, kind='stable')
    x = np.r_[0, np.cumsum(OMEGA[order])] / len(PAIRS)
    y = np.r_[0., np.cumsum(p[order])]
    # Independently sum the small upper tail. In panel (d), the last
    # interior difference is much smaller than double precision near unity.
    tail = np.r_[np.cumsum(p[order][::-1])[::-1], 0.]
    y[-1] = tail[0] = 1.
    return x, y, tail


def compare(model, times):
    """Evaluate the signed difference at the union of both sets of knots."""
    p, q = distributions(model, times)
    xp, yp, tp = lorenz(p)
    xq, yq, tq = lorenz(q)
    x = np.union1d(xp, xq)
    y0, y1 = np.interp(x, xp, yp), np.interp(x, xq, yq)
    # Lq - Lp equals (1 - Lp) - (1 - Lq). Use the latter near L = 1.
    delta = np.where(y0 + y1 > 1, np.interp(x, xp, tp) - np.interp(x, xq, tq),
                     y1 - y0)
    assert np.allclose(delta, y1-y0, rtol=0, atol=2e-15)
    assert delta[0] == delta[-1] == 0
    assert np.all(delta[1:-1] < 0) if model == 'mixing' else np.all(delta[1:-1] > 0)
    if model == 'engineered':
        # The highest three ratios at both times describe both excitations
        # in sites 9-16. Their combined probability increases by max(delta).
        right = [i for i, r in enumerate(RECORDS) if r[0] + r[1] == 0]
        for u in (p, q):
            assert set(np.argsort(-u / PI)[:3]) == set(right)
        assert np.isclose(x[np.argmax(delta)], 28 / 120)
        assert np.isclose((q-p)[right].sum(), delta.max(), rtol=0, atol=2e-15)
    change = np.dot(p, np.log(p / OMEGA)) - np.dot(q, np.log(q / OMEGA))
    print(f'{model}, Jt = {times[0]:.1f} to {times[1]:.1f}: '
          f'min = {delta.min():.4f}, max = {delta.max():.4f}, '
          f'V_pi = {max(0., delta.max()):.4f}, entropy change / k_B = {change:+.4f}')
    return (xp, yp), (xq, yq), x, delta


# Figure dimensions are in points before scaling to the journal column.
W, H = 530, 589
INK, MUTED, RULE = '#111E2B', '#394957', '#BBC8CF'
BLUE, RED = '#134D86', '#AE3817'
C = '#00655C'
D = '#8B3261'


def draw_summary(fig):
    """Panels (a) and (b). A vertical arrow applies the same linear map."""
    def text(x, y, s, size=18, **options):
        fig.text(x / W, 1-y / H, s, fontsize=size,
                 va='center', ha='center', **options)

    def line(x1, y1, x2, y2, color=RULE, lw=1.0):
        fig.add_artist(Line2D([x1/W, x2/W], [1-y1/H, 1-y2/H],
                              transform=fig.transFigure, color=color, lw=lw))

    columns = (92, 267, 450)
    for x, name, state, prob in zip(
            columns,
            ('Exact state', 'Representative', 'Unresolved part'),
            (r'$\rho_t$', r'$\mathcal{G}[\rho_t]$', r'$\chi_t$'),
            (r'$p(t+\tau)$', r'$K^{(U)}(\tau)\,p(t)$', r'$r(t,\tau)$')):
        text(x, 15, name, 18)
        text(x, 44, state, 23)
        fig.add_artist(FancyArrowPatch(
            (x/W, 1-61/H), (x/W, 1-85/H), transform=fig.transFigure,
            arrowstyle='-|>', mutation_scale=13, lw=1.5, color=MUTED,
            shrinkA=0, shrinkB=0))
        text(x, 104, prob, 22)
    for y, letter in ((44, '(a)'), (104, '(b)')):
        text(16, y, letter, 19, weight='bold')
        text(172, y, r'$=$', 22)
        text(365, y, r'$+$', 22)
    line(2, 128, W-2, 128)
    line(2, 179, W-2, 179)
    line(134, 135, 134, 172)
    line(308, 135, 308, 172)
    text(68, 153, r'$K^{(U)}(\tau)\pi=\pi$', 20)
    text(221, 153, r'$\left.\partial_\tau K^{(U)}(\tau)\right|_{\tau=0}=0$', 20)
    text(418, 153, r'$\lim_{\tau\to0^+}\,r(t,\tau)/\tau=\dot p(t)$', 20)


def draw_comparison(fig, col, times, data):
    """Panels (c,d). Shared x and y scales in each row, with the same sign convention."""
    (xp, yp), (xq, yq), x, delta = data
    left, width = (77 if col == 0 else 315), 202
    color = (C, D)[col]
    title = ('(c)  Mixing', '(d)  Engineered return')[col]
    center = (left + width / 2) / W
    fig.text(center, 1-201/H, title, size=19, weight='bold', ha='center', va='center')
    fig.text(center, 1-227/H, rf'$Jt={times[0]:.1f}\,\rightarrow\,{times[1]:.1f}$',
             size=18, ha='center', va='center')

    top = fig.add_axes([left/W, 1-399/H, width/W, 149/H])
    gap = fig.add_axes([left/W, 1-530/H, width/W, 111/H])
    for ax in (top, gap):
        ax.set_xlim(0, 1)
        ax.set_xticks([0., .25, .5, .75, 1.])
        ax.set_xticklabels(['0', '', '0.5', '', '1'])
        ax.tick_params(direction='in', labelsize=18, length=4, width=1., pad=6)
        for s in ax.spines.values():
            s.set_color(MUTED)
            s.set_linewidth(1.)
        ax.tick_params(labelleft=(col == 0))
    top.tick_params(labelbottom=False)
    top.set_ylim(0, 1.025)
    top.set_yticks([0, .5, 1], labels=['0', '0.5', '1'])
    top.plot([0, 1], [0, 1], color='#7E8A95', lw=1.4, ls=(0,(1.5,2.4)))
    top.plot(xp, yp, color=BLUE, lw=2.6, label=r'$t$')
    top.plot(xq, yq, color=RED, lw=2.1, ls=(0,(4,2.1)), label=r'$t+\tau$')
    top.legend(loc='lower right', frameon=False, handlelength=1.65,
               handletextpad=.38, borderaxespad=.35, labelspacing=.24,
               borderpad=0, fontsize=18)

    gap.set_ylim(-.024, .024)
    gap.set_yticks([-.02, 0, .02], labels=['−0.02', '0', '0.02'])
    gap.axhline(0, color=MUTED, lw=1.15)
    gap.fill_between(x, 0, delta, color=color, alpha=.13, lw=0)
    gap.plot(x, delta, color=color, lw=2.3)
    j = np.argmax(abs(delta))
    gap.plot(x[j], delta[j], 'o', ms=6.5, color=color, mec='white', mew=.8, zorder=5)
    label = r'$\min\,\Delta L$' if col == 0 else r'$\max\,\Delta L$'
    gap.text(.52, .77 if col == 0 else .22,
             label + rf'$={delta[j]:+.4f}$', transform=gap.transAxes, ha='center',
             va='center', color=color, fontsize=18)
    gap.set_xlabel(r'$x$', fontsize=20, labelpad=0)
    if col == 0:
        top.set_ylabel(r'$L_p^\pi(x)$', size=20, labelpad=6)
        gap.set_ylabel(r'$\Delta L(x)$', size=20, labelpad=2)


def make_fig1_mechanism(folder=None):
    """Write the one figure PDF to the given folder or beside this script."""
    if folder is None:
        folder = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    dest = Path(folder) / 'fig1_mechanism_revised.pdf'
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = next(s for s in ['Liberation Serif', 'STIXGeneral'] if s in fonts)
    style = {'font.family': serif, 'font.size': 18, 'mathtext.fontset': 'stix',
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'text.color': INK,
             'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
             'text.usetex': False, 'axes.grid': False, 'figure.autolayout': False,
             'savefig.transparent': False, 'figure.facecolor': 'white',
             'axes.facecolor': 'white', 'figure.constrained_layout.use': False}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(W/72, H/72))
        draw_summary(fig)
        # Original time selection: first panel near 55 percent of the entropy
        # rise, second panel at the largest defect on the Jt = 0:0.1:30 grid.
        for col, (model, times) in enumerate([('mixing', (2.5, 2.6)),
                                              ('engineered', (11.8, 11.9))]):
            draw_comparison(fig, col, times, compare(model, times))
        fig.savefig(dest, bbox_inches='tight', pad_inches=.03,
                    metadata={'Title': 'Figure 1. Microscopic information and changes in the thermodynamic record',
                              'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    return dest


if __name__ == '__main__':
    print(make_fig1_mechanism())
