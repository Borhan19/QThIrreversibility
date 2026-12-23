"""Figure 3 of Thermodynamic Irreversibility from Inaccessible Endogenous Quantum Histories.

Run python fig3_mixing_vs_return_revised.py or paste this file into a Jupyter cell.
Requires NumPy and Matplotlib. The only output file is fig3_mixing_vs_return_revised.pdf.
No project modules, cached files, random sampling or network access are required.

Units: hbar = J = k_B = 1. Both Hamiltonians act on the same initial mixture.
Panels (a), (b) and (d) are evaluated directly at each time. The exact mirror
and recurrence times supplement the regular grid for these panels. In (c) each of
the original 300 intervals has duration J*tau = 0.1. No observation or
state replacement is performed between times.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D


# Basis |a,b>, 1 <= a < b <= N. The sites are numbered as in the paper.
N = 16
PAIRS = list(combinations(range(1, N + 1), 2))
INDEX = {pair: j for j, pair in enumerate(PAIRS)}
LEFT = [j for j, (a, b) in enumerate(PAIRS) if b <= N // 2]


def cell_counts(pair):
    """Return R = (N1,N2,N3,N4) in four consecutive cells of four sites."""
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
    """H_mix or H_ret of Sec. V, with open ends in the two-excitation sector."""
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


TAU = 0.1
TIMES = np.arange(301) * TAU
MIRROR = np.pi * N / 4
RECURRENCE = 2 * MIRROR
PLOT_TIMES = np.sort(np.r_[TIMES, MIRROR, RECURRENCE])
GRID = np.searchsorted(PLOT_TIMES, TIMES)
AT_MIRROR, AT_RETURN = np.searchsorted(PLOT_TIMES, [MIRROR, RECURRENCE])
S0, SMAX = np.log(len(LEFT)), np.log(len(PAIRS))


def lorenz_knots(p):
    """Order the ten outcomes anew for each p, by decreasing p_R/pi_R."""
    order = np.argsort(-p / PI, kind='stable')
    # Count pairs using integers before dividing by 120 to avoid nearly
    # duplicate horizontal coordinates for different orderings.
    x = np.r_[0, np.cumsum(OMEGA[order])] / len(PAIRS)
    y = np.r_[0., np.cumsum(p[order])]
    tail = np.r_[np.cumsum(p[order][::-1])[::-1], 0.]
    y[-1] = tail[0] = 1.
    return x, y, tail


def difference(p, q):
    """Signed Lorenz difference L_q - L_p on the union of their knots."""
    xp, yp, tp = lorenz_knots(p)
    xq, yq, tq = lorenz_knots(q)
    x = np.union1d(xp, xq)
    a, b = np.interp(x, xp, yp), np.interp(x, xq, yq)
    # Near one, sum from the right to retain small tail differences.
    delta = np.where(a + b > 1., np.interp(x, xp, tp) - np.interp(x, xq, tq), b - a)
    assert delta[0] == delta[-1] == 0.
    return x, delta


def instantaneous(H, psi):
    """Compute entropy, its derivative and the two terms in the current balance.

    Each column of psi started from one left-half pair of sites. The initial
    weights are all equal. The entropy is computed from the averaged outcome
    probabilities, not averaged over the entropies of the individual columns.
    """
    p = READOUT @ np.mean(np.abs(psi)**2, axis=1)
    assert abs(p.sum() - 1.) < 2.e-13
    # At t=0 and at the two exact returns, unoccupied outcomes have zero
    # current. The corresponding limiting entropy and rate terms vanish.
    ell = np.zeros_like(p)
    np.log(p / OMEGA, out=ell, where=p > 0)
    S = -p @ ell

    # Panel (b). Use the Schrodinger equation, not differences of entropies.
    dpsi = -1j * (H @ psi)
    dprob = 2 * np.mean((psi.conj() * dpsi).real, axis=1)
    dp = READOUT @ dprob
    rate = -dp @ ell

    # Panel (d). J[R,R'] is the probability current from sector R' to R.
    # H[i,j] * rho[j,i] is summed over basis pairs i in R and j in R'.
    # The representative is diagonal here, so all off-block elements of
    # rho already equal those of chi. Aggregate currents BEFORE taking signs.
    rho = (psi @ psi.conj().T) / psi.shape[1]
    flows = 2 * (H * rho.T).imag
    current = READOUT @ flows @ READOUT.T
    np.fill_diagonal(current, 0.)
    assert np.allclose(current.sum(axis=1), dp, atol=2.e-13, rtol=0.)
    assert np.allclose(current, -current.T, atol=2.e-13, rtol=0.)
    affinity = ell[None, :] - ell[:, None]
    # One contribution per unordered pair, as in the main-text balance.
    terms = np.triu(current * affinity, k=1)
    spread = np.maximum(terms, 0.).sum()
    ret = np.maximum(-terms, 0.).sum()
    assert abs(rate - (spread - ret)) < 2.e-13
    return p, S, rate, spread, ret, terms


def trajectory(model):
    """Direct unitary propagation in the 120-dimensional two-excitation sector."""
    H = hamiltonian(model)
    energy, vec = np.linalg.eigh(H)
    initial = np.eye(len(PAIRS))[:, LEFT]
    reflected = np.array([INDEX[(N+1-b, N+1-a)] for a, b in PAIRS])
    mirror_map = np.eye(len(PAIRS))[:, reflected]
    identity = np.eye(len(PAIRS))

    records = []
    for t in PLOT_TIMES:
        vt = vec * np.exp(-1j * energy * t)
        psi = vt @ vec[LEFT].T
        if t == 0:
            psi = initial
        elif model == 'engineered' and t in (MIRROR, RECURRENCE):
            # Verify the full propagator at the two analytic times up to
            # one global phase. Use the exact map to avoid spurious tiny
            # populations in empty sectors when taking logarithms.
            U = vt @ vec.T
            target = mirror_map if t == MIRROR else identity
            phase = np.vdot(target, U) / len(PAIRS)
            assert abs(abs(phase) - 1.) < 2.e-13
            assert np.allclose(U, phase * target, rtol=0., atol=2.e-13)
            psi = target[:, LEFT]
        records.append(instantaneous(H, psi))

    p, entropy, rate, spread, ret, terms = map(np.asarray, zip(*records))
    # A hop across one of the three cell boundaries changes the record.
    # The second excitation can be in any of four cells: 3 x 4 = 12 pairs.
    couples = np.triu((READOUT @ np.abs(H) @ READOUT.T) > 0, k=1)
    assert np.count_nonzero(couples) == 12
    # Panel (a). S0 = ln(28), Smax = ln(120). The latter is the multiplicity
    # bound, not a maximum fitted to either time series.
    normalized = (entropy - S0) / (SMAX - S0)
    assert abs(normalized[0]) < 2.e-13
    if model == 'engineered':
        assert np.allclose(normalized[[AT_MIRROR, AT_RETURN]], 0., atol=2.e-13)
        assert np.allclose(p[AT_RETURN], p[0], atol=2.e-13)
        assert np.isclose(p[AT_MIRROR, [r[0]+r[1] == 0 for r in RECORDS]].sum(), 1.)

    # Panel (c). The maximum positive Lorenz difference is realized at a
    # knot of at least one of the curves. The common endpoints give zero.
    regular = p[GRID]
    defect = np.array([difference(u, v)[1].max()
                       for u, v in zip(regular[:-1], regular[1:])])
    change = np.diff(entropy[GRID])
    assert len(defect) == 300 and len(change) == 300
    return dict(p=p, entropy=entropy, normalized=normalized, rate=rate,
                spread=spread, ret=ret, defect=defect, change=change,
                pair_terms=terms[:, couples])


def summarize(mix, eng):
    """Locate first-passage times and extrema on the original sampling grid."""
    window = []
    for name, run in (('H_mix', mix), ('H_ret', eng)):
        values = run['normalized'][GRID]
        a, b = [np.flatnonzero(values >= q)[0] for q in (0.1, 0.9)]
        window.append((a, b))
        print(f'{name}: primary window Jt = {TIMES[a]:.1f} to {TIMES[b]:.1f}.')
        assert np.all(run['rate'][GRID[a:b+1]] > 0)
        assert np.max(run['defect'][a:b]) < 1.e-12
        if name == 'H_mix':
            j = b + np.argmin(values[b:])
            print(f'Lowest sampled normalized entropy from t90 onward: '
                  f'{values[j]:.4f} at Jt = {TIMES[j]:.1f}.')
    assert window[0] == window[1]
    k = int(np.argmax(eng['defect']))
    m = int(np.argmin(eng['change']))
    print(f"Engineered: largest V_pi = {eng['defect'][k]:.4f} "
          f"over Jt = {TIMES[k]:.1f} to {TIMES[k+1]:.1f}.")
    print(f"Most negative finite change / k_B = {eng['change'][m]:.4e} "
          f"over Jt = {TIMES[m]:.1f} to {TIMES[m+1]:.1f}.")
    j = GRID[k]
    print(f"Instantaneous values at Jt = {TIMES[k]:.1f}, in k_B J:")
    for name, run in (('H_mix', mix), ('H_ret', eng)):
        print(f"  {name}: spread = {run['spread'][j]:.4f}, "
              f"return = {run['ret'][j]:.4f}, rate = {run['rate'][j]:+.4f}.")
        # Counts describe this particular instant. The entropy rate depends
        # on the magnitudes as well as the signs of these twelve terms.
        contributions = run['pair_terms'][j]
        print(f"    Coupled macrostate pairs: {np.sum(contributions>0)} increase, "
              f"{np.sum(contributions<0)} decrease the entropy.")
    return window[0], k


# Vector artwork in points before scaling to a journal column.
W, H = 552, 661
INK, RULE = '#111E2B', '#435263'
NAVY, PLUM, SHADE = '#134D86', '#8B3261', '#E3EDF4'
STYLE = (dict(color=NAVY, lw=2.4), dict(color=PLUM, lw=2.3, ls=(0, (3.4, 1.65))))


def draw_figure(mix, eng, window, k):
    """Align the same time range across all panels. The two markers identify
    both trajectories at the start of the largest engineered defect."""
    fig = plt.figure(figsize=(W/72, H/72))
    lo, hi = window

    def text(px, py, value, size=18, **options):
        fig.text(px/W, 1-py/H, value, fontsize=size,
                 va='center', ha='center', **options)

    def series_key(px, name, style, marker):
        fig.add_artist(Line2D([px/W, (px+42)/W], [1-16/H]*2,
                              transform=fig.transFigure, **style))
        fig.add_artist(Line2D([(px+21)/W], [1-16/H], transform=fig.transFigure,
                              lw=0., ms=7.6, marker=marker, mfc=style['color'],
                              mec='white', mew=.8))
        fig.text((px+50)/W, 1-16/H, name, fontsize=18, ha='left', va='center')

    series_key(9, 'Mixing', STYLE[0], 'o')
    series_key(144, 'Engineered return', STYLE[1], 's')
    fig.add_artist(plt.Rectangle((365/W, 1-23/H), 22/W, 14/H,
                                 transform=fig.transFigure, color=SHADE, lw=0.))
    text(466, 16, 'Primary relaxation')

    def axis(letter, top, height, ylabel, ylim, ticks, ticklabels):
        ax = fig.add_axes([86/W, 1-(top+height)/H, 449/W, height/H])
        text(17, top+7, '(' + letter + ')', 19, weight='bold')
        ax.set_xlim(0, 30)
        ax.set_ylim(*ylim)
        ax.set_xticks([0., 5., 10., MIRROR, 15., 20., RECURRENCE, 30.],
                      labels=['0', '5', '10', r'$4\pi$', '15', '20', r'$8\pi$', '30'])
        ax.set_yticks(ticks, labels=ticklabels)
        ax.set_ylabel(ylabel, fontsize=20)
        ax.yaxis.set_label_coords(-.115, .5)
        ax.tick_params(direction='in', length=4, width=1., pad=5, labelsize=18,
                       labelbottom=letter == 'd')
        for s in ax.spines.values():
            s.set_color(RULE)
            s.set_linewidth(1.)
        ax.axvspan(TIMES[lo], TIMES[hi], color=SHADE, lw=0., zorder=0)
        ax.axhline(0., color='#8997A3', lw=1., zorder=1)
        for t in (MIRROR, RECURRENCE):
            ax.axvline(t, color='#7D8B97', lw=1.35, ls=(0, (1.4, 2.15)), zorder=1)
        return ax

    a = axis('a', 39, 133, r'$\Sigma_R(t)$', (-.065, 1.075), [0., .5, 1.], ['0', '0.5', '1'])
    b = axis('b', 185, 140, r'$\dot S_R/(k_{\rm B}J)$',
             (-.656, .656), [-.5, 0., .5], ['−0.5', '0', '0.5'])
    c = axis('c', 338, 123, r'$\mathcal{V}_\pi$',
             (-.00175, .024), [0., .01, .02], ['0', '0.01', '0.02'])
    d = axis('d', 474, 133, r'$\sigma_{\rm ret}/(k_{\rm B}J)$',
             (-.038, .654), [0., .3, .6], ['0', '0.3', '0.6'])
    d.set_xlabel(r'$Jt$', size=20, labelpad=1)
    for ax, key in [(a, 'normalized'), (b, 'rate'), (c, 'defect'), (d, 'ret')]:
        # Only the finite-step defect uses the 300 starting times. The other
        # panels use the instantaneous time grid with both exact returns.
        grid = TIMES[:-1] if ax is c else PLOT_TIMES
        j = k if ax is c else GRID[k]
        for data, style, marker in zip((mix, eng), STYLE, ('o', 's')):
            ax.plot(grid, data[key], **style)
            ax.plot(grid[j], data[key][j], marker=marker, ms=7.4, mfc=style['color'],
                    mec='white', mew=.8, lw=0., zorder=5)

    for t, name in [(MIRROR, 'Mirror'), (RECURRENCE, 'Recurrence')]:
        a.annotate(name, xy=(t, .0), xytext=(t-4.9, .215),
                   ha='center', va='center', fontsize=18, color=INK,
                   arrowprops=dict(arrowstyle='->', color=RULE, lw=1.15,
                                   shrinkA=3, shrinkB=4, mutation_scale=11))
    c.annotate(rf'$Jt={TIMES[k]:.1f}$', xy=(TIMES[k], eng['defect'][k]),
               xytext=(7.15, .020), fontsize=18, ha='center', va='center', color=INK,
               arrowprops=dict(arrowstyle='->', color=RULE, lw=1.15, shrinkA=3,
                               shrinkB=5, mutation_scale=11))
    # At column width the small positive blue return contribution in (d)
    # would look like zero. Label both instantaneous quantities at this time.
    for ax, metric, run, style, px, py in [
            (b, 'rate', mix, STYLE[0], 8.15, .388),
            (b, 'rate', eng, STYLE[1], 7.1, -.517),
            (d, 'ret', mix, STYLE[0], 15.62, .225),
            (d, 'ret', eng, STYLE[1], 7.45, .511)]:
        value = run[metric][GRID[k]]
        value_label = f'{value:+.4f}' if metric == 'rate' else f'{value:.4f}'
        ax.annotate('$' + value_label + '$', xy=(TIMES[k], value), xytext=(px, py),
                   fontsize=18, ha='center', va='center', color=style['color'],
                   arrowprops=dict(arrowstyle='->', color=style['color'], lw=1.1,
                                   shrinkA=2., shrinkB=4.5, mutation_scale=10))
    return fig


def make_fig3_mixing_vs_return(folder=None):
    """Write the figure beside the script or in the notebook's working directory."""
    if folder is None:
        folder = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    dest = Path(folder) / 'fig3_mixing_vs_return_revised.pdf'
    mix = trajectory('mixing')
    eng = trajectory('engineered')
    window, k = summarize(mix, eng)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = next(s for s in ['Liberation Serif', 'STIXGeneral'] if s in fonts)
    style = {'font.family': serif, 'font.size': 18, 'mathtext.fontset': 'stix',
             'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': INK,
             'xtick.color': INK, 'ytick.color': INK, 'text.usetex': False,
             'axes.grid': False, 'figure.autolayout': False, 'path.simplify': False,
             'savefig.transparent': False, 'figure.facecolor': 'white',
             'axes.facecolor': 'white', 'figure.constrained_layout.use': False}
    with plt.rc_context(style):
        fig = draw_figure(mix, eng, window, k)
        fig.savefig(dest, bbox_inches='tight', pad_inches=.04,
                    metadata={'Title': 'Figure 3. Mixing and engineered thermodynamic return',
                              'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    return dest


if __name__ == '__main__':
    print(make_fig3_mixing_vs_return())
