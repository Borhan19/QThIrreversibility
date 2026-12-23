"""Figure 2 of Thermodynamic Irreversibility from Inaccessible Endogenous Quantum Histories.

Run python fig2_history_defect_revised.py or paste the file into a Jupyter cell.
Requires NumPy and Matplotlib. The only output file is fig2_history_defect_revised.pdf.
No project modules, cached data, random samples or network access are needed.

With hbar = J = k_B = 1, the time grid is Jt = 0, 0.1, ..., 30.
Each of the 300 steps starts at t and ends at t + tau. We evolve the initial
ensemble without intermediate measurements. A separate calculation starts
from the representative at each t to predict the next record for comparison.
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
# Numerical tolerance for classifying signs and finding the first positive
# defect. The plots and the bound check use the unthresholded results.
TOL = 1.e-12


def evolution(model):
    """Return all p(t) and the one-step map K for the chosen Hamiltonian."""
    energy, vec = np.linalg.eigh(hamiltonian(model))

    def propagator(t, initial_rows):
        # The real symmetric Hamiltonian gives U(t) = V exp(-i E t) V^T.
        # Indexing rows of V selects the corresponding columns of U(t).
        return (vec * np.exp(-1j * energy * t)) @ initial_rows.T

    # Start with equal weight on each of the 28 pairs of sites 1-8.
    p = np.empty((len(TIMES), len(PI)))
    p[0] = READOUT[:, LEFT].mean(axis=1)
    for k, t in enumerate(TIMES[1:], 1):
        psi = propagator(t, vec[LEFT])
        p[k] = READOUT @ np.mean(np.abs(psi)**2, axis=1)
    assert np.allclose(p.sum(axis=1), 1., atol=2.e-13, rtol=0.)
    p /= p.sum(axis=1, keepdims=True)

    # For the K^(U) of Eq. (3), column R' is obtained by spreading unit weight
    # uniformly over the Omega_R' basis pairs in that cell-count sector.
    # Evolve each pair for tau, then sum probabilities by output sector R.
    U = propagator(TAU, vec)
    K = READOUT @ (np.abs(U)**2) @ (READOUT.T / OMEGA)
    assert np.allclose(K.sum(axis=0), 1., atol=2.e-13, rtol=0.)
    assert np.allclose(K @ PI, PI, atol=2.e-13, rtol=0.)
    return p, K


def entropy(p):
    """Record entropy in k_B units, with the continuous limit 0 log 0 = 0."""
    log_ratio = np.zeros_like(p)
    np.log(p / OMEGA, out=log_ratio, where=p > 0)
    return -(p * log_ratio).sum(axis=-1)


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


def step_data(model):
    """Evaluate the bound and the finite entropy balance from probabilities."""
    p, K = evolution(model)
    before, after = p[:-1], p[1:]
    predicted = (K @ before.T).T
    # Eq. (16). Total variation between true and predicted probabilities.
    eps = 0.5 * np.abs(after - predicted).sum(axis=1)
    # Eq. (15). The difference is piecewise linear and both endpoints are zero.
    # Its maximum on the union of knots equals the largest positive deviation.
    defect = np.array([difference(u, v)[1].max() for u, v in zip(before, after)])
    assert np.all(defect <= eps + 2.e-13)

    S, S_pred = entropy(p), entropy(predicted)
    # Eq. (4). These are finite differences. The subscript mix refers to the prediction
    # from the representative, a construction applicable to either Hamiltonian.
    reference = (S_pred - S[:-1]) / TAU
    correction = (S[1:] - S_pred) / TAU
    total = np.diff(S) / TAU
    assert np.all(reference >= -2.e-13)
    assert np.allclose(reference + correction, total, atol=2.e-13, rtol=0.)
    return dict(p=p, K=K, eps=eps, defect=defect, S=S, reference=reference,
                correction=correction, total=total)


def selected_steps(mix):
    """Select the primary window and the first resolved failure of the order."""
    # S(0)/k_B = log(28) and S_max/k_B = log(120).
    fraction = (mix['S'] - np.log(len(LEFT))) / np.log(len(PAIRS) / len(LEFT))
    lo, hi = (int(np.flatnonzero(fraction >= f)[0]) for f in (0.1, 0.9))
    # Only steps with BOTH endpoints in the primary window enter this slice.
    primary = slice(lo, hi)
    assert np.all(mix['eps'][primary] > TOL)
    assert np.all(mix['defect'][primary] < TOL)
    assert np.all(mix['total'][primary] > 0.)
    assert np.all(0.5 * mix['total'][primary] > mix['reference'][primary])

    k = int(np.flatnonzero(mix['defect'] > TOL)[0])
    x, delta = difference(mix['p'][k], mix['p'][k + 1])
    assert delta.min() < -TOL and delta.max() > TOL and mix['total'][k] > 0.
    j = int(np.argmax(delta))
    # At both times the largest probability per configuration corresponds
    # to both particles in cell 1. The next two outcomes exchange their ranks.
    first_three = {(2, 0, 0, 0), (0, 2, 0, 0), (0, 1, 0, 1)}
    for p in mix['p'][k:k+2]:
        ranked = [RECORDS[i] for i in np.argsort(-p / PI)]
        assert ranked[0] == (2, 0, 0, 0) and set(ranked[:3]) == first_three
    assert np.interp(6/120, x, delta) < -TOL
    assert np.isclose(x[j], 28 / 120)
    assert np.isclose(delta.max(), mix['defect'][k], atol=1.e-14, rtol=0.)
    print(f'Primary window Jt = {TIMES[lo]:.1f} to {TIMES[hi]:.1f} ({hi-lo} steps).')
    print(f"Residual distance: {mix['eps'][primary].min():.4f} to "
          f"{mix['eps'][primary].max():.4f}.")
    print(f"First resolved defect for mixing, Jt = {TIMES[k]:.1f} to {TIMES[k+1]:.1f}.")
    print(f"V_pi = {delta.max():.2e} at x = {round(len(PAIRS)*x[j])}/{len(PAIRS)}; "
          f"epsilon_hist = {mix['eps'][k]:.4f}; "
          f"Delta S_R/k_B = {mix['total'][k]*TAU:+.3e}.")
    print(f"First negative finite entropy change starts at Jt = "
          f"{TIMES[np.flatnonzero(mix['total'] < -TOL)[0]]:.1f}.")
    return lo, hi, k, x, delta


# Vector artwork. Dimensions are in points before scaling to a journal column.
W, H = 546, 682
INK, RULE = '#111E2B', '#435263'
NAVY, TEAL, PLUM = '#134D86', '#00655C', '#8B3261'
ORANGE, GOLD = '#B74116', '#FFC335'
SHADE = '#E3EDF4'


def draw_figure(mix, ret, selection):
    """Align the two time axes. A diamond follows one mixing step across panels."""
    lo, hi, k, x, delta = selection
    starts = TIMES[:-1]
    fig = plt.figure(figsize=(W/72, H/72))

    def axes(left, top, width, height):
        ax = fig.add_axes([left/W, 1-(top+height)/H, width/W, height/H])
        ax.tick_params(direction='in', length=4, width=1., pad=5, labelsize=18)
        for spine in ax.spines.values():
            spine.set_color(RULE)
            spine.set_linewidth(1.)
        return ax

    def text(px, py, value, size=18, **options):
        fig.text(px/W, 1-py/H, value, fontsize=size,
                 va='center', ha='center', **options)

    def label(px, py, letter):
        text(px, py, '(' + letter + ')', 20, weight='bold')

    def key(px, py, handle, value):
        # A separate line sample keeps every label outside the data.
        fig.add_artist(Line2D([px/W, (px+30)/W], [1-py/H]*2,
                              transform=fig.transFigure, **handle))
        fig.text((px+37)/W, 1-py/H, value, fontsize=18,
                 ha='left', va='center')

    def diamond(ax, px, py):
        ax.plot(px, py, marker='D', ms=6.2, mfc=GOLD, mec=INK, mew=1.1,
                lw=0., zorder=10, clip_on=False)

    def callout(ax, annotation):
        ax.plot(.390, .805, marker='D', ms=6.2, mfc=GOLD, mec=INK, mew=1.1,
                lw=0., transform=ax.transAxes)
        ax.text(.419, .805, annotation, va='center', ha='left',
                transform=ax.transAxes, fontsize=18)

    a = axes(74, 38, 456, 134)
    b = axes(74, 218, 456, 137)
    for ax in (a, b):
        ax.set_xlim(0, 30)
        ax.set_xticks(np.arange(0, 31, 5))
        ax.axvspan(TIMES[lo], TIMES[hi], color=SHADE, lw=0., zorder=0)
        ax.axhline(0., color='#8594A2', lw=1., zorder=1)
    a.tick_params(labelbottom=False)
    b.set_xlabel(r'$Jt$', size=20, labelpad=0)
    # (a) A linear axis displays numerical zeros without a logarithmic floor.
    label(18, 16, 'a')
    distance = dict(color=NAVY, lw=2.2)
    order = dict(color=PLUM, lw=2.4, ls=(0, (3.4, 1.65)))
    key(73, 16, distance, r'$\epsilon_{\rm hist}$')
    key(200, 16, order, r'$\mathcal{V}_\pi$')
    fig.add_artist(plt.Rectangle((337/W, 1-23/H), 22/W, 14/H,
                                 transform=fig.transFigure, color=SHADE, lw=0.))
    text(449, 16, 'Primary relaxation')
    a.plot(starts, mix['eps'], **distance)
    a.plot(starts, mix['defect'], **order)
    a.set_ylim(-.0014, .0215)
    a.set_yticks([0., .01, .02], labels=['0', '0.01', '0.02'])
    diamond(a, starts[k], mix['defect'][k])

    callout(a, rf"At $Jt={TIMES[k]:.1f}$, $\mathcal{{V}}_\pi\simeq "
            rf"{mix['defect'][k]*1.e4:.2f}\times 10^{{-4}}$")

    # (b) The total slope is the sum of the reference and the correction.
    label(18, 195, 'b')
    ref = dict(color=TEAL, lw=2.2, ls=(0, (1.3, 1.32)))
    corr = dict(color=ORANGE, lw=2.2, ls=(0, (3.6, 2.4)))
    total = dict(color=NAVY, lw=2.55)
    key(66, 195, ref, r'$\Delta_\tau S_{\rm mix}/\tau$')
    key(225, 195, corr, r'$\Delta_\tau S_{\rm corr}/\tau$')
    key(396, 195, total, r'$\Delta_\tau S_R/\tau$')
    b.plot(starts, mix['total'], **total)
    b.plot(starts, mix['correction'], **corr)
    b.plot(starts, mix['reference'], **ref)
    b.set_ylim(-.098, .614)
    b.set_yticks([0., .2, .4, .6], labels=['0', '0.2', '0.4', '0.6'])
    b.set_ylabel(r'In units of $k_{\rm B}J$', size=18, labelpad=5)
    diamond(b, starts[k], mix['total'][k])

    callout(b, rf"At $Jt={TIMES[k]:.1f}$, $\Delta_\tau S_R/\tau"
            rf"\simeq {mix['total'][k]:.4f}\,k_{{\rm B}}J$")

    # (c) Every step from each Hamiltonian appears, including the origin.
    label(18, 421, 'c')
    c = axes(74, 445, 184, 184)
    for u, color, marker, name, lx in (
            (mix, NAVY, 'o', r'$H_{\rm mix}$', 90),
            (ret, PLUM, 's', r'$H_{\rm ret}$', 198)):
        c.scatter(u['eps'], u['defect'], marker=marker, s=12, lw=.5,
                  edgecolor=color, facecolor=color, alpha=.72, zorder=2)
        fig.add_artist(Line2D([lx/W], [1-421/H], transform=fig.transFigure,
                              marker=marker, ms=7, lw=0, color=color))
        text(lx+37, 421, name, 19)
    c.plot([0, .0245], [0, .0245], ls=(0, (3, 2.5)), lw=1.45, color=RULE)
    c.text(.0081, .0142, r'$\mathcal{V}_\pi=\epsilon_{\rm hist}$', color=RULE,
           fontsize=18, rotation=45, ha='center', va='center', rotation_mode='anchor')
    c.set_xlim(-.0009, .0245)
    c.set_ylim(-.0009, .0245)
    c.set_xticks([0, .01, .02], labels=['0', '0.01', '0.02'])
    c.set_yticks([0, .01, .02], labels=['0', '0.01', '0.02'])
    c.set_xlabel(r'$\epsilon_{\rm hist}$', size=20, labelpad=1)
    c.set_ylabel(r'$\mathcal{V}_\pi$', size=20, labelpad=1)
    diamond(c, mix['eps'][k], mix['defect'][k])

    # (d) The signed separation resolves actual crossings for the marked step.
    label(310, 421, 'd')
    text(435, 421, rf'$Jt={TIMES[k]:.1f}\,\rightarrow\,{TIMES[k+1]:.1f}$', 19)
    d = axes(346, 445, 184, 184)
    d.set_xlim(0., 1.)
    d.set_ylim(-7.3, 1.75)
    d.set_xticks([0., 28/120, .5, 1.], labels=['0', r'$28/120$', '0.5', '1'])
    d.set_yticks([-6, -4, -2, 0])
    d.set_xlabel(r'$x$', size=20, labelpad=1)
    d.set_ylabel(r'$10^3\,\Delta L(x)$', size=19, labelpad=2)
    d.axhline(0., color=RULE, lw=1.)
    y = 1000 * delta
    # Insert the two actual zeros of the linear interpolation for color
    # changes. This leaves the polyline itself unaltered.
    sign_change = np.flatnonzero(y[:-1]*y[1:] < 0)
    zeros = [x[i] - y[i]*(x[i+1]-x[i])/(y[i+1]-y[i]) for i in sign_change]
    grid = np.sort(np.r_[x, zeros])
    vals = np.interp(grid, x, y)
    vals[np.isin(grid, zeros)] = 0.
    for positive, color in [(False, TEAL), (True, PLUM)]:
        side = vals >= 0. if positive else vals <= 0.
        d.fill_between(grid, 0, vals, where=side, color=color, alpha=.15, lw=0)
        d.plot(grid, np.where(side, vals, np.nan), color=color, lw=2.1)
    j = np.argmax(y)
    d.vlines(x[j], d.get_ylim()[0], y[j], color=RULE, ls=(0, (1.4, 2.3)), lw=1.1)
    diamond(d, x[j], y[j])
    xx=6/120; yy=np.interp(xx,x,y)
    d.plot(xx, yy, marker="o", markersize=4.8, mfc=TEAL,mec=TEAL, lw=0., zorder=10)
    d.annotate(r"$6/120$",xy=(xx,yy),xytext=(.49,-1.43),ha="center",va="center",color=TEAL,fontsize=17,arrowprops=dict(arrowstyle="-",lw=1.,color=TEAL,shrinkB=3))
    return fig


def make_fig2_history_defect(folder=None):
    """Write the PDF next to the script or in the notebook's working directory."""
    if folder is None:
        folder = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    dest = Path(folder) / 'fig2_history_defect_revised.pdf'
    mix = step_data('mixing')
    ret = step_data('engineered')
    selection = selected_steps(mix)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = next(s for s in ['Liberation Serif', 'STIXGeneral'] if s in fonts)
    style = {'font.family': serif, 'font.size': 18, 'mathtext.fontset': 'stix',
             'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': INK,
             'xtick.color': INK, 'ytick.color': INK, 'text.usetex': False,
             'axes.grid': False, 'figure.autolayout': False, 'path.simplify': False,
             'savefig.transparent': False, 'figure.facecolor': 'white',
             'axes.facecolor': 'white', 'figure.constrained_layout.use': False}
    with plt.rc_context(style):
        fig = draw_figure(mix, ret, selection)
        fig.savefig(dest, bbox_inches='tight', pad_inches=.04,
                    metadata={'Title': 'Figure 2. Microscopic information, relative majorization and entropy change',
                              'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    return dest


if __name__ == '__main__':
    print(make_fig2_history_defect())
