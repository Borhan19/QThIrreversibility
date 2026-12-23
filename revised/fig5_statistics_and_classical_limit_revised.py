"""Figure 5 of Thermodynamic Irreversibility from Inaccessible Endogenous Quantum Histories.

Run python fig5_statistics_and_classical_limit_revised.py or paste the file into a
Jupyter cell. Requires Python 3.8+, NumPy and Matplotlib. The only output is
fig5_statistics_and_classical_limit_revised.pdf. No input files or caches.

Section VI and Supplementary Note 9 compare two reference distributions. Each gives
equal weight to all allowed microscopic configurations within its available
volume. This figure requires counting those configurations, with no simulation
of the intervening dynamics.
"""
from math import comb, fsum, isclose, log, log1p
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


def entropy_per_particle(Q, Li, Lf, *, hard_core):
    """Return Delta S_R/(Q k_B) from the exact integer multiplicities.

    Li and Lf count sites of equal volume. The hard-core constraint permits
    at most one particle per site. The unrestricted bosonic count includes
    every nonnegative occupation tuple with sum Q.
    """
    if not (1 <= Q <= Li < Lf):
        raise ValueError('This comparison requires 1 <= Q <= Li < Lf.')
    if hard_core:
        initial, final = comb(Li, Q), comb(Lf, Q)
    else:
        initial, final = comb(Li+Q-1, Q), comb(Lf+Q-1, Q)
    value = log(final/initial) / Q

    # Check independently using the product of Q factors (Lf +/- m)/(Li +/- m).
    # Subtracting m gives the hard-core count, adding m the bosonic count.
    sign = -1 if hard_core else 1
    check = fsum(log1p((Lf-Li)/(Li+sign*m)) for m in range(Q)) / Q
    assert isclose(value, check, rel_tol=2e-14)
    return value


def comparison(points):
    """Each point is a tuple (Q, Li, Lf). Keep both series in the same order."""
    hc = np.array([entropy_per_particle(*p, hard_core=True) for p in points])
    bos = np.array([entropy_per_particle(*p, hard_core=False) for p in points])
    classical = np.array([log(Lf/Li) for Q, Li, Lf in points])
    # All plotted cases have Q > 1 and Lf > Li. For Q = 1 the three agree.
    assert np.all(hc > classical) and np.all(bos < classical)
    return hc, bos, classical


def statistics_limit_data():
    """Reproduce the two sets of points used in the original Fig. 5."""
    # (a) Lf = 2 Li, Q = M, Li = M^2, M = 2,...,40. Increasing Q reduces
    # the initial filling 1/Q. The plotted quantity is normalized by ln 2.
    Q_values = np.arange(2, 41)
    doubling = [(Q, Q**2, 2*Q**2) for Q in range(2, 41)]
    hc, bos, classical = comparison(doubling)
    hc_ratio = hc/classical
    boson_ratio = bos/classical
    assert np.all(np.diff(hc_ratio) < 0.) and np.all(np.diff(boson_ratio) > 0.)

    # (b) Keep the initial filling 8/400 fixed. Vary only the final volume.
    Q, Li = 8, 400
    final_sites = [500, 600, 800, 1200, 1600]
    ratios = np.array(final_sites, dtype=float)/Li
    h, b, reference = comparison([(Q, Li, Lf) for Lf in final_sites])
    return dict(M=Q_values, rho=1./Q_values, hc_ratio=hc_ratio, boson_ratio=boson_ratio,
                lambdas=ratios, ln_lambda=reference, general_hc=h, general_boson=b)


def summarize(data):
    """Print the values quoted in the text and all five comparisons in (b)."""
    print('(a) Doubling the volume, Delta S_R/(Q k_B ln 2)')
    for j in (0, -1):
        print(f"Q = {data['M'][j]:2d}, Q/Li = {data['rho'][j]:.4f}, "
              f"hard-core = {data['hc_ratio'][j]:.4f}, bosons = {data['boson_ratio'][j]:.4f}")
    print('(b) Fixed Q = 8, Li = 400, entropy change per particle in units of k_B')
    print('Lf/Li   Hard-core   Bosons   Classical   HC minus classical   B minus classical')
    for ratio, h, b, ref in zip(data['lambdas'], data['general_hc'],
                                data['general_boson'], data['ln_lambda']):
        print(f'{ratio:5.2f}    {h:7.4f}   {b:7.4f}     {ref:7.4f}           '
              f'{h-ref:+.4f}             {b-ref:+.4f}')


# Vector artwork in points before scaling to a journal column.
W, HEIGHT = 552, 657
INK, RULE = '#111E2B', '#435263'
NAVY, PLUM = '#134D86', '#8B3261'


def draw_figure(data):
    """Retain the two original comparisons and resolve the overlap in (b)."""
    fig = plt.figure(figsize=(W/72, HEIGHT/72))
    left, right = 95, 531

    def text(x, y, label, size=18, **options):
        fig.text(x/W, 1-y/HEIGHT, label, fontsize=size,
                 va='center', ha='center', **options)

    hard = dict(color=NAVY, marker='o', markerfacecolor='white', markeredgewidth=1.65,
                markersize=7, lw=2.1, zorder=3)
    bose = dict(color=PLUM, marker='s', markeredgewidth=.75, markersize=6.2,
                lw=2.1, zorder=4)
    classical = dict(color=INK, ls=(0, (1.3, 2.0)), lw=1.9, zorder=2)

    for x, label, style in [(21, 'Hard-core', hard), (209, 'Bosons', bose),
                            (378, 'Classical', classical)]:
        fig.add_artist(Line2D(np.array([x, x+20, x+40])/W, [1-16/HEIGHT]*3,
                              markevery=[1], transform=fig.transFigure, **style))
        fig.text((x+49)/W, 1-16/HEIGHT, label, fontsize=19, va='center')

    def axis(top, height, ylabel, ylim, yticks, ylabels, xlim, xticks, xlabels):
        ax = fig.add_axes([left/W, 1-(top+height)/HEIGHT, (right-left)/W, height/HEIGHT])
        ax.set_xscale('log')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(direction='out', length=4, width=1., pad=3, labelsize=18, color=RULE)
        ax.set_ylabel(ylabel, size=19)
        ax.yaxis.set_label_coords((16-left)/(right-left), .5)
        for spine in ax.spines.values():
            spine.set_color(RULE)
            spine.set_linewidth(1.)
        return ax

    text(18, 54, '(a)', 20, fontweight='bold')
    text(283, 54, r'Volume doubling, $L_i=Q^2$ and $L_f=2L_i$', 19)
    a = axis(76, 177, r'$\Delta S_R/(Qk_{\rm B}\ln 2)$', (.901, 1.132),
             [.92, .96, 1., 1.04, 1.08, 1.12], ['0.92', '0.96', '1', '1.04', '1.08', '1.12'],
             (.023, .54), [.025, .05, .1, .2, .5], ['0.025', '0.05', '0.1', '0.2', '0.5'])
    a.set_xlabel(r'Initial filling $Q/L_i$', fontsize=19, labelpad=3)
    a.axhline(1., **classical)
    # A logarithmic filling axis separates the points near the dilute limit.
    # All 39 values are used. Short line segments guide the eye.
    a.plot(data['rho'], data['hc_ratio'], **dict(hard, markersize=3.45, markeredgewidth=1.))
    a.plot(data['rho'], data['boson_ratio'],
           **dict(bose, markersize=4.2, markeredgecolor='white', markeredgewidth=.5))

    # Identify the most dilute point of each sequence explicitly.
    for values, colour, y in [(data['hc_ratio'], NAVY, 1.067),
                              (data['boson_ratio'], PLUM, .942)]:
        a.annotate(f'{values[-1]:.4f}', xy=(data['rho'][-1], values[-1]),
                   xytext=(.0305, y), ha='center', va='center', fontsize=18,
                   color=colour, arrowprops=dict(arrowstyle='->', color=colour,
                   lw=1.1, shrinkB=4., mutation_scale=11))

    text(18, 328, '(b)', 20, fontweight='bold')
    text(283, 328, r'Fixed initial filling, $Q=8$ and $L_i=400$', 19)
    ratio, reference = data['lambdas'], data['ln_lambda']
    # Plot at the original log-ratio positions with the actual expansion
    # ratios on the ticks. The two axes in (b) share the same horizontal scale.
    xsettings = ((1.19, 4.2), ratio, ['1.25', '1.5', '2', '3', '4'])
    b = axis(351, 118, r'$\Delta S_R/(Qk_{\rm B})$', (0., 1.6),
             [0., .5, 1., 1.5], ['0', '0.5', '1', '1.5'], *xsettings)
    b.tick_params(labelbottom=False)
    b.plot(b.get_xlim(), np.log(b.get_xlim()), **classical)
    # The upper symbols nearly coincide. Use an open circle around the square
    # and display the signed difference from ln(lambda) directly below.
    b.plot(ratio, data['general_hc'], **dict(hard, markersize=12, lw=0., markeredgewidth=1.8))
    b.plot(ratio, data['general_boson'], **dict(bose, markersize=5.8, lw=0.))
    detail = axis(491, 123, r'$\Delta S_R/(Qk_{\rm B})-\ln\lambda$', (-.008, .008),
                  [-.006, 0., .006], ['−0.006', '0', '0.006'], *xsettings)
    detail.set_xlabel(r'Expansion ratio $\lambda=L_f/L_i$', fontsize=19, labelpad=3)
    # A thin vertical guide connects the two views of volume doubling.
    for ax in (b, detail):
        ax.axvline(2., color='#B2C2CF', lw=1.05, zorder=1)
    detail.axhline(0., **classical)
    detail.plot(ratio, data['general_hc']-reference, **hard)
    detail.plot(ratio, data['general_boson']-reference, **bose)
    j = int(np.flatnonzero(ratio == 2.)[0])
    for values, colour in [(data['general_hc'], NAVY), (data['general_boson'], PLUM)]:
        correction = values[j] - reference[j]
        detail.text(ratio[j], .50*correction, '$'+f'{correction:+.4f}'+'$', fontsize=18,
                    color=colour, ha='center', va='center',
                    bbox=dict(fc='white', ec='none', pad=.1))
    return fig


def make_fig5(folder=None):
    """Write just the revised figure beside the script or in the notebook's folder."""
    if folder is None:
        folder = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    dest = Path(folder) / 'fig5_statistics_and_classical_limit_revised.pdf'
    data = statistics_limit_data()
    summarize(data)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = next(s for s in ['Liberation Serif', 'STIXGeneral'] if s in fonts)
    style = {'font.family': serif, 'font.size': 18, 'mathtext.fontset': 'stix',
             'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': INK,
             'xtick.color': INK, 'ytick.color': INK, 'text.usetex': False,
             'axes.grid': False, 'figure.autolayout': False, 'path.simplify': False,
             'savefig.transparent': False, 'figure.facecolor': 'white',
             'axes.facecolor': 'white', 'figure.constrained_layout.use': False}
    with plt.rc_context(style):
        fig = draw_figure(data)
        fig.savefig(dest, bbox_inches='tight', pad_inches=.10,
                    metadata={'Title': 'Figure 5. Free-expansion entropy for hard-core particles and bosons',
                              'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    return dest


if __name__ == '__main__':
    print(make_fig5())
