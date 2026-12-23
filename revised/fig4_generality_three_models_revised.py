"""Reproduce Fig. 4 of Thermodynamic Irreversibility from Inaccessible Endogenous Quantum Histories.

Run python fig4_generality_three_models_revised.py or paste the file into a
Jupyter cell. Requires NumPy, SciPy and Matplotlib. The only output is
fig4_generality_three_models_revised.pdf. No input files or caches are used.

Sections V and VI and Supplementary Note 6 define the three models. Units are hbar = J = k_B = 1.
The calculation evolves the entire initially allowed subspace, with equal
weights on its basis states. No measurement or re-preparation is performed.
"""
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from math import sqrt

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# As in the revised Fig. 2, this threshold locates the first resolved
# defect. All curves show the calculated values, without a plotting floor.
TOL = 1.e-12
TAU = 0.1
TIMES = TAU * np.arange(301)  # 301 observation times and 300 forward steps
MODELS = ('chain', 'bosons', 'square')


def microscopic_model(name):
    """Build H, the projective record and the left-half preparation.

    Use occupation tuples (n_0,...,n_{M-1}) at fixed Q. An undirected bond
    enters the diagonal interaction once and permits hops in both directions.
    All three lattices have open boundaries.
    """
    if name == 'chain':       # Panels (a,d): H_mix, V1/J = 1 and V2/J = 0.7
        sites, Q = 16, 2
        bonds = [(j, j+1) for j in range(sites-1)]
        region = [j // 4 for j in range(sites)]
    elif name == 'bosons':    # Panels (b,e): H_BH, U/J = 1.3
        sites, Q = 8, 3
        bonds = [(j, j+1) for j in range(sites-1)]
        region = [j // 2 for j in range(sites)]
    elif name == 'square':    # Panels (c,f): H_2D, V/J = 1
        sites, Q = 16, 3
        bonds, region = [], []
        for y in range(4):
            for x in range(4):
                j = 4*y + x
                if x < 3:
                    bonds.append((j, j+1))
                if y < 3:
                    bonds.append((j, j+4))
                # Quadrants 0,1 are on the left, 2,3 on the right.
                region.append(2*(x // 2) + (y // 2))
    else:
        raise ValueError(f'Unknown model: {name}')

    # Only the Bose-Hubbard basis allows several particles on one site.
    unrestricted = name == 'bosons'
    choose = combinations_with_replacement if unrestricted else combinations
    basis = [tuple(occupied.count(j) for j in range(sites))
             for occupied in choose(range(sites), Q)]
    index = {n: i for i, n in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim))
    for col, n in enumerate(basis):
        if unrestricted:
            H[col, col] = (1.3/2) * sum(nj*(nj-1) for nj in n)
        else:
            H[col, col] = sum(n[i]*n[j] for i, j in bonds)
            if name == 'chain':
                H[col, col] += 0.7 * sum(n[j]*n[j+2] for j in range(sites-2))

        # -b_j^dagger b_i has amplitude -sqrt(n_i(n_j+1)). Projecting
        # onto the hard-core sector leaves amplitude -1 for each allowed hop.
        for a, b in bonds:
            for i, j in ((a, b), (b, a)):
                if n[i] == 0 or (not unrestricted and n[j] != 0):
                    continue
                moved = list(n)
                moved[i] -= 1
                moved[j] += 1
                H[index[tuple(moved)], col] = -sqrt(n[i]*(n[j]+1))
    assert np.array_equal(H, H.T)

    # Sum occupations within each of the four cells or quadrants. Each
    # column of A assigns a basis vector to exactly one macrostate R.
    counts = np.asarray(basis) @ np.eye(4, dtype=int)[region]
    records, membership = np.unique(counts, axis=0, return_inverse=True)
    A = np.eye(len(records))[membership.ravel()].T
    left = np.flatnonzero(counts[:, 2:].sum(axis=1) == 0)
    expected = {'chain': (120, 28, 10), 'bosons': (120, 20, 20),
                'square': (560, 56, 20)}
    assert (dim, len(left), len(records)) == expected[name]
    return csr_matrix(H), A, left


def lorenz_knots(p, omega):
    """Generalized Lorenz curve with pi_R = Omega_R / dim, Sec. IV."""
    order = np.argsort(-p / omega, kind='stable')  # same order as p / pi
    x = np.r_[0, np.cumsum(omega[order])] / omega.sum()
    y = np.r_[0., np.cumsum(p[order])]
    # Compute the small complementary tail directly near y = 1.
    tail = np.r_[np.cumsum(p[order][::-1])[::-1], 0.]
    y[-1] = tail[0] = 1.
    return x, y, tail


def lorenz_defect(p, q, omega):
    """Largest positive excess of the later curve over the earlier one.

    Each curve is piecewise linear. The union of the two sets of knots
    suffices, even if the order of the macrostates changes between times.
    """
    xp, yp, tp = lorenz_knots(p, omega)
    xq, yq, tq = lorenz_knots(q, omega)
    x = np.union1d(xp, xq)
    a, b = np.interp(x, xp, yp), np.interp(x, xq, yq)
    gap = np.where(a+b > 1., np.interp(x, xp, tp)-np.interp(x, xq, tq), b-a)
    return float(np.max(gap))  # includes the shared endpoints where gap = 0


def trajectory(name):
    """Calculate the entropy, instantaneous rate and two finite-step tests."""
    H, A, left = microscopic_model(name)
    dim = H.shape[0]
    omega = A.sum(axis=1).astype(int)
    pi = omega / dim
    # K_RR' averages |<i|U(tau)|j>|^2 over the Omega_R' starting
    # configurations j and sums over final configurations i in R.
    U = expm_multiply(-1j*TAU*H, np.eye(dim))
    K = (A @ np.abs(U)**2 @ A.T) / omega[None, :]
    assert np.max(np.abs(K.sum(axis=0)-1.)) < 1e-12
    assert np.max(np.abs(K @ pi-pi)) < 1e-12

    p = np.empty((len(TIMES), len(omega)))
    dp = np.empty_like(p)
    # Each column starts from a different left-half configuration. Evolve
    # the columns in short blocks to limit memory, retaining all amplitudes
    # between blocks. K is used only for the comparison, never to evolve psi.
    psi = np.eye(dim, dtype=complex)[:, left]
    for start in range(0, len(TIMES)-1, 25):
        steps = min(25, len(TIMES)-1-start)
        states = expm_multiply(-1j*H, psi, start=0., stop=steps*TAU, num=steps+1)
        for offset, state in enumerate(states):
            if start and offset == 0:
                continue  # last state of the preceding block
            i = start + offset
            p[i] = A @ np.mean(np.abs(state)**2, axis=1)
            # d|psi|^2/dt = 2 Re(psi* dpsi/dt) with dpsi/dt = -i H psi.
            dp[i] = A @ np.mean(2*(state.conj()*(-1j*(H @ state))).real, axis=1)
        psi = states[-1].copy()
    assert np.max(np.abs(p.sum(axis=1)-1.)) < 1e-11
    assert np.max(np.abs(dp.sum(axis=1))) < 1e-11
    p /= p.sum(axis=1, keepdims=True)

    # First average the probabilities, then compute S_R. Zero probabilities
    # make zero contributions. The rate uses the derivative above, not a slope.
    log_density = np.zeros_like(p)
    np.log(p / omega, out=log_density, where=p > 0.)
    entropy = -(p*log_density).sum(axis=1)
    rate = -(dp*log_density).sum(axis=1)
    assert abs(entropy[0] - np.log(len(left))) < 1e-12
    sigma = (entropy-entropy[0]) / (np.log(dim)-entropy[0])

    # The first crossings are on the sampled time grid. Rate samples include
    # both endpoints. A step enters the comparison only if both ends lie inside.
    lo = int(np.flatnonzero(sigma >= .1)[0])
    hi = int(np.flatnonzero(sigma >= .9)[0])
    history = .5 * np.abs(p[1:]-p[:-1] @ K.T).sum(axis=1)
    defect = np.array([lorenz_defect(a, b, omega) for a, b in zip(p[:-1], p[1:])])
    assert np.all(defect <= history + 1e-12)
    first = int(np.flatnonzero(defect > TOL)[0])
    return dict(first=first, sigma=sigma, rate=rate, epsilon_hist=history, vpi=defect,
                lo=lo, hi=hi, p=p, entropy=entropy, omega=omega)


def summarize(name, data):
    """Report each of the three primary windows and check all its steps."""
    lo, hi = data['lo'], data['hi']
    rate = data['rate'][lo:hi+1]
    eps = data['epsilon_hist'][lo:hi]
    defect = data['vpi'][lo:hi]
    assert rate.min() > 0. and eps.min() > 0. and defect.max() < TOL
    print(f"{name}: Jt = {TIMES[lo]:.1f} to {TIMES[hi]:.1f}, {hi-lo} complete steps, "
          f"min rate/(k_B J) = {rate.min():.4f}, max epsilon_hist = {eps.max():.4f}, "
          f"max V_pi = {defect.max():.2e}")

    k = data['first']
    change = data['entropy'][k+1] - data['entropy'][k]
    assert k > hi and change > 0.
    print(f"  First resolved defect: Jt = {TIMES[k]:.1f} to {TIMES[k+1]:.1f}, "
          f"V_pi = {data['vpi'][k]:.3e}, entropy increase/k_B = {change:.3e}")


# Vector artwork in points before scaling to the journal column.
W, HEIGHT = 552, 664
INK, RULE = '#111E2B', '#435263'
NAVY, TEAL, PLUM, SHADE = '#134D86', '#00655C', '#8B3261', '#E3EDF4'


def draw_figure(results):
    """Match times in each pair and enlarge the early steps on the right."""
    fig = plt.figure(figsize=(W/72, HEIGHT/72))
    titles = (r'Hard-core chain, $N=16$, $Q=2$',
              r'Bose–Hubbard chain, $L=8$, $Q=3$',
              r'Hard-core lattice, $4\times4$, $Q=3$')

    def text(x, y, label, size=18, **options):
        fig.text(x/W, 1-y/HEIGHT, label, fontsize=size,
                 va='center', ha='center', **options)

    def key(x, color, label, dashed=False):
        fig.add_artist(Line2D([x/W, (x+32)/W], [1-16/HEIGHT]*2,
                              transform=fig.transFigure, lw=2.5, color=color,
                              ls=(0, (3.4, 1.65)) if dashed else '-'))
        fig.text((x+38)/W, 1-16/HEIGHT, label, va='center', ha='left', fontsize=19)

    key(22, TEAL, r'$\Sigma_R$')
    key(328, NAVY, r'$\epsilon_{\rm hist}$')
    key(457, PLUM, r'$\mathcal{V}_\pi$', True)
    fig.add_artist(Rectangle((116/W, 1-24/HEIGHT), 26/W, 16/HEIGHT,
                             transform=fig.transFigure, color=SHADE, lw=0.))
    text(218, 16, 'Primary window')

    def box(x, y, w, h, limit, lo, hi, small=False):
        ax = fig.add_axes([x/W, 1-(y+h)/HEIGHT, w/W, h/HEIGHT])
        ax.set_xlim(0., limit)
        ax.axvspan(TIMES[lo], TIMES[hi], color=SHADE, lw=0., zorder=0)
        ax.tick_params(direction='out', length=3 if small else 4,
                       width=.95, pad=2, labelsize=17 if small else 18, color=RULE)
        for spine in ax.spines.values():
            spine.set_color(RULE)
            spine.set_linewidth(.95)
        ax.axhline(0., color='#8997A3', lw=.8, zorder=1)
        return ax

    for j, (name, data) in enumerate(zip(titles, results)):
        lo, hi = data['lo'], data['hi']
        y = 73 + j*188
        text(275, y-21, name, 19)
        a = box(39, y, 211, 135, 30, lo, hi)
        b = box(327, y, 211, 135, 30, lo, hi)
        for ax in (a, b):
            ax.set_xticks([0, 10, 20, 30])
            ax.tick_params(labelbottom=(j == 2))
            if j == 2:
                ax.set_xlabel(r'$Jt$', size=20, labelpad=0)
        a.set_ylim(-.067, 1.073)
        a.set_yticks([0., .5, 1.], ['0', '0.5', '1'])
        a.axhline(1., color=RULE, ls=(0, (1.3, 2.4)), lw=1.1)
        a.plot(TIMES, data['sigma'], color=TEAL, lw=2.4)
        a.plot(TIMES[[lo, hi]], data['sigma'][[lo, hi]], 'o', color=TEAL,
               ms=7., markeredgecolor='white', markeredgewidth=.85, clip_on=False, zorder=4)
        text(50, y-21, '('+'abc'[j]+')', 19, fontweight='bold')
        text(527, y-21, '('+'def'[j]+')', 19, fontweight='bold')
        a.text(.59, .565, 'Primary window', ha='center', va='center',
               transform=a.transAxes, fontsize=18)
        a.text(.59, .39, '$'+rf'{TIMES[lo]:.1f}\leq Jt\leq {TIMES[hi]:.1f}$',
               transform=a.transAxes, ha='center', va='center', fontsize=18)
        peak = (.02, .04, .08)[j]
        end = (8, 5, 3)[j]
        zoom = box(424, y+6, 106, 52, end, lo, hi, small=True)
        for ax in (b, zoom):
            ax.set_ylim(-.078*peak, 1.14*peak)
            ax.plot(TIMES[:-1], data['epsilon_hist'], color=NAVY, lw=2.1)
            ax.plot(TIMES[:-1], data['vpi'], color=PLUM, lw=2.2, ls=(0, (3., 1.45)))
        b.set_yticks([0., peak/2, peak], ['0', f'{peak/2:.2f}', f'{peak:.2f}'])
        # Repeat Fig. 2's diamond convention. The mark and its time label
        # identify the starting time, not the end of the forward step.
        k = data['first']
        zoom.plot(TIMES[k], data['vpi'][k], marker='D', ms=5.8, mfc='#FFC335',
                  mec=INK, mew=1., lw=0., zorder=5, clip_on=False)
        zoom.set_xticks([0, TIMES[k], end], ['0', f'{TIMES[k]:.1f}', str(end)])
        zoom.set_yticks([0., peak], ['0', f'{peak:.2f}'])
    return fig


def make_fig4(folder=None):
    """Write only Fig. 4 beside this script or in the notebook's working directory."""
    if folder is None:
        folder = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    dest = Path(folder) / 'fig4_generality_three_models_revised.pdf'
    results = []
    for name in MODELS:
        data = trajectory(name)
        summarize(name, data)
        results.append(data)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = next(s for s in ['Liberation Serif', 'STIXGeneral'] if s in fonts)
    style = {'font.family': serif, 'font.size': 18, 'mathtext.fontset': 'stix',
             'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': INK,
             'xtick.color': INK, 'ytick.color': INK, 'text.usetex': False,
             'axes.grid': False, 'figure.autolayout': False, 'path.simplify': False,
             'savefig.transparent': False, 'figure.facecolor': 'white',
             'axes.facecolor': 'white', 'figure.constrained_layout.use': False}
    with plt.rc_context(style):
        fig = draw_figure(results)
        fig.savefig(dest, bbox_inches='tight', pad_inches=.04,
                    metadata={'Title': 'Figure 4. Relaxation in three interacting systems',
                              'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    return dest


if __name__ == '__main__':
    print(make_fig4())
