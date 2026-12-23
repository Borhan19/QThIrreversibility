"""Table S8 and the checks in Supplementary Notes 4F and 11. Units J = hbar = k_B = 1."""
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from scipy.special import softmax, xlogy
from fig3_mixing_vs_return_revised import (hamiltonian, READOUT, OMEGA, PI,
                                            LEFT, RECURRENCE, instantaneous)


def groups(x, tol):
    return np.split(np.arange(len(x)), np.flatnonzero(np.diff(x) > tol) + 1)


def tv(p, q):
    return np.abs(p-q).sum(axis=-1)/2


def entropy(p):
    return -xlogy(p, p/OMEGA).sum(axis=-1)


def check(model):
    H = hamiltonian(model)
    E, V = np.linalg.eigh(H)
    width = np.ptp(E)
    tol = 1e-11 * max(1., width)
    blocks = groups(E, tol)
    levels = np.array([E[g].mean() for g in blocks])
    gaps = np.sort((levels[:, None] - levels)[~np.eye(len(levels), dtype=bool)])
    degeneracy = max(map(len, groups(gaps, 5*tol)))
    # Project all initially occupied columns together within each eigenspace.
    # This retains the coherences inside degenerate energy eigenspaces.
    projected = np.array([V[:, g] @ V[LEFT][:, g].T for g in blocks])
    weights = (projected**2).sum(axis=(1, 2)) / len(LEFT)
    d_eff = 1 / (weights @ weights)
    p = READOUT @ (projected**2).sum(axis=0).mean(axis=1)
    assert np.isclose(p.sum(), 1)
    energy = np.diag(H)[LEFT].mean()
    beta = brentq(lambda b: E @ softmax(-b*E) - energy, -10., 10.)
    thermal = READOUT @ ((V**2) @ softmax(-beta*E))
    rows = (tv(p, PI), xlogy(p, p/PI).sum(), entropy(p), beta,
            tv(thermal, PI), tv(thermal, p), len(levels), d_eff, degeneracy)
    print(model, 'Table S8 in row order')
    for label, value in zip(('TV(omega,pi)', 'D(omega||pi)', 'S(omega)', 'beta',
                             'TV(Gibbs,pi)', 'TV(Gibbs,omega)', 'd_E', 'd_eff', 'D_G'), rows):
        print(f'{label:20s} {value:10.4f}')
    print(f'Long-time bound {0.5*np.sqrt(len(PI)*degeneracy/d_eff):.4f}')
    # Note 4F. The sampled maximum gives a lower estimate of the RHS.
    eps = 15.4977 if model == 'mixing' else 2.2250
    count = (np.searchsorted(gaps, gaps+eps, side='left')-np.arange(len(gaps))).max()
    cells = [np.flatnonzero(row) for row in READOUT]
    norms = np.array([np.linalg.norm(H[np.ix_(i,j)], 2)
                      for a,i in enumerate(cells) for j in cells[a+1:]])
    affinity, ret = [], []
    for t in np.linspace(8, 11, 61):
        psi = V @ (np.exp(-1j*E*t)[:, None] * V[LEFT].T)
        prob, _, _, _, rate, _ = instantaneous(H, psi)
        logp = np.log(prob/OMEGA)
        A = (logp[:, None]-logp)[np.triu_indices(len(prob), 1)]
        affinity.append(np.linalg.norm(A[norms > 0]))
        ret.append(rate)
    rhs = max(affinity)*np.linalg.norm(norms)*np.sqrt(count/d_eff*(1+8*np.log2(len(levels))/(3*eps)))
    print(f'Note 4F: N(eps)={count}, max sampled affinity={max(affinity):.4f}, '
          f'RHS estimate={rhs:.1f}, RMS return={np.sqrt(trapezoid(np.square(ret))/(len(ret)-1)):.4f}')
    if model == 'engineered':
        # Sum the energy amplitudes before taking absolute squares.
        def probabilities(t):
            for chunk in np.array_split(t, int(np.ceil(len(t)/128))):
                psi = np.exp(-1j*np.outer(chunk, levels)) @ projected.reshape(len(levels), -1)
                yield (np.abs(psi.reshape(len(chunk), len(E), -1))**2).mean(axis=2) @ READOUT.T
        for n in (4096, 8192):
            q = np.vstack(list(probabilities(np.arange(n)*RECURRENCE/n)))
            np.testing.assert_allclose(q.mean(axis=0), p, atol=1e-12, rtol=0)
            print(f'{n} samples: mean entropy={entropy(q).mean():.4f}, mean TV={tv(q,p).mean():.4f}')
        grid = np.arange(0., RECURRENCE, .02)
        print('Samples with TV below 0.1:', sum((tv(q,p)<.1).sum() for q in probabilities(grid)))


if __name__ == '__main__':
    for model in ('mixing', 'engineered'):
        check(model)
