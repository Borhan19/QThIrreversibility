"""From local spin operators to Fig. 1. Run with python check_models.py."""
from functools import reduce

import numpy as np
from scipy.linalg import expm
from revised import fig1_mechanism_revised as fig1
from revised import fig2_history_defect_revised as fig2
from revised import fig3_mixing_vs_return_revised as fig3
from qthermo_main_analysis import get_model, get_macro_data
from qthermo_generality_tests import build_hardcore_1d_hamiltonian


def four_sites(engineered=False):
    """Build Eqs. (17) and (19) literally on four qubits, in units of J."""
    # Local basis |0>, |1>. Raising creates an excitation on an empty site.
    plus = np.array([[0., 0.], [1., 0.]])
    identity = np.eye(2)

    def raising_at(site):
        # Site 1 is the rightmost tensor factor, i.e. bit 0 of a basis index.
        return reduce(np.kron, [plus if j == site else identity for j in (4, 3, 2, 1)])

    create = [raising_at(j) for j in range(1, 5)]
    destroy = [op.T for op in create]
    n = [up @ down for up, down in zip(create, destroy)]
    H = np.zeros((16, 16))
    for j in (1, 2, 3):
        hop = create[j-1] @ destroy[j]
        coupling = 2*np.sqrt(j*(4-j))/4 if engineered else 1.
        H -= coupling * (hop + hop.T)
    if not engineered:
        H += sum(n[i] @ n[i+1] for i in range(3))
        H += .7 * sum(n[i] @ n[i+2] for i in range(2))
    return H


def check():
    # Keep only states with exactly two excitations, in the sparse solver's order.
    for model in ('mixing', 'engineered'):
        full = four_sites(engineered=(model == 'engineered'))
        sparse, basis, _ = get_model(4, 2, model)
        sector = full[np.ix_(basis, basis)]
        np.testing.assert_allclose(sector, sparse.toarray(), atol=1e-14)
        if model == 'mixing':
            other, order, _ = build_hardcore_1d_hamiltonian(4, 2, 1., .7)
            np.testing.assert_allclose(full[np.ix_(order, order)], other.toarray())
            # |1,2> has one adjacent pair. Moving site 2 to 3 costs a hop -J.
            np.testing.assert_allclose(full[[3, 5], 3], [1., -1.])
            print('Four-site H_mix in the two-excitation sector:')
            print(sector)

        # For N=16 use 120 basis states directly. A full tensor matrix is unnecessary.
        sparse, basis, _ = get_model(16, 2, model)
        pairs = [tuple(j+1 for j in range(16) if (b >> j) & 1) for b in basis]
        assert pairs == fig1.PAIRS
        for script in (fig1, fig2, fig3):
            np.testing.assert_allclose(script.hamiltonian(model), sparse.toarray(),
                                       atol=1e-14, rtol=0)
        record = get_macro_data(16, 2, 4)
        outcomes = [record['tuples'][i] for i in record['macro_id']]
        assert outcomes == fig1.LABELS
        # Independently exponentiate H and average over the 28 initial columns.
        times = (2.5, 2.6) if model == 'mixing' else (11.8, 11.9)
        for t, p in zip(times, fig1.distributions(model, times)):
            psi = expm(-1j*t*sparse.toarray())[:, fig1.LEFT]
            expected = fig1.READOUT @ np.mean(abs(psi)**2, axis=1)
            np.testing.assert_allclose(p, expected, atol=1e-12, rtol=0)
        fig1.compare(model, times)
    print('Both Hamiltonians, the records and the Fig. 1 probabilities agree.')


if __name__ == '__main__':
    check()
