# QThIrreversibility

Simulation, analysis and plotting code for **Thermodynamic Irreversibility from Inaccessible Endogenous Quantum Histories**.

Start with [Figure 1](Figs/fig1_mechanism.pdf). Two excitations start in the left half of a chain. In one example their distribution spreads out. In the other, the excitations gather in the right half. The [Figure 1 script](revised/fig1_mechanism_revised.py) builds each Hamiltonian directly from pairs of occupied sites and computes both steps from scratch.

## Run one example

From the repository root, use a fresh Python 3.12 environment. The following commands use the package versions tested on Linux.

```bash
python -m pip install -r requirements-revised.txt
python reproduce.py 1
```

This writes `revised/fig1_mechanism_revised.pdf`. The two printed entropy changes in units of the Boltzmann constant should be **+0.0317** for mixing and **−0.0489** for engineered return. Each main figure also runs directly as a standalone script. In Jupyter, use `%run revised/fig1_mechanism_revised.py`.

## From the Hamiltonian to Figure 1

1. **Choose the basis.** In `PAIRS`, the state `(1, 2)` means that sites 1 and 2 are occupied. Two excitations on 16 sites give 120 possible pairs. The 28 pairs confined to sites 1 through 8 have equal initial weights.
2. **Build the Hamiltonian.** In `hamiltonian`, the diagonal energy in Eq. (17) is 1 for adjacent sites and 0.7 for sites two bonds apart, in units of J. Moving from `(1, 2)` to `(1, 3)` gives a matrix element of −1. The reverse hop has the same value. In Eq. (19), the interaction vanishes and the hopping varies with the bond.
3. **Evolve and count.** In `distributions`, each column evolves from one initial pair. The code averages the probabilities of the 28 columns. The matrix `READOUT` groups them by the excitation counts in four cells. This gives ten outcomes. Compute the entropy from this distribution using Eq. (1).
4. **Compare two times.** In `lorenz`, the code ranks outcomes by probability divided by multiplicity weight. In `compare`, it subtracts the two Lorenz curves at all their knots. The largest positive difference gives the defect in Eq. (15). A positive defect alone does not imply an entropy decrease.

Run `python check_models.py` to see the matrix for four sites. [The example](check_models.py) constructs the spin operators with tensor products, projects onto the two-excitation sector and compares the matrix with the original sparse calculation. It also checks the 16-site Hamiltonians for Figures 1–3 and independently recomputes the four Figure 1 distributions by matrix exponentiation.

In the original sparse solver, `get_model` stores a configuration as an integer. The least significant bit represents site 1. In zero-based Python indexing, `(b >> j) & 1` is the occupation of site j+1. Multiplying two such occupations evaluates the interaction term. If neighboring occupations differ, flipping both bits moves the excitation across the bond. For example, binary `0011` becomes `0101` when the second excitation hops from site 2 to site 3.

## Reproduce the main figures

Use `python reproduce.py 2 3` for selected figures. Running `python reproduce.py` without arguments generates all six and prints Table S8. Figure 6 takes longest. Its 40-site calculation uses four random-phase vectors with seed 20260854. Figures 1–6 require no cache files. Their PDF outputs go into `revised/`. For a close font match install Liberation Serif. Matplotlib supplies STIXGeneral as a fallback.

| Figure | What to inspect | Calculation |
| --- | --- | --- |
| [1](Figs/fig1_mechanism.pdf) | [Occupied sites and the two Lorenz curves](revised/fig1_mechanism_revised.py) | Eqs. (15), (17), (19) |
| [2](Figs/fig2_history_defect.pdf) | [Actual and representative probabilities](revised/fig2_history_defect_revised.py) | `evolution` and `step_data`, Eqs. (3), (4), (15), (16) |
| [3](Figs/fig3_mixing_vs_return.pdf) | [Probability currents and entropy rate](revised/fig3_mixing_vs_return_revised.py) | `instantaneous`, Eqs. (7) and (8) |
| [4](Figs/fig4_generality_three_models.pdf) | [Three interacting systems](revised/fig4_generality_three_models_revised.py) | `microscopic_model` and `trajectory`, Notes 6 and 8 |
| [5](Figs/fig5_statistics_and_classical_limit.pdf) | [Counting states before and after expansion](revised/fig5_statistics_and_classical_limit_revised.py) | `entropy_per_particle`, Eqs. (20) and (21) |
| [6](Figs/fig6_free_expansion.pdf) | [Expansion under the mixing Hamiltonian](revised/fig6_free_expansion_revised.py) | `chain_and_record` and `record_at_time`, Notes 9 and 10 |

## Supplementary results

Run `python reproduce.py S8` for **Table S8**. [The calculation](revised/table_s8.py) groups degenerate energies before time averaging, finds the Gibbs distribution with matching mean energy and checks the period averages in Note 11. It also evaluates the sampled estimates in Note 4F using the trapezoidal rule for the mean square.

Run `python supplementary_plots.py S9 S11` for selected revised panels or `python supplementary_plots.py` for all five revised supplementary figures. [This script](supplementary_plots.py) uses the original numerical routines and writes PDFs to `generated/`. S5 and S13 include larger calculations. Run in a fresh checkout for a first calculation. For a fresh run after changing parameters, move the local `plot_cache/` and `generality_cache/` directories aside. Only reuse caches you generated yourself.

[Figs/](Figs/) contains the exact PDFs used in the revised manuscript. The supplementary plots were typeset separately, so regenerated versions can differ in lettering and spacing. The filenames retain earlier numbering for compatibility with the LaTeX source. Use the table below for the current numbering. The data table beside S11 is typeset in the manuscript.

| Figure | PDF used in the manuscript | Source function or command |
| --- | --- | --- |
| S1 | [figS4_macrocurrent_decomposition.pdf](Figs/figS4_macrocurrent_decomposition.pdf) | `make_supp_S4_macrocurrent` |
| S2 | [figS21_spectral_coherence_size_sequence.pdf](Figs/figS21_spectral_coherence_size_sequence.pdf) | `make_supp_S18_spectral_coherence_size_sequence` |
| S2 | [figS22_gap_resolved_current_power.pdf](Figs/figS22_gap_resolved_current_power.pdf) | `make_supp_S19_gap_resolved_current_power` |
| S3 | [figS23_spectral_current_reconstruction.pdf](Figs/figS23_spectral_current_reconstruction.pdf) | `make_supp_S20_spectral_current_reconstruction` |
| S4 | [figS1_history_class.pdf](Figs/figS1_history_class.pdf) | `make_supp_S1_history_class` |
| S5 | [figS2_record_resolution.pdf](Figs/figS2_record_resolution.pdf) | `python supplementary_plots.py S5` |
| S6 | [figS3_finite_size_return.pdf](Figs/figS3_finite_size_return.pdf) | `make_supp_S3_finite_size_return` |
| S7 | [hardcore_control_family.pdf](Figs/hardcore_control_family.pdf) | `run_hardcore_control_family → plot_control_family` |
| S8 | [figS13_microscopic_fidelity.pdf](Figs/figS13_microscopic_fidelity.pdf) | `make_supp_S13_fidelity` |
| S9 | [floquet_generality.pdf](Figs/floquet_generality.pdf) | `python supplementary_plots.py S9` |
| S10 | [hardcore_parameter_robustness.pdf](Figs/hardcore_parameter_robustness.pdf) | `python supplementary_plots.py S10` |
| S11 | [hardcore_local_defect_rate.pdf](Figs/hardcore_local_defect_rate.pdf) | `python supplementary_plots.py S11` |
| S12 | [figS8_trace_convergence.pdf](Figs/figS8_trace_convergence.pdf) | `make_supp_S8_trace_convergence` |
| S13 | [figS9_time_grid_convergence.pdf](Figs/figS9_time_grid_convergence.pdf) | `python supplementary_plots.py S13` |

The functions beginning with `make_supp_` are in [qthermo_main_analysis.py](qthermo_main_analysis.py). The control family for S7 is in [qthermo_generality_tests.py](qthermo_generality_tests.py). Both files retain the original figure numbering and simulation defaults. The original submission is archived at [v1.0-submission](https://github.com/Borhan19/QThIrreversibility/releases/tag/v1.0-submission).
