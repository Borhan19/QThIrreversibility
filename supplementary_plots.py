"""Regenerate the five revised supplementary plots using the original simulations.

Run from the repository root. Select individual plots with e.g.
python supplementary_plots.py S5 S9
Numerical results are cached by the original analysis modules.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from qthermo_main_analysis import (
    BLUE, GRAY, GREEN, NAVY, RED, cached, class_trajectory, core_mixing, return_burden, finish_axes, panel_label,
)
from qthermo_generality_tests import (
    BLACK, PURPLE, analyze_floquet_class, run_local_defect_rate_analysis, run_parameter_scan,
)

def savefig(fig, name, **pads):
    out = Path("generated")
    out.mkdir(exist_ok=True)
    fig.tight_layout(pad=.35, **pads)
    fig.savefig(out/name, bbox_inches="tight", pad_inches=.01)
    plt.close(fig)
    print("Saved", out/name, flush=True)


def make_supp_S2_record_resolution():
    two = cached(
        "S2_two_cell_N16_Q2",
        lambda: class_trajectory(
            16,
            2,
            "mixing",
            2,
            "left_half",
            dt=0.1,
            tmax=30.0,
            exact=True,
            compute_currents=True,
        ),
    )
    four = core_mixing()

    fig, axs = plt.subplots(2, 2, figsize=(6.2, 5.2))

    ax = axs[0, 0]
    ax.plot(two["times"], two["Sigma"], color=BLUE, label="two-cell record")
    ax.plot(four["times"], four["Sigma"], color=RED, label="four-cell record")
    ax.axhline(1.0, color=GRAY, linestyle=":", linewidth=1.2)
    ax.set_xlabel(r"$Jt$")
    ax.set_ylabel(r"normalized $S_R$")
    ax.set_xlim(0, 30)
    finish_axes(ax)
    ax.legend(loc="lower center", fontsize=10, handlelength=1.5)
    panel_label(ax, "(a)")

    ax = axs[0, 1]
    ax.plot(two["times"], two["dS"], color=BLUE, label="two-cell record")
    ax.plot(four["times"], four["dS"], color=RED, label="four-cell record")
    ax.axhline(0.0, color=GRAY, linestyle=":", linewidth=1.2)
    ax.set_xlabel(r"$Jt$")
    ax.set_ylabel(r"$\dot S_R/(k_{\rm B}J)$")
    ax.set_xlim(0, 30)
    finish_axes(ax)
    ax.legend(loc="upper right", bbox_to_anchor=(1, .83), fontsize=9, handlelength=1.2)
    panel_label(ax, "(b)")

    ax = axs[1, 0]
    ax.plot(two["times"], two["sigma_ret"], color=BLUE, label="two-cell record")
    ax.plot(four["times"], four["sigma_ret"], color=RED, label="four-cell record")
    ax.set_xlabel(r"$Jt$")
    ax.set_ylabel(r"$\sigma_{\rm ret}/(k_{\rm B}J)$")
    ax.set_xlim(0, 30)
    finish_axes(ax)
    ax.legend(loc="upper right", bbox_to_anchor=(1.03, .99), fontsize=8.5, handlelength=.85, handletextpad=.3)
    panel_label(ax, "(c)")

    systems = [(8, 2), (12, 3), (16, 4), (20, 5)]
    burden2, burden4 = [], []
    Ns = []
    for N, Q in systems:
        exact = N <= 16
        ntrace = 12 if N == 20 else 8
        tr2 = cached(
            f"S2_burden_K2_N{N}_Q{Q}",
            lambda N=N, Q=Q, exact=exact, ntrace=ntrace: class_trajectory(
                N,
                Q,
                "mixing",
                2,
                "left_half",
                dt=0.15,
                tmax=30.0,
                exact=exact,
                ntrace=ntrace,
                seed=20260810 + N + Q,
                compute_currents=True,
            ),
        )
        tr4 = cached(
            f"S2_burden_K4_N{N}_Q{Q}",
            lambda N=N, Q=Q, exact=exact, ntrace=ntrace: class_trajectory(
                N,
                Q,
                "mixing",
                4,
                "left_half",
                dt=0.15,
                tmax=30.0,
                exact=exact,
                ntrace=ntrace,
                seed=20260810 + N + Q,
                compute_currents=True,
            ),
        )
        Ns.append(N)
        burden2.append(return_burden(tr2))
        burden4.append(return_burden(tr4))

    ax = axs[1, 1]
    ax.plot(Ns, burden2, color=BLUE, marker="o", label="two-cell record")
    ax.plot(Ns, burden4, color=RED, marker="s", label="four-cell record")
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$\int\sigma_{\rm ret}dt/\int\sigma_{\rm spread}dt$")
    ax.set_xticks(Ns)
    ax.set_yscale("symlog", linthresh=1e-4, linscale=.77)
    ax.set_yticks([0., 1e-4, 1e-3])
    ax.set_ylim(-1.3e-5, .0028)
    finish_axes(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, .86), fontsize=10)
    panel_label(ax, "(d)")

    savefig(fig, "figS2_record_resolution.pdf", h_pad=0.8, w_pad=0.8)

def make_supp_S9_time_grid_convergence():

    dts = [0.30, 0.15, 0.075]
    colors = [RED, BLUE, GREEN]
    datasets = []

    for dt in dts:
        ds = cached(
            f"S9_dt_N40_Q4_{dt:.3f}",
            lambda dt=dt: class_trajectory(
                40,
                4,
                "mixing",
                4,
                "left_half",
                dt=dt,
                tmax=30,
                exact=False,
                ntrace=2,
                seed=20261054,
                compute_currents=False,
                block_steps=4,
            ),
        )
        datasets.append(ds)

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8))

    ax = axs[0]
    for dt, color, ds in zip(dts, colors, datasets):
        ax.plot(ds["times"], ds["dS"], color=color, label=rf"$\Delta(Jt)={dt:.3f}$")
    ax.axhline(0.0, color=GRAY, linestyle=":", linewidth=1.2)
    ax.set_xlabel(r"$Jt$")
    ax.set_ylabel(r"$\dot S_R/(k_{\rm B}J)$")
    ax.set_xlim(0, 30)
    finish_axes(ax)
    ax.legend(fontsize=12)
    panel_label(ax, "(a)")

    mins = []
    for ds in datasets:
        i10 = np.where(ds["Sigma"] >= 0.10)[0][0]
        i90 = np.where((np.arange(len(ds["Sigma"])) >= i10) & (ds["Sigma"] >= 0.90))[0][0]
        mins.append(np.min(ds["dS"][i10 : i90 + 1]))

    ax = axs[1]
    ax.plot(dts, mins, color=NAVY, marker="o")
    ax.set_ylim(.1108, .1132)
    ax.set_yticks([.111, .112, .113])
    ax.set_xlabel(r"$\Delta(Jt)$")
    ax.set_ylabel(r"$\min_{\rm first}\dot S_R/(k_{\rm B}J)$")
    finish_axes(ax)
    panel_label(ax, "(b)")

    savefig(fig, "figS9_time_grid_convergence.pdf", w_pad=0.8)


def plot_floquet(data: dict):
    n = data["periods"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))

    axes[0].plot(n, data["sigma"], color=PURPLE)
    axes[0].axhline(1.0, color=GRAY, linestyle=":", linewidth=1.2)
    if data["i10"] is not None and data["i90"] is not None:
        axes[0].axvspan(data["i10"], data["i90"], color=PURPLE, alpha=0.08, linewidth=0)
    axes[0].set_xlabel(r"Floquet period $n$")
    axes[0].set_ylabel(r"$\Sigma_R$")
    finish_axes(axes[0])
    panel_label(axes[0], "(a)")

    steps = n[:-1]
    axes[1].semilogy(steps, np.maximum(data["epsilon_hist"], 1e-16), color=BLACK, linestyle="-", label=r"$\epsilon_{\rm hist}$")
    axes[1].semilogy(steps, np.maximum(data["vpi"], 1e-16), color=PURPLE, linestyle="--", label=r"$\mathcal{V}_\pi$")
    axes[1].axhline(1e-12, color=GRAY, linestyle=":", linewidth=1.0)
    axes[1].set_xlabel(r"Floquet period $n$")
    axes[1].set_ylabel(r"history / return magnitude")
    axes[1].legend(loc="center left", bbox_to_anchor=(.08,.5), fontsize=12, handlelength=1.2, handletextpad=.3)
    finish_axes(axes[1])
    panel_label(axes[1], "(b)", x=.09, y=.89)

    savefig(fig, "floquet_generality.pdf", w_pad=0.5)

def plot_parameter_scan(scan: dict):
    V1_values = scan["V1_values"]
    V2_values = scan["V2_values"]
    X, Y = np.meshgrid(V1_values, V2_values)

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.7))

    m0 = axes[0].pcolormesh(X, Y, scan["pass_fraction"], shading="nearest", vmin=0, vmax=1)
    cb0 = fig.colorbar(m0, ax=axes[0], pad=0.02)
    cb0.set_label(r"pass fraction")
    axes[0].set_xlabel(r"$V_1/J$")
    axes[0].set_ylabel(r"$V_2/J$")
    axes[0].plot([1.0], [0.7], marker="x", color=BLACK, markersize=6, mew=1.2)
    finish_axes(axes[0])
    panel_label(axes[0], "(a)")

    logv = np.log10(np.maximum(scan["max_vpi"], 1e-16))
    m1 = axes[1].pcolormesh(X, Y, logv, shading="nearest")
    cb1 = fig.colorbar(m1, ax=axes[1], pad=0.02)
    cb1.set_label(r"$\log_{10}\max\mathcal{V}_\pi$")
    axes[1].set_xlabel(r"$V_1/J$")
    axes[1].set_ylabel(r"$V_2/J$")
    axes[1].plot([1.0], [0.7], marker="x", color="white", markersize=6, mew=1.2)
    finish_axes(axes[1])
    panel_label(axes[1], "(b)")
    axes[1].texts[-1].set_color("white")

    m2 = axes[2].pcolormesh(X, Y, scan["min_rate"], shading="nearest")
    cb2 = fig.colorbar(m2, ax=axes[2], pad=0.02)
    cb2.set_label(r"$\min\dot S_R/(k_{\rm B}J)$")
    axes[2].set_xlabel(r"$V_1/J$")
    axes[2].set_ylabel(r"$V_2/J$")
    axes[2].plot([1.0], [0.7], marker="x", color=BLACK, markersize=6, mew=1.2)
    finish_axes(axes[2])
    panel_label(axes[2], "(c)")

    savefig(fig, "hardcore_parameter_robustness.pdf", w_pad=0.35)

def plot_local_defect_rate(data: dict):
    """
    Fixed-time local refinement of the stronger relative-majorization defect.

    Panel (a) shows the finite-step defect-rate proxy V_pi/tau. A nonzero limiting
    trend means the stronger local order can fail even though V_pi itself vanishes
    linearly as tau -> 0.

    Panel (b) compares the finite-step entropy slope with the exact instantaneous
    entropy rate at the same fixed physical time. Positive values demonstrate that
    failure of the stronger order need not imply entropy decrease.
    """
    colors = [RED, BLUE, GREEN]
    markers = ["o", "s", "^"]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))

    for color, marker, case in zip(colors, markers, data["cases"]):
        rows = sorted(case["rows"], key=lambda r: r["tau"])
        tau = np.array([r["tau"] for r in rows], dtype=float)
        nu = np.array([r["nu_pi"] for r in rows], dtype=float)
        slope = np.array([r["finite_entropy_rate"] for r in rows], dtype=float)
        rate0 = float(case["instantaneous_entropy_rate"])
        label = rf"$V_2/J={case['V2']:.1f}$"

        axes[0].semilogy(tau, np.maximum(nu, 1e-16), marker=marker, color=color, label=label)

        x_entropy = np.concatenate([[0.0], tau])
        y_entropy = np.concatenate([[rate0], slope])
        axes[1].plot(x_entropy, y_entropy, marker=marker, color=color, label=label)
        axes[1].scatter([0.0], [rate0], marker="*", s=42, color=color, zorder=5)

    axes[0].set_xlabel(r"$J\tau$")
    axes[0].set_ylabel(r"$\mathcal{V}_\pi/(J\tau)$")
    axes[0].legend(loc="center right", fontsize=12)
    finish_axes(axes[0])
    panel_label(axes[0], "(a)", y=.66)

    axes[1].set_ylim(.093, .127)
    axes[1].set_xlabel(r"$J\tau$")
    axes[1].set_ylabel(r"$\Delta_\tau S_R/(k_{\rm B}J\tau)$")
    axes[1].legend(loc="center right", fontsize=12)
    finish_axes(axes[1])
    panel_label(axes[1], "(b)", y=.66)

    savefig(fig, "hardcore_local_defect_rate.pdf", w_pad=0.5)


def main():
    tasks = {
        "S5": make_supp_S2_record_resolution,
        "S9": lambda: plot_floquet(analyze_floquet_class(
            N=12, Q=3, Kcells=4, periods=30, theta_even=.63, theta_odd=.83, phi=.77)),
        "S10": lambda: plot_parameter_scan(run_parameter_scan()),
        "S11": lambda: plot_local_defect_rate(run_local_defect_rate_analysis()),
        "S13": make_supp_S9_time_grid_convergence,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plots", nargs="*", help=", ".join(tasks))
    args = parser.parse_args()
    for name in args.plots or tasks:
        if name not in tasks:
            parser.error(f"Unknown plot {name}")
        tasks[name]()


if __name__ == "__main__":
    main()
