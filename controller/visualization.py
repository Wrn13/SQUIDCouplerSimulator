from matplotlib import pyplot as plt
import numpy as np
from typing import Optional

from model.simulation_params import NoiseChannel


# ---------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------
def plot_coupling_landscape(landscape: dict) -> plt.Figure:
    """Plot g_eff and zeta_ZZ vs coupler frequency."""
    omega_c = landscape["omega_c"]
    qi, qj = landscape["qubit_pair"]
    g_eff = landscape["g_eff"]
    zeta_zz = landscape["zeta_ZZ"]
    print(f"omega_c range: [{omega_c.min():.3f}, {omega_c.max():.3f}] GHz")
    print(f"g_eff range:   [{g_eff.min():.4e}, {g_eff.max():.4e}] GHz")
    print(f"zeta range:    [{zeta_zz.min():.4e}, {zeta_zz.max():.4e}] GHz")
    print(f"Signs of zeta at endpoints: {np.sign(zeta_zz[0])}, {np.sign(zeta_zz[-1])}")


    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(omega_c, g_eff * 1e3, "b-", lw=1.5)
    ax1.axvline(landscape["omega_c_g_zero"], color="gray", ls="--", lw=0.8,
                label=f'$\\tilde{{g}}=0$ at {landscape["omega_c_g_zero"]:.3f} GHz')
    ax1.set_ylabel("$|\\tilde{g}_{\\mathrm{eff}}|/2\\pi$ (MHz)")
    ax1.set_title(f"Coupling landscape: Q{qi}-Q{qj}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(omega_c, zeta_zz * 1e3, "r-", lw=1.5)
    ax2.axhline(0, color="gray", ls="-", lw=0.5)
    ax2.axvline(landscape["omega_c_zz_zero"], color="gray", ls="--", lw=0.8,
                label=f'$\\zeta_{{ZZ}}=0$ at {landscape["omega_c_zz_zero"]:.3f} GHz')
    ax2.set_xlabel("Coupler frequency $\\omega_c/2\\pi$ (GHz)")
    ax2.set_ylabel("$\\zeta_{ZZ}/2\\pi$ (MHz)")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()
    return fig


def plot_pulse(pulse, t_gate: float, title: str = "Flux Pulse") -> plt.Figure:
    t_arr = np.linspace(0, t_gate, 500)
    omega_arr = np.array([pulse(t) for t in t_arr])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t_arr, omega_arr, "b-", lw=1.5)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("$\\omega_c/2\\pi$ (GHz)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig

def plot_error_budget(budget: dict, title: str = "Gate Error Budget") -> plt.Figure:
    display_keys = [
        ("coherent_error", "Coherent / Pulse"),
        (NoiseChannel.QUBIT_RELAXATION.name, "Qubit $T_1$"),
        (NoiseChannel.QUBIT_DEPHASING.name, "Qubit $T_\\phi$"),
        (NoiseChannel.COUPLER_RELAXATION.name, "Coupler $T_1$"),
        (NoiseChannel.COUPLER_DEPHASING.name, "Coupler $T_\\phi$"),
    ]
    labels = [d[1] for d in display_keys]
    values = [budget.get(d[0], 0.0) for d in display_keys]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    ax.bar(labels, values, color=colors, edgecolor="k", linewidth=0.5)
    ax.axhline(budget["total_infidelity"], color="k", ls="--", lw=1,
                label="Total infidelity")
    ax.set_ylabel("Infidelity contribution")
    ax.set_title(title)
    ax.legend()
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    fig.tight_layout()
    return fig


def plot_zz_interactions(zz_interactions):
    loaded = np.load("ZZ_vary_coupler_caps.npz")
    coupling_values = np.linspace(1,25,5)
    omega_c_scan = np.linspace(4,7,200)