import numpy as np

from model.circuit_params import _EC_PREFACTOR, FullQuantizedParams, MutualCapacitance, NodeType, ResonatorCircuit, SQUIDCouplerCircuit, TransmonCircuit
from model.simulation_params import CouplerParams, CouplingParams, DirectCouplingParams, TransmonParams


def build_full_capacitance_matrix(
    transmons: list[TransmonCircuit],
    coupler: SQUIDCouplerCircuit,
    resonators: list[ResonatorCircuit],
    mutual_caps: list[MutualCapacitance],
) -> np.ndarray:
    """
    Build the Maxwell capacitance matrix for all nodes.

    Node ordering: [Q_0, ..., Q_{N-1}, Coupler, R_0, ..., R_{M-1}]
    """
    n_qubits = len(transmons)
    n_res = len(resonators)
    n_total = n_qubits + 1 + n_res

    C = np.zeros((n_total, n_total))

    # Self-capacitances: transmons
    for i, t in enumerate(transmons):
        C[i, i] = t.C_shunt

    # Self-capacitance: coupler
    C[n_qubits, n_qubits] = coupler.C_shunt

    # Self-capacitances: resonators
    for k, r in enumerate(resonators):
        idx = n_qubits + 1 + k
        C[idx, idx] = r.capacitance_fF

    # Mutual capacitances among non-resonator nodes
    for mc in mutual_caps:
        i, j = mc.node_i, mc.node_j
        if i == j:
            raise ValueError(f"Self-coupling in MutualCapacitance: {i}")
        # Reject any mutual cap involving a resonator node — those
        # must be specified through ResonatorCircuit.C_coupling
        if i >= n_qubits + 1 or j >= n_qubits + 1:
            raise ValueError(
                f"Mutual capacitance ({i}, {j}) involves a resonator node. "
                f"Resonator couplings must be specified via "
                f"ResonatorCircuit.C_coupling."
            )
        C[i, i] += mc.C
        C[j, j] += mc.C
        C[i, j] -= mc.C
        C[j, i] -= mc.C

    # Qubit-resonator couplings (one per resonator, to its dedicated qubit)
    for k, r in enumerate(resonators):
        q_idx = r.coupled_qubit_index
        r_idx = n_qubits + 1 + k
        if q_idx < 0 or q_idx >= n_qubits:
            raise ValueError(
                f"Resonator {r.label}.coupled_qubit_index={q_idx} out of "
                f"range for {n_qubits} qubits."
            )
        C_qr = r.C_coupling
        C[q_idx, q_idx] += C_qr
        C[r_idx, r_idx] += C_qr
        C[q_idx, r_idx] -= C_qr
        C[r_idx, q_idx] -= C_qr

    return C


# ---------------------------------------------------------------------------
# Full quantization
# ---------------------------------------------------------------------------

def quantize_with_resonators(
    transmons: list[TransmonCircuit],
    coupler: SQUIDCouplerCircuit,
    resonators: list[ResonatorCircuit],
    mutual_caps: list[MutualCapacitance],
    verbose: bool = True,
) -> FullQuantizedParams:
    """
    Quantize the full circuit including resonators.

    Each resonator is coupled to exactly one transmon via the
    ResonatorCircuit.coupled_qubit_index and C_coupling fields.

    Qubit-qubit and qubit-coupler couplings among the nonlinear nodes
    use the Yan et al. NN/NNN formulas. Qubit-resonator physics
    (Purcell, chi, photon dephasing) is computed perturbatively.
    """
    n_qubits = len(transmons)
    n_res = len(resonators)
    n_nonlinear = n_qubits + 1
    n_total = n_nonlinear + n_res

    # Validate 1:1 resonator-qubit mapping
    qubits_covered = set()
    for r in resonators:
        if r.coupled_qubit_index in qubits_covered:
            raise ValueError(
                f"Multiple resonators couple to qubit "
                f"{r.coupled_qubit_index}. Exactly one resonator per "
                f"qubit is required."
            )
        qubits_covered.add(r.coupled_qubit_index)

    # --- Build and invert capacitance matrix ---
    C_mat = build_full_capacitance_matrix(
        transmons, coupler, resonators, mutual_caps
    )
    C_inv = np.linalg.inv(C_mat)
    E_C_mat = _EC_PREFACTOR * C_inv
    E_C_diag = np.diag(E_C_mat)

    # --- Josephson energies (transmons/coupler) / resonator frequencies ---
    # For nonlinear nodes we store E_J (in GHz) for use in the
    # Koch transmon formula. For resonators the frequency f_r IS the
    # natural quantity, so we store it directly and skip the E_L/E_C
    # detour entirely.
    E_J_values = np.zeros(n_nonlinear)
    for i in range(n_qubits):
        E_J_values[i] = transmons[i].E_J
    E_J_values[n_qubits] = coupler.E_J_idle()

    resonator_frequencies = np.array([r.frequency for r in resonators])

    # --- Node classification ---
    node_types = (
        [NodeType.TRANSMON] * n_qubits
        + [NodeType.SQUID_COUPLER]
        + [NodeType.RESONATOR] * n_res
    )
    labels = (
        [t.label for t in transmons]
        + ["Coupler"]
        + [r.label for r in resonators]
    )

    # --- Frequencies and anharmonicities ---
    # Transmons/coupler: Koch et al., PRA 76, 042319 (2007):
    #   omega = sqrt(8 E_J E_C) - E_C,  alpha = -E_C
    # Resonators: frequency is specified directly; anharmonicity is zero.
    omega = np.zeros(n_total)
    alpha = np.zeros(n_total)

    for i in range(n_nonlinear):
        plasma = np.sqrt(8.0 * E_J_values[i] * E_C_diag[i])
        omega[i] = plasma - E_C_diag[i]
        alpha[i] = -E_C_diag[i]

    for k, r in enumerate(resonators):
        r_idx = n_nonlinear + k
        omega[r_idx] = r.frequency
        alpha[r_idx] = 0.0

    # --- Coupling strengths among nonlinear nodes ---
    # Yan et al., Phys. Rev. Applied 10, 054062 (2018), Appendix A:
    #   NN (qubit-coupler):
    #     g_{jc} = (C_{jc} / (2 sqrt(C_Sigma_j C_Sigma_c))) sqrt(w_j w_c)
    #   NNN (qubit-qubit) with indirect path through coupler:
    #     g_{ij} = (C_{ij} / (2 sqrt(C_Sigma_i C_Sigma_j)))
    #              (1 + eta) sqrt(w_i w_j)
    #     where eta = C_{ic} C_{jc} / (C_{ij} C_c).
    #
    # Mutual capacitances are read directly from the off-diagonal of the
    # Maxwell matrix: C_m(i, j) = -C_mat[i, j] for i != j.

    coupler_node = n_qubits
    C_sigma_coupler = C_mat[coupler_node, coupler_node]

    g_mat = np.zeros((n_nonlinear, n_nonlinear))
    for i in range(n_nonlinear):
        for j in range(i + 1, n_nonlinear):
            C_m = -C_mat[i, j]  # Maxwell matrix convention
            C_sigma_i = C_mat[i, i]
            C_sigma_j = C_mat[j, j]

            is_qubit_pair = (i < n_qubits) and (j < n_qubits)

            if is_qubit_pair and C_m > 0.0:
                # NNN coupling with indirect path through coupler
                C_ic = -C_mat[i, coupler_node]
                C_jc = -C_mat[j, coupler_node]
                eta = (C_ic * C_jc) / (C_m * C_sigma_coupler)
                g_ij = (C_m / (2.0 * np.sqrt(C_sigma_i * C_sigma_j))
                        * (1.0 + eta)
                        * np.sqrt(omega[i] * omega[j]))
            elif is_qubit_pair and C_m == 0.0:
                # Only indirect path through coupler
                C_ic = -C_mat[i, coupler_node]
                C_jc = -C_mat[j, coupler_node]
                C_indirect = C_ic * C_jc / C_sigma_coupler
                if C_indirect == 0.0:
                    continue
                g_ij = (C_indirect / (2.0 * np.sqrt(C_sigma_i * C_sigma_j))
                        * np.sqrt(omega[i] * omega[j]))
            else:
                # NN (qubit-coupler) coupling
                if C_m == 0.0:
                    continue
                g_ij = (C_m / (2.0 * np.sqrt(C_sigma_i * C_sigma_j))
                        * np.sqrt(omega[i] * omega[j]))

            g_mat[i, j] = g_ij
            g_mat[j, i] = g_ij

    # --- Perturbative resonator corrections (1:1 mapping) ---
    #
    # Each transmon has exactly one readout resonator. For each transmon
    # we compute four perturbative corrections from the dispersive
    # coupling to its resonator. The coupler does not have a readout
    # resonator in this model.
    #
    # (1) Lamb shift:
    #     delta_omega = g^2 / Delta
    #     (Koch 2007 Eq. 3.11, which is the qubit-frequency shift
    #     arising from vacuum Rabi coupling.)
    #
    # (2) Dispersive shift, including transmon anharmonicity:
    #     chi = (g^2 / Delta) * alpha / (Delta + alpha)
    #     (Koch 2007 Eq. 3.12.)
    #
    # (3) Purcell rate:
    #     Gamma_Purcell = kappa * (g / Delta)^2
    #     (Koch 2007 Eq. 3.3, standard Purcell formula.)
    #
    # (4) Oscillator induced dephasing:
    #       Gamma_phi = 0.5 * kappa * Re[ sqrt((1 + i chi / kappa)^2 + 8 i chi n_th / kappa) - 1 ]
    #       (Clerk and Utami, PRA 75, 042302 (2007) Eq. 44

    lamb_shifts = np.zeros(n_nonlinear)
    dispersive_shifts = np.zeros(n_nonlinear)
    purcell_rates = np.zeros(n_nonlinear)
    photon_dephasing = np.zeros(n_nonlinear)

    for k, r in enumerate(resonators):
        q_idx = r.coupled_qubit_index
        r_idx = n_nonlinear + k
        omega_q = omega[q_idx]
        omega_r = omega[r_idx]
        kappa = r.kappa_ext
        n_th = r.n_thermal
        alpha_q = alpha[q_idx]

        # Qubit-resonator coupling from Blais formula
        C_qr = r.C_coupling
        C_sigma_q = C_mat[q_idx, q_idx]
        C_sigma_r = C_mat[r_idx, r_idx]
        g_qr = (C_qr / (2.0 * np.sqrt(C_sigma_q * C_sigma_r))
                * np.sqrt(omega_q * omega_r))

        delta = omega_q - omega_r
        if abs(delta) < 1e-4:
            import warnings
            warnings.warn(
                f"{labels[q_idx]} is near-resonant with {r.label} "
                f"(Delta = {delta*1e3:.1f} MHz). "
                f"Dispersive approximation unreliable.",
                stacklevel=2,
            )
            continue

        # (1) Lamb shift
        lamb_shifts[q_idx] = g_qr**2 / delta

        # (2) Dispersive shift
        if abs(delta + alpha_q) > 1e-6:
            dispersive_shifts[q_idx] = (g_qr**2 / delta) * (
                alpha_q / (delta + alpha_q)
            )
        else:
            dispersive_shifts[q_idx] = g_qr**2 / delta

        # (3) Purcell rate in GHz
        purcell_rates[q_idx] = kappa / (2 * np.pi) * (g_qr / delta)**2

        # (4) Photon shot noise dephasing
        chi = dispersive_shifts[q_idx]
        if kappa > 0.0:
            arg = (1.0 + 2j * chi / kappa) ** 2 + 8j * chi * n_th / kappa
            photon_dephasing[q_idx] = 0.5 * kappa * np.real(np.sqrt(arg) - 1.0)
        else:
            photon_dephasing[q_idx] = 0.0

    # Assemble a display-only energy array for the verbose print.
    # For transmons/coupler this holds E_J; for resonators it holds
    # the frequency directly (since there is no E_L in this formulation).
    E_display = np.concatenate([E_J_values, resonator_frequencies])

    if verbose:
        _print_quantization_results(
            labels, node_types, E_display, E_C_diag, omega, alpha,
            g_mat, n_nonlinear, n_res, resonators,
            lamb_shifts, dispersive_shifts, purcell_rates, photon_dephasing,
        )

    return FullQuantizedParams(
        node_labels=labels,
        node_types=node_types,
        n_transmons=n_qubits,
        n_nonlinear=n_nonlinear,
        n_resonators=n_res,
        n_total=n_total,
        E_C=E_C_diag,
        E_J=E_display,
        omega=omega,
        anharmonicity=alpha,
        g=g_mat,
        C_matrix=C_mat,
        C_inv=C_inv,
        lamb_shifts=lamb_shifts,
        dispersive_shifts=dispersive_shifts,
        purcell_rates=purcell_rates,
        photon_dephasing_rates=photon_dephasing,
    )


def _print_quantization_results(
    labels, node_types, E_J_or_L, E_C, omega, alpha,
    g_mat, n_nonlinear, n_res, resonators,
    lamb_shifts, dispersive_shifts, purcell_rates, photon_dephasing,
):
    """Print a formatted summary of quantization results."""
    n_total = len(labels)

    print("=" * 70)
    print("Circuit Quantization Results (with Resonators)")
    print("=" * 70)

    # Node parameters. For transmons/coupler the "E" column shows E_J;
    # for resonators it shows the frequency (they don't have a Josephson
    # energy). The f_01 column shows the transition frequency in both cases.
    print(f"\n{'Node':<10} {'Type':<12} {'E_J / f_r':>10}  {'E_J / E_C':>10} {'E_C':>8} "
          f"{'f_01':>8} {'α':>10}")
    print(f"{'':10} {'':12} {'(GHz)':>10} {'':12} {'(GHz)':>8}"
          f"{'(GHz)':>8} {'(MHz)':>10}")
    print("-" * 60)
    for i in range(n_total):
        ntype = "Resonator" if node_types[i] == NodeType.RESONATOR else "Transmon"
        if node_types[i] == NodeType.SQUID_COUPLER:
            ntype = "Coupler"
        print(f"{labels[i]:<10} {ntype:<12} {E_J_or_L[i]:>10.2f} {E_J_or_L[i]/E_C[i]:>10.2f} "
              f"{E_C[i]:>8.4f} {omega[i]:>8.3f} {alpha[i]*1e3:>10.1f}")

    # Coupling strengths among nonlinear nodes
    print(f"\n{'Pair':<14} {'g/2π (MHz)':>11} {'Δ (GHz)':>9} {'g/Δ':>7}")
    print("-" * 43)
    for i in range(n_nonlinear):
        for j in range(i + 1, n_nonlinear):
            if abs(g_mat[i, j]) < 1e-6:
                continue
            delta = abs(omega[i] - omega[j])
            ratio_str = (f"{abs(g_mat[i,j]/delta):.3f}"
                         if delta > 1e-6 else "  inf")
            print(f"{labels[i]}-{labels[j]:<8} {g_mat[i,j]*1e3:>11.2f} "
                  f"{delta:>9.3f} {ratio_str:>7}")

    # Per-qubit resonator corrections
    if n_res > 0:
        print(f"\n{'--- Perturbative Resonator Corrections ---':^66}")
        print(f"{'Qubit':<8} {'Resonator':<10} {'Lamb':>8} {'χ/2π':>10} "
              f"{'T1_Purc':>10} {'Tφ_phot':>10}")
        print(f"{'':8} {'':10} {'(MHz)':>8} {'(MHz)':>10} "
              f"{'(μs)':>10} {'(μs)':>10}")
        print("-" * 66)
        for r in resonators:
            q_idx = r.coupled_qubit_index
            t1_p = (1.0 / purcell_rates[q_idx] / 1e3
                    if purcell_rates[q_idx] > 0 else np.inf)
            t_phi_p = (1.0 / photon_dephasing[q_idx] / 1e3
                       if photon_dephasing[q_idx] > 0 else np.inf)
            print(f"{labels[q_idx]:<8} {r.label:<10} "
                  f"{lamb_shifts[q_idx]*1e3:>8.2f} "
                  f"{dispersive_shifts[q_idx]*1e3:>10.3f} "
                  f"{t1_p:>10.1f} {t_phi_p:>10.1f}")

def to_simulator_params_with_resonator_corrections(
    transmons: list[TransmonCircuit],
    coupler: SQUIDCouplerCircuit,
    resonators: list[ResonatorCircuit],
    qp: FullQuantizedParams,
    apply_lamb_shift: bool = True,
    apply_purcell: bool = True,
    apply_photon_dephasing: bool = True,
    purcell_filter_suppression: float = 1.0,
):
    """
    Convert quantized parameters to gate simulator objects, folding
    resonator effects into effective qubit parameters.

    Each transmon has one resonator, so the corrections are indexed
    directly by qubit.

    Args:
        apply_lamb_shift: Add Lamb shift to qubit frequency.
        apply_purcell: Add Purcell rate to 1/T1.
        apply_photon_dephasing: Add photon shot noise to 1/T_phi.
        purcell_filter_suppression: Multiplicative factor on Purcell rate
            (e.g., 0.02 for a good bandpass filter giving ~50x suppression).

    Returns:
        (qubit_params, coupler_params, couplings, direct_couplings)
    """
    n_qubits = len(transmons)
    coupler_idx = n_qubits

    qubit_params = []
    for i, t in enumerate(transmons):
        omega_eff = qp.omega[i]
        if apply_lamb_shift and qp.lamb_shifts is not None:
            omega_eff += qp.lamb_shifts[i]

        rate_t1 = 1.0 / t.t1 if t.t1 > 0 else 0.0
        if apply_purcell and qp.purcell_rates is not None:
            rate_t1 += qp.purcell_rates[i] * purcell_filter_suppression

        rate_tphi = 1.0 / t.t_phi if t.t_phi > 0 else 0.0
        if apply_photon_dephasing and qp.photon_dephasing_rates is not None:
            rate_tphi += qp.photon_dephasing_rates[i]

        qubit_params.append(TransmonParams(
            label=t.label,
            omega=omega_eff,
            anharmonicity=qp.anharmonicity[i],
            t1=1.0 / rate_t1 if rate_t1 > 0 else np.inf,
            t_phi=1.0 / rate_tphi if rate_tphi > 0 else np.inf,
            n_levels=t.n_levels,
        ))

    coupler_params = CouplerParams(
        omega_idle=qp.omega[coupler_idx],
        anharmonicity=qp.anharmonicity[coupler_idx],
        t1=coupler.t1,
        t_phi=coupler.t_phi,
        n_levels=coupler.n_levels,
    )

    couplings = []
    for i in range(n_qubits):
        g_ic = qp.g[i, coupler_idx]
        if abs(g_ic) > 1e-6:
            couplings.append(CouplingParams(qubit_index=i, g=g_ic))

    direct_couplings = []
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            g_ij = qp.g[i, j]
            if abs(g_ij) > 1e-6:
                direct_couplings.append(
                    DirectCouplingParams(qubit_i=i, qubit_j=j, g=g_ij)
                )

    return qubit_params, coupler_params, couplings, direct_couplings