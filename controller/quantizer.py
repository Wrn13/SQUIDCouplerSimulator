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
        C[idx, idx] = r.C_shunt

    # Mutual capacitances
    for mc in mutual_caps:
        i, j = mc.node_i, mc.node_j
        if i == j:
            raise ValueError(f"Self-coupling in MutualCapacitance: {i}")
        if max(i, j) >= n_total:
            raise ValueError(
                f"Node index out of range: ({i}, {j}) for {n_total} nodes."
            )
        C[i, i] += mc.C
        C[j, j] += mc.C
        C[i, j] -= mc.C
        C[j, i] -= mc.C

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

    For nonlinear nodes (transmons, coupler):
        omega = sqrt(8 E_J E_C) - E_C
        alpha = -E_C
        n_zpf = (E_J / 32 E_C)^{1/4}

    For linear nodes (resonators):
        omega = sqrt(8 E_L E_C)
        alpha = 0
        n_zpf = (E_L / 32 E_C)^{1/4}

    The resonator formula deserves explanation. A bare LC oscillator
    has omega = 1/sqrt(LC). In the charging energy / inductive energy
    language:
        E_C = e^2 / (2 C_total)
        E_L = (Phi_0/2pi)^2 / L
        omega = sqrt(8 E_L E_C)

    This is the harmonic limit of the transmon formula (no -E_C
    correction, since there's no anharmonicity). The factor of 8
    comes from the same algebra as the transmon case — it's
    4 * sqrt(2) * sqrt(E_C * E_L) in natural units, which reduces
    to 1/sqrt(LC) in SI.

    Coupling strengths between all node pairs use the same formula:
        g_{ij} = 4 E_{C,ij} n_{zpf,i} n_{zpf,j}
    regardless of whether the nodes are linear or nonlinear.
    """
    n_qubits = len(transmons)
    n_res = len(resonators)
    n_nonlinear = n_qubits + 1
    n_total = n_nonlinear + n_res

    # --- Build and invert capacitance matrix ---
    C_mat = build_full_capacitance_matrix(
        transmons, coupler, resonators, mutual_caps
    )
    C_inv = np.linalg.inv(C_mat)
    E_C_mat = _EC_PREFACTOR * C_inv
    E_C_diag = np.diag(E_C_mat)

    # --- Josephson / inductive energies ---
    # Nonlinear nodes: E_J from junction parameters
    # Linear nodes: E_L from inductance
    E_J_or_L = np.zeros(n_total)
    for i in range(n_qubits):
        E_J_or_L[i] = transmons[i].E_J
    E_J_or_L[n_qubits] = coupler.E_J_idle()
    for k, r in enumerate(resonators):
        E_J_or_L[n_nonlinear + k] = r.E_L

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
    omega = np.zeros(n_total)
    alpha = np.zeros(n_total)

    for i in range(n_total):
        plasma = np.sqrt(8.0 * E_J_or_L[i] * E_C_diag[i])

        if node_types[i] == NodeType.RESONATOR:
            # Harmonic oscillator: no anharmonicity correction
            omega[i] = plasma
            alpha[i] = 0.0
        else:
            # Transmon: leading-order anharmonicity correction
            omega[i] = plasma - E_C_diag[i]
            alpha[i] = -E_C_diag[i]

    # Coupling strengths.
    #
    # Qubit-coupler and qubit-resonator couplings use the standard formula:
    #   g_{ij} = (C_{m,ij} / (2 sqrt(C_Sigma_i * C_Sigma_j))) * sqrt(w_i * w_j)
    #
    # Qubit-qubit couplings include the indirect capacitive path through the
    # coupler node, following Yan et al., Phys. Rev. Applied 10, 054062 (2018),
    # Appendix A, Eqs. (A23, A24):
    #   g_{j} = (C_{jc} / (2 sqrt(C_j * C_c))) * sqrt(w_i * w_j)
    #   g_{ij} = (C_ij / (2 sqrt(C_Sigma_i * C_Sigma_j)))
    #            * (1+ eta) * sqrt(w_i * w_j)

    # Build a lookup of mutual capacitances by node pair
    mutual_cap_lookup: dict[tuple[int, int], float] = {}
    for mc in mutual_caps:
        key = (min(mc.node_i, mc.node_j), max(mc.node_i, mc.node_j))
        mutual_cap_lookup[key] = mc.C

    def _get_Cm(node_a: int, node_b: int) -> float:
        key = (min(node_a, node_b), max(node_a, node_b))
        return mutual_cap_lookup.get(key, 0.0)

    coupler_node = n_qubits
    C_coupler = C_mat[coupler_node, coupler_node]

    g_mat = np.zeros((n_nonlinear, n_nonlinear))
    for i in range(n_nonlinear):
        for j in range(i + 1, n_nonlinear):
            C_ij = _get_Cm(i, j)
            C_sigma_i = C_mat[i, i]
            C_sigma_j = C_mat[j, j]

            is_qubit_pair = (i < n_qubits) and (j < n_qubits)

            if is_qubit_pair and C_ij > 0.0:
                # NNN coupling: Yan et al. Eq. (A24)
                C_ic = _get_Cm(i, coupler_node)
                C_jc = _get_Cm(j, coupler_node)
                eta = (C_ic * C_jc) / (C_ij * C_coupler)
                g_ij = (C_ij / (2.0 * np.sqrt(C_sigma_i * C_sigma_j))
                        * (1.0 + eta)
                        * np.sqrt(omega[i] * omega[j]))
            elif is_qubit_pair and C_ij == 0.0:
                # No direct qubit-qubit capacitance, but indirect path
                # through coupler may still exist:
                # g_{ij} = (C_{ic} * C_{jc} / C_c)
                #          / (2 sqrt(C_Sigma_i * C_Sigma_j)) * sqrt(w_i * w_j)
                C_ic = _get_Cm(i, coupler_node)
                C_jc = _get_Cm(j, coupler_node)
                C_indirect = C_ic * C_jc / C_coupler
                if C_indirect == 0.0:
                    continue
                g_ij = (C_indirect / (2.0 * np.sqrt(C_sigma_i * C_sigma_j))
                        * np.sqrt(omega[i] * omega[j]))
            else:
                # NN coupling (qubit-coupler): Yan et al. Eqs. (A23)
                if C_ij == 0.0:
                    continue
                g_ij = (C_ij / (2.0 * np.sqrt(C_sigma_i * C_sigma_j))
                        * np.sqrt(omega[i] * omega[j]))

            g_mat[i, j] = g_ij
            g_mat[j, i] = g_ij
    # --- Perturbative resonator corrections ---
    chi = np.zeros((n_nonlinear, n_res))
    purcell_rates = np.zeros((n_nonlinear, n_res))
    photon_dephasing = np.zeros((n_nonlinear, n_res))

    for k, res in enumerate(resonators):
        r_idx = n_nonlinear + k
        omega_r = omega[r_idx]
        kappa = res.kappa_ext
        n_th = res.n_thermal
        C_sigma_r = C_mat[r_idx, r_idx]

        for q in range(n_nonlinear):
            # Compute g_{q,r} from the mutual capacitance directly
            C_qr = _get_Cm(q, r_idx)
            if C_qr == 0.0:
                continue
            C_sigma_q = C_mat[q, q]
            g_qr = (C_qr / (2.0 * np.sqrt(C_sigma_q * C_sigma_r))
                    * np.sqrt(omega[q] * omega_r))

            if abs(g_qr) < 1e-8:
                continue

            delta = omega[q] - omega_r
            if abs(delta) < 1e-4:
                import warnings
                warnings.warn(
                    f"{labels[q]} is near-resonant with {labels[r_idx]} "
                    f"(Delta = {delta*1e3:.1f} MHz). "
                    f"Dispersive approximation unreliable.",
                    stacklevel=2,
                )
                continue

            alpha_q = alpha[q]

            # Dispersive shift (transmon expression including anharmonicity)
            if abs(delta + alpha_q) > 1e-6:
                chi[q, k] = (g_qr**2 / delta) * (alpha_q / (delta + alpha_q))
            else:
                chi[q, k] = g_qr**2 / delta

            # Purcell decay rate
            purcell_rates[q, k] = kappa * (g_qr / delta)**2

            # Photon shot noise dephasing (broad-resonator limit)
            photon_dephasing[q, k] = 8.0 * chi[q, k]**2 * n_th / kappa


    if verbose:
        _print_quantization_results(
            labels, node_types, E_J_or_L, E_C_diag, omega, alpha,
            g_mat, n_nonlinear, n_res, chi, purcell_rates,
            photon_dephasing, resonators,
        )

    return FullQuantizedParams(
        node_labels=labels,
        node_types=node_types,
        n_transmons=n_qubits,
        n_nonlinear=n_nonlinear,
        n_resonators=n_res,
        n_total=n_total,
        E_C=E_C_diag,
        E_J=E_J_or_L,
        omega=omega,
        anharmonicity=alpha,
        g=g_mat,
        C_matrix=C_mat,
        C_inv=C_inv,
        chi=chi,
        purcell_rates=purcell_rates,
        photon_dephasing_rates=photon_dephasing,
    )


def _print_quantization_results(
    labels, node_types, E_J_or_L, E_C, omega, alpha,
    g_mat, n_nonlinear, n_res, chi, purcell_rates,
    photon_dephasing, resonators,
):
    """Print a formatted summary of quantization results."""
    n_total = len(labels)

    print("=" * 70)
    print("Circuit Quantization Results (with Resonators)")
    print("=" * 70)

    # Node parameters
    print(f"\n{'Node':<10} {'Type':<12} {'E_J/E_L':>8} {'E_C':>8} "
          f"{'f_01':>8} {'α':>10}")
    print(f"{'':10} {'':12} {'(GHz)':>8} {'(GHz)':>8} "
          f"{'(GHz)':>8} {'(MHz)':>10}")
    print("-" * 58)
    for i in range(n_total):
        ntype = "Resonator" if node_types[i] == NodeType.RESONATOR else "Transmon"
        if node_types[i] == NodeType.SQUID_COUPLER:
            ntype = "Coupler"
        print(f"{labels[i]:<10} {ntype:<12} {E_J_or_L[i]:>8.2f} "
              f"{E_C[i]:>8.4f} {omega[i]:>8.3f} {alpha[i]*1e3:>10.1f}")

    # Coupling strengths
    print(f"\n{'Pair':<14} {'g/2π (MHz)':>11} {'Δ (GHz)':>9} {'g/Δ':>7}")
    print("-" * 43)
    n_g = g_mat.shape[0]  # use actual matrix size
    for i in range(n_g):
        for j in range(i + 1, n_g):
            if abs(g_mat[i, j]) < 1e-6:
                continue
            delta = abs(omega[i] - omega[j])
            ratio_str = (f"{abs(g_mat[i,j]/delta):.3f}"
                         if delta > 1e-6 else "  inf")
            print(f"{labels[i]}-{labels[j]:<8} {g_mat[i,j]*1e3:>11.2f} "
                  f"{delta:>9.3f} {ratio_str:>7}")

    # Resonator corrections on nonlinear nodes
    if n_res > 0:
        print(f"\n{'--- Perturbative Resonator Corrections ---':^70}")
        print(f"{'Qubit':<8} {'Resonator':<10} {'χ/2π':>10} "
              f"{'T1_Purcell':>12} {'Tφ_photon':>12}")
        print(f"{'':8} {'':10} {'(MHz)':>10} {'(μs)':>12} {'(μs)':>12}")
        print("-" * 54)

        for k, res in enumerate(resonators):
            for q in range(n_nonlinear):
                if abs(chi[q, k]) < 1e-10:
                    continue
                t1_p = (1.0 / purcell_rates[q, k] / 1e3
                        if purcell_rates[q, k] > 0 else np.inf)
                t_phi_p = (1.0 / photon_dephasing[q, k] / 1e3
                           if photon_dephasing[q, k] > 0 else np.inf)
                print(f"{labels[q]:<8} {labels[n_nonlinear + k]:<10} "
                      f"{chi[q,k]*1e3:>10.3f} {t1_p:>12.1f} "
                      f"{t_phi_p:>12.1f}")


def to_simulator_params_with_resonator_corrections(
    transmons: list[TransmonCircuit],
    coupler: SQUIDCouplerCircuit,
    resonators: list[ResonatorCircuit],
    qp: FullQuantizedParams,
    apply_purcell: bool = True,
    apply_photon_dephasing: bool = True,
    purcell_filter_suppression: float = 1.0,
)-> tuple[list[TransmonParams], CouplerParams, list[CouplingParams], list[DirectCouplingParams]]:
    """
    Convert quantized parameters to gate simulator objects, folding
    resonator effects into effective T1 and T_phi.

    The resonators are NOT added to the Hilbert space. Their effects
    enter only as modified decoherence rates on the nonlinear nodes.

    Args:
        transmons: Original transmon circuit definitions (for T1, T_phi).
        coupler: Coupler circuit definition.
        resonators: Resonator definitions (for identifying which qubit).
        qp: Output of quantize_with_resonators().
        apply_purcell: Include Purcell decay correction.
        apply_photon_dephasing: Include photon shot noise dephasing.
        purcell_filter_suppression: Factor by which Purcell rates are
            reduced (e.g., 0.01 for a good bandpass filter). Applied
            uniformly to all resonators.

    Returns:
        (qubit_params, coupler_params, couplings, direct_couplings)
        ready for TransmonCouplerSystem.
    """

    n_qubits = len(transmons)
    coupler_idx = n_qubits

    # --- Qubit parameters with resonator corrections ---
    qubit_params = []
    for i, t in enumerate(transmons):
        # Start with intrinsic rates
        rate_t1 = 1.0 / t.t1 if t.t1 > 0 else 0.0
        rate_tphi = 1.0 / t.t_phi if t.t_phi > 0 else 0.0

        # Sum Purcell contributions from ALL resonators
        # (not just the qubit's "own" resonator — every resonator the
        # qubit has nonzero coupling to contributes)
        if apply_purcell and qp.purcell_rates is not None:
            for k in range(qp.n_resonators):
                rate_t1 += (qp.purcell_rates[i, k]
                            * purcell_filter_suppression)

        if apply_photon_dephasing and qp.photon_dephasing_rates is not None:
            for k in range(qp.n_resonators):
                rate_tphi += qp.photon_dephasing_rates[i, k]

        qubit_params.append(TransmonParams(
            label=t.label,
            omega=qp.omega[i],
            anharmonicity=qp.anharmonicity[i],
            t1=1.0 / rate_t1 if rate_t1 > 0 else np.inf,
            t_phi=1.0 / rate_tphi if rate_tphi > 0 else np.inf,
            n_levels=t.n_levels,
        ))

    # --- Coupler parameters with resonator corrections ---
    rate_t1_c = 1.0 / coupler.t1 if coupler.t1 > 0 else 0.0
    rate_tphi_c = 1.0 / coupler.t_phi if coupler.t_phi > 0 else 0.0

    if apply_purcell and qp.purcell_rates is not None:
        for k in range(qp.n_resonators):
            rate_t1_c += (qp.purcell_rates[coupler_idx, k]
                          * purcell_filter_suppression)

    if apply_photon_dephasing and qp.photon_dephasing_rates is not None:
        for k in range(qp.n_resonators):
            rate_tphi_c += qp.photon_dephasing_rates[coupler_idx, k]

    coupler_params = CouplerParams(
        omega_idle=qp.omega[coupler_idx],
        anharmonicity=qp.anharmonicity[coupler_idx],
        t1=1.0 / rate_t1_c if rate_t1_c > 0 else np.inf,
        t_phi=1.0 / rate_tphi_c if rate_tphi_c > 0 else np.inf,
        n_levels=coupler.n_levels,
    )

    # --- Couplings: only between nonlinear nodes ---
    # Qubit-coupler
    couplings = []
    for i in range(n_qubits):
        g_ic = qp.g[i, coupler_idx]
        if abs(g_ic) > 1e-6:
            couplings.append(CouplingParams(qubit_index=i, g=g_ic))

    # Direct qubit-qubit
    direct_couplings = []
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            g_ij = qp.g[i, j]
            if abs(g_ij) > 1e-6:
                direct_couplings.append(
                    DirectCouplingParams(qubit_i=i, qubit_j=j, g=g_ij)
                )

    return qubit_params, coupler_params, couplings, direct_couplings