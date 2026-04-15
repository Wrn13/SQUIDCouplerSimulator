from controller.quantizer import quantize_with_resonators, to_simulator_params_with_resonator_corrections
from model.circuit_params import MutualCapacitance, ResonatorCircuit, SQUIDCouplerCircuit, TransmonCircuit


def example_three_qubit_with_resonators():
    """
    Full quantization of 3 qubits + coupler + 3 readout resonators.
    """
    transmons = [
        TransmonCircuit("Q0", E_J=14.3, C_shunt=85.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q1", E_J=15.5, C_shunt=85.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q2", E_J=17.0, C_shunt=85.0, t1=50_000, t_phi=70_000),
    ]

    coupler = SQUIDCouplerCircuit(
        E_J_sum=32.9, d=0.05, C_shunt=75.0,
        phi_ext_idle=0.0, t1=10_000, t_phi=5_000,
    )

    # Readout resonators: one per qubit, designed at ~6.3-6.5 GHz
    # Using the factory method for clarity.
    resonators = [
        ResonatorCircuit.from_frequency_and_impedance(
            label="R0", coupled_qubit_index=0,
            omega_r=6.30, Z_r=50.0, kappa_ext=0.002, n_thermal=0.005,
        ),
        ResonatorCircuit.from_frequency_and_impedance(
            label="R1", coupled_qubit_index=1,
            omega_r=6.35, Z_r=50.0, kappa_ext=0.002, n_thermal=0.005,
        ),
        ResonatorCircuit.from_frequency_and_impedance(
            label="R2", coupled_qubit_index=2,
            omega_r=6.45, Z_r=50.0, kappa_ext=0.002, n_thermal=0.005,
        ),
    ]

    # Node indices: Q0=0, Q1=1, Q2=2, Coupler=3, R0=4, R1=5, R2=6

    mutual_caps = [
        # Qubit-coupler (strong, ~80-90 MHz coupling)
        MutualCapacitance(0, 3, C=4.2),
        MutualCapacitance(1, 3, C=4.5),
        MutualCapacitance(2, 3, C=4.3),
        # Direct qubit-qubit (weak, ~3-6 MHz coupling)
        MutualCapacitance(0, 1, C=0.35),
        MutualCapacitance(0, 2, C=0.15),
        MutualCapacitance(1, 2, C=0.30),
        # Qubit-resonator (each qubit to its own resonator)
        # ~5-8 fF gives qubit-resonator g ~ 100-150 MHz
        MutualCapacitance(0, 4, C=6.0),   # Q0-R0
        MutualCapacitance(1, 5, C=6.0),   # Q1-R1
        MutualCapacitance(2, 6, C=6.0),   # Q2-R2
        # Cross-couplings: qubit to OTHER resonators (parasitic)
        # These are small but nonzero in a compact layout.
        MutualCapacitance(0, 5, C=0.1),   # Q0-R1 (parasitic)
        MutualCapacitance(1, 4, C=0.1),   # Q1-R0 (parasitic)
        MutualCapacitance(1, 6, C=0.1),   # Q1-R2 (parasitic)
        MutualCapacitance(2, 5, C=0.1),   # Q2-R1 (parasitic)
        # Coupler-resonator (parasitic, should be small)
        MutualCapacitance(3, 4, C=0.05),  # Coupler-R0
        MutualCapacitance(3, 5, C=0.05),  # Coupler-R1
        MutualCapacitance(3, 6, C=0.05),  # Coupler-R2
    ]

    # Quantize the full circuit
    qp = quantize_with_resonators(transmons, coupler, resonators,
                                  mutual_caps, verbose=True)

    # Convert to simulator params with Purcell filter
    # (suppression factor of 0.02 = ~50x reduction from a good filter)
    print("\n" + "=" * 70)
    print("Simulator Parameters (with Purcell filter, suppression=0.02)")
    print("=" * 70)

    q_params, c_params, couplings, direct = \
        to_simulator_params_with_resonator_corrections(
            transmons, coupler, resonators, qp,
            purcell_filter_suppression=0.02,
        )

    for qp_ in q_params:
        print(f"  {qp_.label}: f={qp_.omega:.3f} GHz, "
              f"α={qp_.anharmonicity*1e3:.1f} MHz, "
              f"T1={qp_.t1/1e3:.1f} μs, Tφ={qp_.t_phi/1e3:.1f} μs")
    print(f"  Coupler: f={c_params.omega_idle:.3f} GHz, "
          f"T1={c_params.t1/1e3:.1f} μs, Tφ={c_params.t_phi/1e3:.1f} μs")

    return (q_params, c_params, couplings, direct)