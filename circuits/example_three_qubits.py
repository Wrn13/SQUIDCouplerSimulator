from controller.quantizer import quantize_with_resonators, to_simulator_params_with_resonator_corrections
from model.circuit_params import MutualCapacitance, ResonatorCircuit, SQUIDCouplerCircuit, TransmonCircuit


def example_three_qubit_with_resonators():
    """
    3 transmons + 1 SQUID coupler + 3 readout resonators (one per transmon).
    """
    transmons = [
        TransmonCircuit("Q0", E_J=14, C_shunt=70.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q1", E_J=14, C_shunt=72.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q2", E_J=14, C_shunt=85.0, t1=50_000, t_phi=70_000),
    ]

    coupler = SQUIDCouplerCircuit(
        E_J_sum=32.9, d=0.05, C_shunt=200.0, # 32.9
        phi_ext_idle=0.0, t1=10_000, t_phi=5_000,
    )

    # One resonator per transmon, specified by frequency and impedance
    # (the physical quantities a designer actually chooses).
    resonators = [
        ResonatorCircuit(
            label="R0", coupled_qubit_index=0,
            frequency=6.30, impedance=50.0, C_coupling=20,
            kappa_ext=0.002, n_thermal=0.005,
        ),
        ResonatorCircuit(
            label="R1", coupled_qubit_index=1,
            frequency=6.35, impedance=50.0, C_coupling=20,
            kappa_ext=0.002, n_thermal=0.005,
        ),
        ResonatorCircuit(
            label="R2", coupled_qubit_index=2,
            frequency=6.45, impedance=50.0, C_coupling=20,
            kappa_ext=0.002, n_thermal=0.005,
        ),
    ]

    # Qubit-qubit and qubit-coupler mutual capacitances only
    # (resonator couplings come from ResonatorCircuit.C_coupling).
    mutual_caps = [
        MutualCapacitance(0, 3, C=4),   # Q0-Coupler
        MutualCapacitance(1, 3, C=4.2),   # Q1-Coupler
        MutualCapacitance(2, 3, C=4.3),   # Q2-Coupler
        MutualCapacitance(0, 1, C=0.1),  # Q0-Q1
        MutualCapacitance(0, 2, C=0.1),  # Q0-Q2
        MutualCapacitance(1, 2, C=0.1),  # Q1-Q2
    ]

    qp = quantize_with_resonators(transmons, coupler, resonators,
                                  mutual_caps, verbose=True)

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