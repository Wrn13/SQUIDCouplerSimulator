from controller.quantizer import quantize_with_resonators, to_simulator_params_with_resonator_corrections
from model.circuit_params import FullQuantizedParams, MutualCapacitance, ResonatorCircuit, SQUIDCouplerCircuit, TransmonCircuit

def one_transmon_varying_resonator_couplings(C_res:float)->FullQuantizedParams:
    """Function to set up a test for 3 transmons + 1 SQUID coupler + 3 readout resonators (one per transmon).
    The variable under test is the resonator coupling strength C_coupling, which we will vary to see its effect on the system parameters and dynamics.
    DO NOT MODIFY!!!!

    Args:
        C_res (float): Capacitance between resonator and qubit, in fF.

    Returns:
        tuple: the full quantized parameters object.
    """
    transmons = [
        TransmonCircuit("Q0", E_J=12, C_shunt=72, t1=50_000, t_phi=70_000),
    ]

    coupler = SQUIDCouplerCircuit(
        E_J_sum=2, d=0.05, C_shunt=200.0,
        phi_ext_idle=0.0, t1=10_000, t_phi=5_000,
    )

    # One resonator per transmon, specified by frequency and impedance
    # (the physical quantities a designer actually chooses).
    resonators = [
        ResonatorCircuit(
            label="R0", coupled_qubit_index=0,
            frequency=6.30, impedance=50.0, C_coupling=C_res,
            kappa_ext=0.002, n_thermal=0.005,
        ),
        
    ]

    # Qubit-qubit and qubit-coupler mutual capacitances only
    # (resonator couplings come from ResonatorCircuit.C_coupling).
    mutual_caps = [
        MutualCapacitance(0, 1, C=4.2),   # Q0-Coupler
    ]

    qp = quantize_with_resonators(transmons, coupler, resonators,
                                  mutual_caps, verbose=True)


    return qp


def three_qubits_with_resonators_varying_coupling_capacitance(C_coupling):
    """
    3 transmons + 1 SQUID coupler + 3 readout resonators (one per transmon).
    """
    transmons = [
        TransmonCircuit("Q0", E_J=15, C_shunt=70.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q1", E_J=15, C_shunt=76.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q2", E_J=15, C_shunt=85.0, t1=50_000, t_phi=70_000),
    ]

    coupler = SQUIDCouplerCircuit(
        E_J_sum=32.9, d=0.05, C_shunt=200.0,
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
            frequency=6.35, impedance=50.0, C_coupling=21,
            kappa_ext=0.002, n_thermal=0.005,
        ),
        ResonatorCircuit(
            label="R2", coupled_qubit_index=2,
            frequency=6.45, impedance=50.0, C_coupling=20.3,
            kappa_ext=0.002, n_thermal=0.005,
        ),
    ]

    # Qubit-qubit and qubit-coupler mutual capacitances only
    # (resonator couplings come from ResonatorCircuit.C_coupling).
    mutual_caps = [
        MutualCapacitance(0, 3, C=C_coupling),   # Q0-Coupler
        MutualCapacitance(1, 3, C=C_coupling + 0.3),   # Q1-Coupler
        MutualCapacitance(2, 3, C=C_coupling + 0.6),   # Q2-Coupler
        MutualCapacitance(0, 1, C=0.1),  # Q0-Q1
        MutualCapacitance(0, 2, C=0.1),  # Q0-Q2
        MutualCapacitance(1, 2, C=0.1),  # Q1-Q2
    ]

    qp = quantize_with_resonators(transmons, coupler, resonators,
                                  mutual_caps, verbose=True)

    q_params, c_params, couplings, direct = to_simulator_params_with_resonator_corrections(
        transmons, coupler, resonators, qp,
        purcell_filter_suppression=0.02,
    )

    return (q_params, c_params, couplings, direct)

def three_qubits_with_resonators_varying_direct_couplings(C_coupling):
    """
    3 transmons + 1 SQUID coupler + 3 readout resonators (one per transmon).
    """
    transmons = [
        TransmonCircuit("Q0", E_J=15, C_shunt=70.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q1", E_J=15, C_shunt=76.0, t1=50_000, t_phi=70_000),
        TransmonCircuit("Q2", E_J=15, C_shunt=85.0, t1=50_000, t_phi=70_000),
    ]

    coupler = SQUIDCouplerCircuit(
        E_J_sum=32.9, d=0.05, C_shunt=200.0,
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
            frequency=6.35, impedance=50.0, C_coupling=21,
            kappa_ext=0.002, n_thermal=0.005,
        ),
        ResonatorCircuit(
            label="R2", coupled_qubit_index=2,
            frequency=6.45, impedance=50.0, C_coupling=20.3,
            kappa_ext=0.002, n_thermal=0.005,
        ),
    ]

    # Qubit-qubit and qubit-coupler mutual capacitances only
    # (resonator couplings come from ResonatorCircuit.C_coupling).
    mutual_caps = [
        MutualCapacitance(0, 3, C=4),   # Q0-Coupler
        MutualCapacitance(1, 3, C=4.2),   # Q1-Coupler
        MutualCapacitance(2, 3, C=4.1),   # Q2-Coupler
        MutualCapacitance(0, 1, C=C_coupling),  # Q0-Q1
        MutualCapacitance(0, 2, C=C_coupling),  # Q0-Q2
        MutualCapacitance(1, 2, C=C_coupling),  # Q1-Q2
    ]

    qp = quantize_with_resonators(transmons, coupler, resonators,
                                  mutual_caps, verbose=True)

    q_params, c_params, couplings, direct = to_simulator_params_with_resonator_corrections(
        transmons, coupler, resonators, qp,
        purcell_filter_suppression=0.02,
    )

    return (q_params, c_params, couplings, direct)