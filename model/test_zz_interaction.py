import numpy as np


from controller.quantum_system import TransmonCouplerSystem

from model.test_setups import three_qubits_with_resonators_varying_coupling_capacitance, three_qubits_with_resonators_varying_direct_couplings


def test_zz_interaction_coupler_capacitance_changing():
    coupling_values = np.linspace(1,25,5)
    ZZ_interactions = []
    omega_c_scan = np.linspace(4,7,200)
    for C_coupling in coupling_values:
        transmon_params, coupler_params, coupling_params, direct_couplings = three_qubits_with_resonators_varying_coupling_capacitance(C_coupling)
        system = TransmonCouplerSystem(transmon_params, coupler_params, coupling_params, direct_couplings)
        
        landscape_01 = system.coupling_landscape(omega_c_array=omega_c_scan, qubit_pair=(0,1))
        landscape_12 = system.coupling_landscape(omega_c_array=omega_c_scan, qubit_pair=(1,2))
        landscape_02 = system.coupling_landscape(omega_c_array=omega_c_scan, qubit_pair=(0,1))
        ZZ_interactions.append((landscape_01["zeta_ZZ"], landscape_12["zeta_ZZ"], landscape_02["zeta_ZZ"]))
    
    np.savez("ZZ_vary_coupler_caps.npz", *ZZ_interactions)

    return ZZ_interactions


def test_zz_interaction_direct_coupling_changing():
    coupling_values = np.linspace(.01,1,5)
    ZZ_interactions = []
    omega_c_scan = np.linspace(4,7,200)
    for C_coupling in coupling_values:
        transmon_params, coupler_params, coupling_params, direct_couplings = three_qubits_with_resonators_varying_direct_couplings(C_coupling)
        system = TransmonCouplerSystem(transmon_params, coupler_params, coupling_params, direct_couplings)
        
        landscape_01 = system.coupling_landscape(omega_c_array=omega_c_scan, qubit_pair=(0,1))
        landscape_12 = system.coupling_landscape(omega_c_array=omega_c_scan, qubit_pair=(1,2))
        landscape_02 = system.coupling_landscape(omega_c_array=omega_c_scan, qubit_pair=(0,1))
        ZZ_interactions.append((landscape_01["zeta_ZZ"], landscape_12["zeta_ZZ"], landscape_02["zeta_ZZ"]))

    np.savez("ZZ_vary_direct_caps.npz", *ZZ_interactions)
    return ZZ_interactions