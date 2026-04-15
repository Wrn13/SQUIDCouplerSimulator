import qutip as qt
import numpy as np

from circuits.example_three_qubits import example_three_qubit_with_resonators
from controller.quantum_system import TransmonCouplerSystem
from controller.visualization import plot_coupling_landscape

def t2_to_tphi(t1:float, t2:float) -> float:
    """Convert T1 and T2 to pure dephasing time Tphi."""
    if t2 >= 2*t1:
        return np.inf  # No pure dephasing
    return 1/(1/t2 - 1/(2*t1))



def main():
    transmons, coupler, couplings, transmon_transmon_couplings = example_three_qubit_with_resonators()
    system_to_simulate = TransmonCouplerSystem(transmons, coupler, couplings, transmon_transmon_couplings)
    print(f"system_to_simulate: {system_to_simulate.n_qubits} qubits, dims={system_to_simulate.dims}")
    print(f"Hilbert space dimension: {np.prod(system_to_simulate.dims)}")

    # --- Coupling landscape for Q0-Q1 ---
    print("\nComputing coupling landscape...")
    omega_c_scan = np.linspace(5.0, 7.5, 150)
    landscape = system_to_simulate.coupling_landscape(omega_c_scan, qubit_pair=(0, 1))
    print(f"  g_eff = 0 at omega_c = {landscape['omega_c_zero']:.3f} GHz")
    plot_coupling_landscape(landscape)
    
    return
    # --- Design CZ pulse ---
    print("\nDesigning CZ pulse...")
    pulse, info = system_to_simulate.make_cz_pulse(
        landscape, target_gate_time=80.0, t_ramp=15.0, pulse_type="flat_top")
    print(f"  Pulse type: {info['pulse_type']}")
    print(f"  Idle point: {info['omega_idle']:.3f} GHz")
    print(f"  Operating point: {info['omega_op']:.3f} GHz")
    print(f"  Gate time: {info['t_gate']:.1f} ns")
    print(f"  ZZ at operating point: {info['zeta_at_op']*1e3:.2f} MHz")

    # --- Extract target unitary from coherent simulation ---
    print("\nExtracting target unitary (coherent simulation)...")
    target_U = system_to_simulate.extract_target_unitary(pulse, info["t_gate"], n_steps=300)
    print(f"  Target U shape: {target_U.shape}")
    print(f"  |det(U)| = {abs(np.linalg.det(target_U)):.6f}")
   

if __name__ == "__main__":
    main()
