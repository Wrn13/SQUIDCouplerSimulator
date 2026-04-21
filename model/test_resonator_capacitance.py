from matplotlib import pyplot as plt
import numpy as np

from model.circuit_params import FullQuantizedParams
from model.test_setups import one_transmon_varying_resonator_couplings


def test_resonator_capacitcance_effects():
    lamb_shifts = []
    dispersive_shifts = []
    purcell_T1 = []
    photon_dephasing = []

    capacitances = np.geomspace(1, 256, num=12)  # From 0.0625 fF to 128 fF in powers of 2
    for C_res in capacitances:
        quantized_params:FullQuantizedParams = one_transmon_varying_resonator_couplings(C_res)
        lamb_shifts.append(quantized_params.lamb_shifts[0] * 1e3)
        dispersive_shifts.append(quantized_params.dispersive_shifts[0] * 1e3)
        purcell_T1.append(1/quantized_params.purcell_rates[0] / 1e3)  # Convert from ns to μs
        photon_dephasing.append(1/quantized_params.photon_dephasing_rates[0] / 1e3)
   
    
    #plt.plot(capacitances, lamb_shifts, label="Lamb shift")
    plt.plot(capacitances, dispersive_shifts, label="Dispersive shift")
    plt.xlabel("Resonator-Qubit Coupling Capacitance (fF)")
    plt.ylabel("Dispersive Shift (MHz)")
    plt.xscale("log")
    plt.title("Dispersive Shift vs Resonator Coupling")
    plt.legend()
    plt.savefig("dispersive_shift_vs_coupling.png", dpi=300)
    plt.show()

    plt.plot(capacitances, purcell_T1, label="Purcell T1")
    plt.plot(capacitances, photon_dephasing, label=r"Oscillator Induced Dephasing $T_{phi}$")
    plt.xlabel("Resonator-Qubit Coupling Capacitance (fF)")
    plt.ylabel("Time (μs)")
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Resonator Photon Loss and Dephasing vs Resonator Coupling")
    plt.legend()
    plt.savefig("resonator_coupling_effects.png", dpi=300)
    plt.show()