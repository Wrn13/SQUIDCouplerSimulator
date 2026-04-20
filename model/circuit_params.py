from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import numpy as np



# ---------------------------------------------------------------------------
# Physical constants and unit conversion
# ---------------------------------------------------------------------------

_e = 1.602176634e-19          # Elementary charge (C)
_h = 6.62607015e-34           # Planck constant (J·s)
_Phi0 = _h / (2 * _e)        # Flux quantum (Wb)

# Prefactor for converting inverse capacitance (in 1/fF) to charging
# energy (in GHz as E/h).
#
# Derivation:
#   E_C = e^2 C_inv / 2           [Joules, C_inv in 1/F]
#   E_C / h = e^2 C_inv / (2h)    [Hz]
#
#   If C is in fF, then C_inv (from inverting C in fF) has units 1/fF.
#   C_inv [1/F] = C_inv [1/fF] * 1e15
#
#   E_C / h [GHz] = (e^2 / (2h)) * C_inv[1/fF] * 1e15 * 1e-9
#                  = (e^2 / (2h)) * 1e6 * C_inv[1/fF]
#
# Numerically: e^2/(2h) = 1.93678e-5  Hz·F
# So the prefactor is 1.93678e-5 * 1e6 = 19.3678  GHz / (1/fF)
_EC_PREFACTOR = _e**2 / (2 * _h) * 1e6   # ≈ 19.368 GHz per (1/fF)



class NodeType(Enum):
    """Types of nodes in the circuit."""
    TRANSMON = auto()      # Nonlinear: cosine potential
    SQUID_COUPLER = auto() # Nonlinear: flux-tunable cosine
    RESONATOR = auto()     # Linear: quadratic potential

# ---------------------------------------------------------------------------
# Circuit parameter data classes
# ---------------------------------------------------------------------------

@dataclass
class TransmonCircuit:
    """
    Physical parameters for a fixed-frequency transmon qubit.

    Attributes:
        label: Human-readable identifier for the qubit.
        E_J: Josephson energy E_J/h, in GHz.
        C_shunt: Shunt capacitance, in fF.
        t1: Intrinsic energy relaxation time (from dielectric loss, QP
            tunneling, etc. — excludes Purcell), in ns.
        t_phi: Intrinsic pure dephasing time (from charge/flux noise —
            excludes photon shot noise), in ns.
        n_levels: Truncation dimension for the transmon Hilbert space.
        node_type: Classification tag; do not override.
    """
    label: str
    E_J: float
    C_shunt: float
    t1: float
    t_phi: float
    n_levels: int = 4
    node_type: NodeType = NodeType.TRANSMON


@dataclass
class SQUIDCouplerCircuit:
    """
    Physical parameters for a flux-tunable SQUID coupler.

    Attributes:
        E_J_sum: Total Josephson energy E_{J1} + E_{J2}, in GHz.
        d: Junction asymmetry (E_{J1} - E_{J2}) / (E_{J1} + E_{J2}),
            dimensionless in [-1, 1]. Zero for symmetric SQUIDs.
        C_shunt: Shunt capacitance, in fF.
        phi_ext_idle: External flux at the idle operating point, in
            units of Phi_0. Zero corresponds to the upper sweet spot.
        t1: Intrinsic energy relaxation time, in ns.
        t_phi: Intrinsic pure dephasing time (includes flux noise
            contribution if biased away from sweet spot), in ns.
        n_levels: Truncation dimension.
        node_type: Classification tag; do not override.
    """
    E_J_sum: float
    d: float
    C_shunt: float
    phi_ext_idle: float
    t1: float
    t_phi: float
    n_levels: int = 4
    node_type: NodeType = NodeType.SQUID_COUPLER

    def E_J(self, phi_ext: float) -> float:
        phase = np.pi * phi_ext
        cos_phase = np.cos(phase)
        if abs(cos_phase) < 1e-12:
            return self.E_J_sum * abs(self.d)
        return self.E_J_sum * abs(cos_phase) * np.sqrt(
            1.0 + self.d**2 * np.tan(phase)**2
        )

    def E_J_idle(self) -> float:
        return self.E_J(self.phi_ext_idle)


@dataclass
class ResonatorCircuit:
    """
    Physical parameters for a readout resonator (linear LC oscillator)
    dedicated to a single transmon.

    Defined by its resonant frequency and characteristic impedance,
    which is how superconducting resonators are specified in the
    literature. The inductance and capacitance are:
        L_r = Z_r / (2π f_r)
        C_r = 1 / (2π f_r Z_r)

    Attributes:
        coupled_qubit_index: Index into the transmons list; this
            resonator reads out exactly that qubit.
        frequency: Resonant frequency f_r, in GHz. Typical: 5-8 GHz,
            detuned ~1-2 GHz from the qubit.
        impedance: Characteristic impedance Z_r = sqrt(L_r / C_r),
            in Ohms. Typical: 50 Ω for coplanar waveguide, up to a few
            kΩ for high-impedance lumped-element designs.
        C_coupling: Mutual capacitance between this resonator and its
            coupled qubit, in fF. Determines the qubit-resonator
            coupling strength g.
        kappa_ext: External decay rate to the feedline (resonator
            linewidth), in GHz. Typical: 1-5 MHz = 0.001-0.005 GHz.
        n_thermal: Residual thermal photon population, dimensionless.
            Typical: 1e-3 to 1e-2 for well-filtered cryostats.
        node_type: Classification tag; do not override.
    """
    label: str
    coupled_qubit_index: int
    frequency: float
    impedance: float
    C_coupling: float
    kappa_ext: float
    n_thermal: float = 0.005
    node_type: NodeType = NodeType.RESONATOR

    @property
    def inductance_nH(self) -> float:
        """Inductance L_r = Z_r / (2π f_r), in nH."""
        omega_SI = 2.0 * np.pi * self.frequency * 1e9
        L_SI = self.impedance / omega_SI
        return L_SI * 1e9

    @property
    def capacitance_fF(self) -> float:
        """Capacitance C_r = 1 / (2π f_r Z_r), in fF."""
        omega_SI = 2.0 * np.pi * self.frequency * 1e9
        C_SI = 1.0 / (self.impedance * omega_SI)
        return C_SI * 1e15


@dataclass
class MutualCapacitance:
    """
    Mutual capacitance between two non-resonator nodes
    (qubit-qubit or qubit-coupler).

    Resonator-qubit couplings are specified via ResonatorCircuit.C_coupling,
    not through this class.

    Attributes:
        node_i: Index of first node in the global node ordering
            [Q_0, ..., Q_{N-1}, Coupler, R_0, ..., R_{N-1}].
        node_j: Index of second node. Must differ from node_i and
            neither can be a resonator node.
        C: Mutual capacitance, in fF, positive.
    """
    node_i: int
    node_j: int
    C: float


# ---------------------------------------------------------------------------
# Quantized output
# ---------------------------------------------------------------------------

@dataclass
class FullQuantizedParams:
    """
    All Hamiltonian parameters from circuit quantization with resonators.

    Attributes:
        node_labels: Human-readable labels for every node, in global
            ordering [Q_0..Q_{N-1}, Coupler, R_0..R_{N-1}].
        node_types: NodeType enum for each node, same ordering.
        n_transmons: Number of transmon qubits, N.
        n_nonlinear: Number of nonlinear nodes = N + 1 (qubits + coupler).
        n_resonators: Number of resonators, M (typically M = N).
        n_total: Total number of nodes = N + 1 + M.
        E_C: Charging energies E_{C,i}/h for every node, shape (n_total,),
            in GHz.
        E_J: Josephson (for transmons/coupler) or inductive (for
            resonators) energies, shape (n_total,), in GHz.
        omega: Transition frequencies f_01 (not angular frequency) for
            every node, shape (n_total,), in GHz.
        anharmonicity: Anharmonicity alpha for every node, shape
            (n_total,), in GHz. Zero for resonator nodes.
        g: Coupling strength matrix among nonlinear nodes only, shape
            (n_nonlinear, n_nonlinear), symmetric, in GHz. Resonator
            couplings are captured via the perturbative corrections,
            not this matrix.
        C_matrix: Full Maxwell capacitance matrix for all nodes, shape
            (n_total, n_total), in fF. Diagonal = total capacitance at
            each node; off-diagonal = negative of mutual capacitance.
        C_inv: Inverse of C_matrix, in 1/fF.
        lamb_shifts: Qubit frequency shifts from virtual photon exchange
            with readout resonators, shape (n_nonlinear,), in GHz.
            Entry i is the Lamb shift on node i; zero for nodes without
            a dedicated resonator (including the coupler).
        dispersive_shifts: Dispersive shifts chi (per photon) for each
            nonlinear node, shape (n_nonlinear,), in GHz. The qubit
            frequency shifts by 2·chi per photon in its resonator.
        purcell_rates: Purcell decay rates induced by readout resonator
            coupling, shape (n_nonlinear,), in 1/ns. Adds to the
            intrinsic 1/T1.
        photon_dephasing_rates: Pure dephasing rates from residual
            thermal photons in the readout resonators, shape
            (n_nonlinear,), in 1/ns. Adds to the intrinsic 1/T_phi.
    """
    node_labels: list[str]
    node_types: list[NodeType]
    n_transmons: int
    n_nonlinear: int
    n_resonators: int
    n_total: int

    E_C: np.ndarray
    E_J: np.ndarray
    omega: np.ndarray
    anharmonicity: np.ndarray

    g: np.ndarray
    C_matrix: np.ndarray
    C_inv: np.ndarray

    lamb_shifts: Optional[np.ndarray] = None
    dispersive_shifts: Optional[np.ndarray] = None
    purcell_rates: Optional[np.ndarray] = None
    photon_dephasing_rates: Optional[np.ndarray] = None