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
    """Physical parameters for a fixed-frequency transmon qubit."""
    label: str
    E_J: float          # Josephson energy E_J/h (GHz)
    C_shunt: float      # Shunt capacitance (fF)
    t1: float           # Intrinsic T1 (ns)
    t_phi: float        # Intrinsic T_phi (ns)
    n_levels: int = 4
    node_type: NodeType = NodeType.TRANSMON


@dataclass
class SQUIDCouplerCircuit:
    """Physical parameters for a flux-tunable SQUID coupler."""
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
    Physical parameters for a readout resonator (linear LC oscillator).

    The resonator frequency is set by its inductance and capacitance:
        omega_r = 1 / sqrt(L_r * C_r)

    But in a multi-node circuit, C_r is the *self-capacitance* of the
    resonator node (including its shunt and contributions from mutual
    capacitances to other nodes), while L_r sets the inductive energy.

    The inductive energy is:
        E_L = (Phi_0 / 2pi)^2 / L_r    [Joules]
        E_L / h                          [Hz]
    """
    label: str
    coupled_qubit_index: int   # Which qubit this resonator reads out
    E_L: float                 # Inductive energy E_L/h (GHz)
    C_shunt: float             # Self-capacitance of resonator (fF)
    kappa_ext: float           # External decay rate to feedline (GHz)
    n_thermal: float = 0.005   # Residual thermal photon population
    node_type: NodeType = NodeType.RESONATOR

    @staticmethod
    def from_frequency_and_impedance(
        label: str,
        coupled_qubit_index: int,
        omega_r: float,
        Z_r: float,
        kappa_ext: float,
        n_thermal: float = 0.005,
    ) -> "ResonatorCircuit":
        """
        Construct from target frequency and characteristic impedance.

        More intuitive than specifying E_L and C_shunt directly.

        Args:
            omega_r: Target resonator frequency (GHz, as f not omega).
            Z_r: Characteristic impedance (Ohms). Typical: 50 Ohm for
                 CPW, can be higher for lumped-element designs.
            kappa_ext: External linewidth (GHz).
            n_thermal: Thermal photon population.

        Returns:
            ResonatorCircuit with E_L and C_shunt computed from omega_r, Z_r.
        """
        # omega = 1/sqrt(LC), Z = sqrt(L/C)
        # => L = Z / omega, C = 1 / (Z * omega)
        # But omega here is in GHz (angular freq / 2pi), and we need SI.
        # omega_SI = 2pi * omega_GHz * 1e9

        omega_SI = 2.0 * np.pi * omega_r * 1e9  # rad/s
        L_r = Z_r / omega_SI                      # Henries
        C_r = 1.0 / (Z_r * omega_SI)              # Farads

        # Convert to our units
        C_shunt_fF = C_r * 1e15                    # fF
        E_L_J = (_Phi0 / (2.0 * np.pi))**2 / L_r  # Joules
        E_L_GHz = E_L_J / _h * 1e-9                # GHz

        return ResonatorCircuit(
            label=label,
            coupled_qubit_index=coupled_qubit_index,
            E_L=E_L_GHz,
            C_shunt=C_shunt_fF,
            kappa_ext=kappa_ext,
            n_thermal=n_thermal,
        )


@dataclass
class MutualCapacitance:
    """Mutual capacitance between two nodes (any type)."""
    node_i: int
    node_j: int
    C: float  # fF, positive

@dataclass
class FullQuantizedParams:
    """All Hamiltonian parameters from circuit quantization with resonators."""
    # Node metadata
    node_labels: list[str]
    node_types: list[NodeType]
    n_transmons: int        # N (qubits only, not coupler)
    n_nonlinear: int        # N + 1 (qubits + coupler)
    n_resonators: int       # M
    n_total: int            # N + 1 + M

    # Per-node energies (all GHz)
    E_C: np.ndarray         # Charging energies, shape (n_total,)
    E_J: np.ndarray         # Josephson energies (nonlinear) or E_L (linear)
    omega: np.ndarray       # Transition frequencies, shape (n_total,)
    anharmonicity: np.ndarray  # Alpha; zero for resonators

    # Full coupling matrix
    g: np.ndarray           # g_{ij} (GHz), shape (n_total, n_total)

    # Matrices
    C_matrix: np.ndarray
    C_inv: np.ndarray

    # Perturbative resonator corrections (computed after quantization)
    chi: Optional[np.ndarray] = None      # Dispersive shifts chi_{q,r} (GHz)
    purcell_rates: Optional[np.ndarray] = None  # Purcell rates (1/ns)
    photon_dephasing_rates: Optional[np.ndarray] = None  # (1/ns)