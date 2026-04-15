from dataclasses import dataclass
from enum import Enum, auto
import qutip as qt


@dataclass
class TransmonParams:
    """Parameters for a single transmon qubit."""
    label: str
    omega: float           # Qubit frequency (GHz, angular)
    anharmonicity: float   # Anharmonicity alpha (GHz, negative for transmon)
    t1: float              # Energy relaxation time (ns)
    t_phi: float           # Pure dephasing time (ns)
    n_levels: int = 4      # Truncation dimension

@dataclass
class CouplerParams:
    """Parameters for the flux-tunable coupler."""
    omega_idle: float      # Idling frequency (GHz)
    anharmonicity: float   # Anharmonicity (GHz)
    t1: float              # Relaxation time (ns) — typically shorter than qubits
    t_phi: float           # Pure dephasing time (ns) — dominated by flux noise
    n_levels: int = 4      # Truncation dimension

@dataclass
class DirectCouplingParams:
    """Direct capacitive coupling between two transmons (NNN path)."""
    qubit_i: int           # Index of first qubit
    qubit_j: int           # Index of second qubit
    g: float               # Direct coupling strength g_{ij} (GHz)

@dataclass
class CouplingParams:
    """Coupling between a single transmon and the coupler."""
    qubit_index: int       # Index into the transmon list
    g: float               # Coupling strength g_{i,C} (GHz)

class NoiseChannel(Enum):
    """Identifiers for individual noise channels."""
    QUBIT_RELAXATION = auto()
    QUBIT_DEPHASING = auto()
    COUPLER_RELAXATION = auto()
    COUPLER_DEPHASING = auto()


@dataclass
class CollapseOperatorInfo:
    """A collapse operator tagged with its noise channel and source."""
    operator: qt.Qobj
    channel: NoiseChannel
    source_label: str      # e.g. "Q1", "Coupler"


