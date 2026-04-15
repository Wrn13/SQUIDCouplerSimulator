import itertools
from typing import Callable, Optional

import numpy as np
import qutip as qt
from model.pulses import AdiabaticCZPulse, FlatTopCosinePulse, NetZeroPulse
from model.simulation_params import CollapseOperatorInfo, CouplerParams, CouplingParams, DirectCouplingParams, NoiseChannel, TransmonParams
from utils.operator_factory import OperatorFactory


def _extract_scalar(result) -> complex:
    """
    Extract a complex scalar from a QuTiP inner product result.

    Depending on the QuTiP version, bra * ket can return either
    a bare complex number or a 1x1 Qobj. This handles both.
    """
    if hasattr(result, 'full'):
        return result.full()[0, 0]
    return complex(result)

class TransmonCouplerSystem:
    """
    Builds and simulates an N-transmon + 1-coupler system.

    Usage:
        system = TransmonCouplerSystem(qubits, coupler, couplings,
                                       direct_couplings)
        landscape = system.coupling_landscape(omega_c_array)
        op_point = system.find_cz_operating_point(landscape, t_gate=80)
        pulse = system.make_cz_pulse(landscape, t_gate=80)
        result = system.simulate(pulse, t_gate=80)
        target_U = system.extract_target_unitary(pulse, t_gate=80)
        fidelity = system.average_gate_fidelity(result, target_U)
        budget = system.error_budget(pulse, t_gate=80, target_U)
    """

    def __init__(
        self,
        qubits: list[TransmonParams],
        coupler: CouplerParams,
        couplings: list[CouplingParams],
        direct_couplings: Optional[list[DirectCouplingParams]] = None,
    ):
        self.qubits = qubits
        self.coupler = coupler
        self.couplings = couplings
        self.direct_couplings = direct_couplings or []
        self.n_qubits = len(qubits)

        for c in couplings:
            if c.qubit_index < 0 or c.qubit_index >= self.n_qubits:
                raise ValueError(
                    f"CouplingParams.qubit_index={c.qubit_index} out of range "
                    f"for {self.n_qubits} qubits."
                )
        for dc in self.direct_couplings:
            if dc.qubit_i == dc.qubit_j:
                raise ValueError(
                    f"DirectCouplingParams has qubit_i == qubit_j == {dc.qubit_i}."
                )
            for idx in (dc.qubit_i, dc.qubit_j):
                if idx < 0 or idx >= self.n_qubits:
                    raise ValueError(
                        f"DirectCouplingParams index {idx} out of range."
                    )

        self.dims = [q.n_levels for q in qubits] + [coupler.n_levels]
        self.factory = OperatorFactory(self.dims)
        self._coupler_index = self.n_qubits

        self._a = [self.factory.annihilate(i) for i in range(self.n_qubits + 1)]
        self._n = [self.factory.number(i) for i in range(self.n_qubits + 1)]
        self._proj_comp = self.factory.computational_projector(self.n_qubits)



    # ---------------------------------------------------------------
    # Hamiltonian construction
    # ---------------------------------------------------------------

    def _static_hamiltonian(self) -> qt.Qobj:
        """Time-independent part of H (everything except coupler frequency)."""
        H = 0 * self.factory.identity()
        I = self.factory.identity()

        for i, q in enumerate(self.qubits):
            ni = self._n[i]
            H += q.omega * ni + (q.anharmonicity / 2.0) * ni * (ni - I)

        nc = self._n[self._coupler_index]
        H += (self.coupler.anharmonicity / 2.0) * nc * (nc - I)

        ac = self._a[self._coupler_index]
        for cp in self.couplings:
            ai = self._a[cp.qubit_index]
            H += cp.g * (ai.dag() * ac + ai * ac.dag())

        for dc in self.direct_couplings:
            ai = self._a[dc.qubit_i]
            aj = self._a[dc.qubit_j]
            H += dc.g * (ai.dag() * aj + ai * aj.dag())

        return H

    def _coupler_number_op(self) -> qt.Qobj:
        return self._n[self._coupler_index]

    def hamiltonian(self, flux_pulse: Callable[[float, dict], float]) -> list:
        """Full time-dependent Hamiltonian in QuTiP list format."""
        H0 = self._static_hamiltonian()
        Hc = self._coupler_number_op()
        return [H0, [Hc, flux_pulse]]

    def static_hamiltonian_at(self, omega_c: float) -> qt.Qobj:
        """Build the full static Hamiltonian at a fixed coupler frequency."""
        H = self._static_hamiltonian()
        H += omega_c * self._coupler_number_op()
        return H

    # ---------------------------------------------------------------
    # Collapse operators
    # ---------------------------------------------------------------

    def _build_collapse_operators(self) -> list[CollapseOperatorInfo]:
        c_ops_info: list[CollapseOperatorInfo] = []
        for i, q in enumerate(self.qubits):
            if q.t1 > 0 and np.isfinite(q.t1):
                c_ops_info.append(CollapseOperatorInfo(
                    np.sqrt(1.0 / q.t1) * self._a[i],
                    NoiseChannel.QUBIT_RELAXATION, q.label))
            if q.t_phi > 0 and np.isfinite(q.t_phi):
                c_ops_info.append(CollapseOperatorInfo(
                    np.sqrt(1.0 / q.t_phi) * self._n[i],
                    NoiseChannel.QUBIT_DEPHASING, q.label))

        ci = self._coupler_index
        if self.coupler.t1 > 0 and np.isfinite(self.coupler.t1):
            c_ops_info.append(CollapseOperatorInfo(
                np.sqrt(1.0 / self.coupler.t1) * self._a[ci],
                NoiseChannel.COUPLER_RELAXATION, "Coupler"))
        if self.coupler.t_phi > 0 and np.isfinite(self.coupler.t_phi):
            c_ops_info.append(CollapseOperatorInfo(
                np.sqrt(1.0 / self.coupler.t_phi) * self._n[ci],
                NoiseChannel.COUPLER_DEPHASING, "Coupler"))
        return c_ops_info

    def get_collapse_operators(
        self, enabled_channels: Optional[set[NoiseChannel]] = None,
    ) -> list[qt.Qobj]:
        all_ops = self._build_collapse_operators()
        if enabled_channels is None:
            return [info.operator for info in all_ops]
        return [info.operator for info in all_ops
                if info.channel in enabled_channels]

    # ---------------------------------------------------------------
    # Basis state helpers
    # ---------------------------------------------------------------

    def _computational_basis_states(self) -> list[qt.Qobj]:
        states = []
        for bits in itertools.product(range(2), repeat=self.n_qubits):
            basis_vecs = [
                qt.basis(self.dims[i], bits[i]) for i in range(self.n_qubits)
            ] + [qt.basis(self.coupler.n_levels, 0)]
            states.append(qt.tensor(basis_vecs))
        return states

    def _comp_state(self, *qubit_levels: int) -> qt.Qobj:
        """Build a specific computational state with coupler in |0>."""
        vecs = [qt.basis(self.dims[i], qubit_levels[i])
                for i in range(self.n_qubits)]
        vecs.append(qt.basis(self.coupler.n_levels, 0))
        return qt.tensor(vecs)

    # ---------------------------------------------------------------
    # Coupling landscape analysis
    # ---------------------------------------------------------------

    def coupling_landscape(
        self,
        omega_c_array: np.ndarray,
        qubit_pair: tuple[int, int] = (0, 1),
    ) -> dict:
        """
        Compute effective coupling g_eff and ZZ interaction zeta
        as a function of coupler frequency by exact diagonalization.

        Args:
            omega_c_array: Coupler frequencies to scan (GHz).
            qubit_pair: Which two qubits to analyze.

        Returns:
            Dict with 'omega_c', 'g_eff', 'zeta_ZZ', 'omega_c_zero',
            'energies'.
        """
        qi, qj = qubit_pair

        # Build bare computational states for overlap identification
        n_q = self.n_qubits
        def _state(ni, nj):
            levels = [0] * n_q
            levels[qi] = ni
            levels[qj] = nj
            return self._comp_state(*levels)

        psi_00, psi_10 = _state(0, 0), _state(1, 0)
        psi_01, psi_11 = _state(0, 1), _state(1, 1)

        g_eff_arr = np.zeros_like(omega_c_array)
        zeta_arr = np.zeros_like(omega_c_array)
        energies = {"00": [], "10": [], "01": [], "11": []}

        for idx, omega_c in enumerate(omega_c_array):
            H = self.static_hamiltonian_at(omega_c)
            evals, evecs = H.eigenstates(eigvals=0)

            def _find_energy(target_psi):
                overlaps = np.array([
                    abs(ev.overlap(target_psi))**2
                    for ev in evecs
                ])
                return evals[np.argmax(overlaps)]

            E00 = _find_energy(psi_00)
            E10 = _find_energy(psi_10)
            E01 = _find_energy(psi_01)
            E11 = _find_energy(psi_11)

            energies["00"].append(E00)
            energies["10"].append(E10)
            energies["01"].append(E01)
            energies["11"].append(E11)

            # Effective exchange coupling from Hamiltonian matrix element
            g_eff_arr[idx] = abs(
                _extract_scalar(psi_10.dag() * H * psi_01)
            )

            # ZZ interaction (exact)
            zeta_arr[idx] = E11 - E10 - E01 + E00

        for key in energies:
            energies[key] = np.array(energies[key])

        zero_idx = np.argmin(np.abs(g_eff_arr))

        return {
            "omega_c": omega_c_array,
            "g_eff": g_eff_arr,
            "zeta_ZZ": zeta_arr,
            "omega_c_zero": omega_c_array[zero_idx],
            "energies": energies,
            "qubit_pair": qubit_pair,
        }

    def find_cz_operating_point(
        self,
        landscape: dict,
        target_gate_time: float,
    ) -> dict:
        """
        Find coupler frequency for a CZ gate of given duration.

        CZ requires zeta * t_hold = pi, so zeta_target = pi / t_gate.

        Returns:
            Dict with 'omega_c_op', 'zeta_required', 'zeta_actual',
            'gate_time_actual'.
        """
        zeta_required = np.pi / target_gate_time
        zeta_abs = np.abs(landscape["zeta_ZZ"])
        best_idx = np.argmin(np.abs(zeta_abs - abs(zeta_required)))

        omega_c_op = landscape["omega_c"][best_idx]
        zeta_actual = landscape["zeta_ZZ"][best_idx]
        t_actual = np.pi / abs(zeta_actual) if abs(zeta_actual) > 1e-10 else np.inf

        return {
            "omega_c_op": omega_c_op,
            "zeta_required": zeta_required,
            "zeta_actual": zeta_actual,
            "gate_time_actual": t_actual,
        }

    # ---------------------------------------------------------------
    # Pulse construction helpers
    # ---------------------------------------------------------------

    def make_cz_pulse(
        self,
        landscape: dict,
        target_gate_time: float = 80.0,
        t_ramp: float = 15.0,
        pulse_type: str = "flat_top",
    ):
        """
        Construct a flux pulse for a CZ gate from landscape analysis.

        Args:
            landscape: Output of coupling_landscape().
            target_gate_time: Desired gate duration (ns).
            t_ramp: Edge ramp time (ns).
            pulse_type: 'flat_top', 'net_zero', or 'adiabatic'.

        Returns:
            (pulse_callable, gate_info_dict)
        """
        op = self.find_cz_operating_point(landscape, target_gate_time)
        omega_idle = landscape["omega_c_zero"]
        omega_op = op["omega_c_op"]
        t_gate = op["gate_time_actual"]

        if pulse_type == "flat_top":
            pulse = FlatTopCosinePulse(
                omega_idle=omega_idle,
                omega_op=omega_op,
                t_gate=t_gate,
                t_ramp=t_ramp,
            )
        elif pulse_type == "net_zero":
            pulse = NetZeroPulse(
                omega_idle=omega_idle,
                amplitude=abs(omega_idle - omega_op),
                t_gate=t_gate * 1.3,  # longer to compensate bipolar shape
                t_ramp=t_ramp,
            )
            t_gate = pulse.t_gate
        elif pulse_type == "adiabatic":
            pulse = AdiabaticCZPulse(
                omega_idle=omega_idle,
                omega_min=omega_op - 0.3,
                t_gate=t_gate * 1.5,
            )
            t_gate = pulse.t_gate
        else:
            raise ValueError(f"Unknown pulse_type: {pulse_type}")

        info = {
            "pulse_type": pulse_type,
            "omega_idle": omega_idle,
            "omega_op": omega_op,
            "t_gate": t_gate,
            "t_ramp": t_ramp,
            "zeta_at_op": op["zeta_actual"],
            "qubit_pair": landscape["qubit_pair"],
        }
        return pulse, info

    # ---------------------------------------------------------------
    # Target unitary extraction
    # ---------------------------------------------------------------

    def extract_target_unitary(
        self,
        flux_pulse: Callable[[float, dict], float],
        t_gate: float,
        n_steps: int = 500,
        remove_single_qubit_phases: bool = True,
    ) -> np.ndarray:
        """
        Extract the target unitary by running a coherent (noiseless)
        simulation and projecting the propagator into the computational
        subspace.

        Optionally removes single-qubit Z phases, since these can be
        absorbed into virtual Z gates at zero cost.

        Args:
            flux_pulse: The pulse to characterize.
            t_gate: Gate duration (ns).
            n_steps: Time steps for simulation.
            remove_single_qubit_phases: If True, factor out local Z
                rotations to isolate the entangling content.

        Returns:
            d x d unitary matrix (d = 2^N) in the computational subspace.
        """
        d = 2 ** self.n_qubits
        comp_states = self._computational_basis_states()

        # Run coherent simulation (no collapse operators)
        results = self.simulate(
            flux_pulse, t_gate, n_steps,
            initial_states=comp_states,
            enabled_channels=set(),  # empty = no noise
        )

        # Build the propagator in the computational subspace:
        # U[i, j] = <comp_i | psi_out_j>
        # where psi_out_j is the output of evolving |comp_j>.
        U = np.zeros((d, d), dtype=complex)
        for j, res in enumerate(results):
            psi_out = res.states[-1]
            if psi_out.isoper:
                # mesolve returns density matrices; extract columns
                # by overlap. For coherent evolution rho = |psi><psi|,
                # so <i|rho|j> doesn't directly give U. Instead,
                # take the square root via eigendecomposition.
                rho = psi_out
                for i, psi_i in enumerate(comp_states):
                    U[i, j] = _extract_scalar(psi_i.dag() * rho * comp_states[j])
                    # This gives U[i,j]*conj(U[j,j]) for pure states.
                    # For a cleaner extraction, use the fact that for
                    # pure-state evolution, rho_ij = <i|psi><psi|j>,
                    # and |psi> = U|j>, so rho_ij = U_ij * U_jj^*.
                    # We can extract U up to a global phase per column.
                # Simpler: for coherent evolution, the density matrix
                # is rank-1. Extract the state vector.
                _, evecs_rho = rho.eigenstates()
                psi_vec = evecs_rho[-1]  # largest eigenvalue = 1
                for i, psi_i in enumerate(comp_states):
                    U[i, j] = _extract_scalar(psi_i.dag() * psi_vec)
            else:
                # ket output
                for i, psi_i in enumerate(comp_states):
                    U[i, j] = _extract_scalar(psi_i.dag() * psi_out)

        if remove_single_qubit_phases:
            U = self._remove_local_z_phases(U)

        return U

    @staticmethod
    def _remove_local_z_phases(U: np.ndarray) -> np.ndarray:
        """
        Remove single-qubit Z rotations from U, leaving only the
        entangling content.

        For N qubits, the local Z phases are the 2^N diagonal phases
        that factorize as tensor products of single-qubit Z(theta_i).
        There are N free parameters (one per qubit). We fix them by
        demanding that the first row and first column of U have
        uniform phase (i.e., the |00...0> state is the phase reference).
        """
        d = U.shape[0]
        n_qubits = int(np.log2(d))

        # Extract the phase of U[0, j] for each computational basis state |j>.
        # A Z rotation on qubit k by angle theta_k multiplies |j> by
        # exp(-i theta_k / 2) if bit k of j is 1, or exp(+i theta_k / 2) if 0.
        # We choose theta_k to zero the phases of the first column.

        # Phase of the |0...0> -> |0...0> element sets global phase
        global_phase = np.angle(U[0, 0])

        # For each qubit k, the phase of U[0, 2^k] relative to U[0, 0]
        # gives the Z rotation angle for qubit k.
        phases = np.zeros(n_qubits)
        for k in range(n_qubits):
            idx = 1 << k  # basis state with only qubit k excited
            if abs(U[0, idx]) > 1e-10:
                phases[k] = np.angle(U[0, idx]) - global_phase

        # Build the diagonal Z correction matrix
        Z_diag = np.zeros(d, dtype=complex)
        for j in range(d):
            phase_j = global_phase
            for k in range(n_qubits):
                if j & (1 << k):
                    phase_j += phases[k]
            Z_diag[j] = np.exp(-1j * phase_j)

        U_corrected = np.diag(Z_diag) @ U
        return U_corrected

    # ---------------------------------------------------------------
    # Simulation
    # ---------------------------------------------------------------

    def simulate(
        self,
        flux_pulse: Callable[[float, dict], float],
        t_gate: float,
        n_steps: int = 500,
        initial_states: Optional[list[qt.Qobj]] = None,
        enabled_channels: Optional[set[NoiseChannel]] = None,
        options: Optional[qt.Options] = None,
    ) -> list[qt.Result]:
        """
        Run the Lindblad master equation for a set of initial states.

        Args:
            flux_pulse: omega_c(t, args) -> float.
            t_gate: Gate duration in ns.
            n_steps: Number of time steps.
            initial_states: Defaults to the 2^N computational basis states.
            enabled_channels: Which noise channels to include. None = all.
            options: QuTiP solver options.

        Returns:
            List of qt.Result, one per initial state.
        """
        H = self.hamiltonian(flux_pulse)
        c_ops = self.get_collapse_operators(enabled_channels)
        tlist = np.linspace(0, t_gate, n_steps)

        if options is None:
            options = qt.Options(nsteps=5000, atol=1e-10, rtol=1e-10)

        if initial_states is None:
            initial_states = self._computational_basis_states()

        results = []
        for rho0 in initial_states:
            if rho0.isket:
                rho0 = qt.ket2dm(rho0)
            res = qt.mesolve(H, rho0, tlist, c_ops, [], options=options)
            results.append(res)

        return results

    # ---------------------------------------------------------------
    # Fidelity computation
    # ---------------------------------------------------------------

    def _project_to_comp(self, rho_full: qt.Qobj) -> np.ndarray:
        """Extract the 2^N x 2^N computational subspace block."""
        d = 2 ** self.n_qubits
        rho_comp = np.zeros((d, d), dtype=complex)
        comp_states = self._computational_basis_states()
        for i, psi_i in enumerate(comp_states):
            for j, psi_j in enumerate(comp_states):
                rho_comp[i, j] = _extract_scalar(
                    psi_i.dag() * rho_full * psi_j
                )
        return rho_comp

    def average_gate_fidelity(
        self,
        results: list[qt.Result],
        target_unitary: np.ndarray,
    ) -> dict:
        """
        Compute average gate fidelity and leakage from simulation results.

        Each result corresponds to evolving one computational basis state
        |j> through the noisy channel E, producing rho_j = E(|j><j|).

        We compute the "diagonal entanglement fidelity":

            F_ent = (1/d) * sum_j  <j| U† rho_j^{comp} U |j>

        where rho_j^{comp} is the output projected into the computational
        subspace. This equals the full entanglement fidelity when the
        process is close to unitary.

        The average gate fidelity follows from:

            F_avg = (d * F_ent + 1) / (d + 1)

        Args:
            results: Output of simulate() with computational basis inputs.
                     Must have len(results) == 2^N.
            target_unitary: d x d unitary matrix (d = 2^N).

        Returns:
            Dict with 'F_avg', 'F_ent', 'leakage', 'infidelity'.
        """
        d = 2 ** self.n_qubits
        U = target_unitary

        if U.shape != (d, d):
            raise ValueError(
                f"target_unitary shape {U.shape} != expected ({d}, {d})."
            )
        if len(results) != d:
            raise ValueError(
                f"Expected {d} results (one per computational basis state), "
                f"got {len(results)}."
            )

        f_ent = 0.0
        total_leakage = 0.0

        for j, res in enumerate(results):
            rho_out_full = res.states[-1]
            rho_comp = self._project_to_comp(rho_out_full)

            trace_comp = np.real(np.trace(rho_comp))
            total_leakage += (1.0 - trace_comp) / d

            U_rho_U = U.conj().T @ rho_comp @ U
            f_ent += np.real(U_rho_U[j, j]) / d

        f_avg = (d * f_ent + 1.0) / (d + 1.0)

        return {
            "F_avg": f_avg,
            "F_ent": f_ent,
            "leakage": total_leakage,
            "infidelity": 1.0 - f_avg,
        }

    # ---------------------------------------------------------------
    # Error budget
    # ---------------------------------------------------------------

    def error_budget(
        self,
        flux_pulse: Callable[[float, dict], float],
        t_gate: float,
        target_unitary: np.ndarray,
        n_steps: int = 500,
    ) -> dict:
        """
        Decompose total gate infidelity into per-channel contributions
        by differential analysis.
        """
        all_channels = {
            NoiseChannel.QUBIT_RELAXATION,
            NoiseChannel.QUBIT_DEPHASING,
            NoiseChannel.COUPLER_RELAXATION,
            NoiseChannel.COUPLER_DEPHASING,
        }

        results_full = self.simulate(
            flux_pulse, t_gate, n_steps, enabled_channels=all_channels)
        fid_full = self.average_gate_fidelity(results_full, target_unitary)

        results_coherent = self.simulate(
            flux_pulse, t_gate, n_steps, enabled_channels=set())
        fid_coherent = self.average_gate_fidelity(results_coherent, target_unitary)

        budget = {
            "total_infidelity": fid_full["infidelity"],
            "coherent_error": fid_coherent["infidelity"],
            "total_leakage": fid_full["leakage"],
        }

        for ch in all_channels:
            reduced = all_channels - {ch}
            results_reduced = self.simulate(
                flux_pulse, t_gate, n_steps, enabled_channels=reduced)
            fid_reduced = self.average_gate_fidelity(
                results_reduced, target_unitary)
            budget[ch.name] = fid_full["infidelity"] - fid_reduced["infidelity"]

        return budget
