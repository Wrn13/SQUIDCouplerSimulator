from encodings import euc_jisx0213
import itertools
from typing import Callable, Optional
import warnings

import matplotlib.pyplot as plt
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
        self._proj_comp = self.factory.computational_projector()



    # ---------------------------------------------------------------
    # Hamiltonian construction
    # ---------------------------------------------------------------

    def _static_hamiltonian(self) -> qt.Qobj:
        """Time-independent part of H (everything except coupler frequency)."""
        H = 0 * self.factory.identity()

        for i, q in enumerate(self.qubits):
            ni = self._n[i]
            ai = self._a[i]
            H += q.omega * ni + (q.anharmonicity / 2.0) * ai.dag() * ni * ai

        nc = self._n[self._coupler_index]
        ac = self._a[self._coupler_index]
        H += (self.coupler.anharmonicity / 2.0) * ac.dag() * nc * ac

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
                    np.sqrt(2.0 / q.t_phi) * self._n[i],
                    NoiseChannel.QUBIT_DEPHASING, q.label))

        ci = self._coupler_index
        if self.coupler.t1 > 0 and np.isfinite(self.coupler.t1):
            c_ops_info.append(CollapseOperatorInfo(
                np.sqrt(1.0 / self.coupler.t1) * self._a[ci],
                NoiseChannel.COUPLER_RELAXATION, "Coupler"))
        if self.coupler.t_phi > 0 and np.isfinite(self.coupler.t_phi):
            c_ops_info.append(CollapseOperatorInfo(
                np.sqrt(2.0 / self.coupler.t_phi) * self._n[ci],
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

    def _find_dressed_state(self, evals, evecs, target, used: set[int]):
        """Return (energy, eigvec, index, overlap_sq) for the unused
        eigenstate with largest |<eigvec|target>|^2."""
        best_ov = -1.0
        best_k = -1
        for k, ev in enumerate(evecs):
            if k in used:
                continue
            ov = abs(ev.overlap(target)) ** 2
            if ov > best_ov:
                best_ov = ov
                best_k = k
        return evals[best_k], evecs[best_k], best_k, best_ov
 
 
    def _bare_state(self, factory_dims, qubit_excitations: dict[int, int],
                    coupler_excitation: int = 0) -> qt.Qobj:
        """Build a bare computational-style basis state.
        `qubit_excitations` maps qubit index -> level (default 0).
        Coupler is last dim."""
        n_subsystems = len(factory_dims)
        n_qubits = n_subsystems - 1
        levels = [qubit_excitations.get(k, 0) for k in range(n_qubits)]
        vecs = [qt.basis(factory_dims[k], levels[k]) for k in range(n_qubits)]
        vecs.append(qt.basis(factory_dims[-1], coupler_excitation))
        return qt.tensor(vecs)
    
    
    def coupling_landscape(
        self,
        omega_c_array: np.ndarray,
        qubit_pair: tuple[int, int] = (0, 1),
        overlap_warn_threshold: float = 0.5,
        n_eigenstates: Optional[int] = None,
    ) -> dict:
        """
        Compute g_eff and zeta_ZZ vs coupler frequency by exact
        diagonalization.
    
        For each omega_c:
        1. Diagonalize the static Hamiltonian.
        2. Identify dressed versions of the four computational states
            {|00>, |10>, |01>, |11>} (qubits qi, qj; coupler in |0>)
            via maximum overlap.
        3. zeta_ZZ = E11 - E10 - E01 + E00.
        4. For g_eff: project H onto the 2D span of the two
            single-excitation dressed states and read the off-diagonal
            magnitude. This gives the effective qubit-qubit coupling
            in the dressed-state picture, naturally including all
            coupler-mediated and direct contributions, with the
            correct sign convention folded into the magnitude.
    
        Args:
            omega_c_array: Coupler frequencies to scan (GHz).
            qubit_pair: Which two qubits to analyze.
            overlap_warn_threshold: Emit one warning if min overlap
                across the sweep falls below this (likely avoided
                crossing).
            n_eigenstates: How many lowest eigenstates to compute per
                diagonalization. Defaults to min(32, full dimension).
    
        Returns:
            Dict with 'omega_c', 'g_eff', 'zeta_ZZ', 'omega_c_g_zero',
            'omega_c_zz_zero', 'energies', 'min_overlap'.
        """
        qi, qj = qubit_pair
        dims = self.factory.dims
        full_dim = int(np.prod(dims))
        if n_eigenstates is None:
            n_eigenstates = min(32, full_dim)
    
        # Bare targets for the four computational states
        targets = {
            "00": self._bare_state(dims, {}),
            "10": self._bare_state(dims, {qi: 1}),
            "01": self._bare_state(dims, {qj: 1}),
            "11": self._bare_state(dims, {qi: 1, qj: 1}),
            "20": self._bare_state(dims, {qi: 2}),
            "02": self._bare_state(dims, {qj:2})
        }
    
        # Output accumulators
        g_eff = np.zeros_like(omega_c_array, dtype=float)
        zeta_zz = np.zeros_like(omega_c_array, dtype=float)
        energies = {k: np.zeros_like(omega_c_array, dtype=float) for k in targets}
        overlap_log = np.zeros_like(omega_c_array, dtype=float)
    
        for idx, omega_c in enumerate(omega_c_array):
            H = self.static_hamiltonian_at(omega_c)
            evals, evecs = H.eigenstates(eigvals=n_eigenstates)
    
            # --- identify the four dressed computational states ---
            used: set[int] = set()
            dressed = {}
            min_ov = 1.0
            for label in ("00", "10", "01", "11", "20", "02"):
                E, psi, k, ov = self._find_dressed_state(
                    evals, evecs, targets[label], used
                )
                used.add(k)
                dressed[label] = (E, psi)
                min_ov = min(min_ov, ov)
    
            # --- populate energy arrays ---
            for label in energies:
                energies[label][idx] = dressed[label][0].real
    
            # --- zeta_ZZ ---
            E00 = dressed["00"][0]
            E10 = dressed["10"][0]
            E01 = dressed["01"][0]
            E11 = dressed["11"][0]
            E20 = dressed["20"][0]
            E20 = dressed["02"][0]
            zeta_zz[idx] = (E00 + E11 - E10 - E01).real
    

            # --- g_eff from the 2x2 block of H on the two single-
            #     excitation dressed states ---
            # In the dressed-eigenbasis, |10> and |01> are already
            # eigenvectors of H with eigenvalues E10, E01. So <10|H|01> = 0
            # trivially in that basis. But the *physical* g_eff is the
            # off-diagonal we would see in the basis of the two bare
            # states -- or equivalently, of any orthonormal basis in the
            # same 2D span that aligns with the local-qubit character.
            #
            # We construct a "qubit-aligned" orthonormal basis {|a>, |b>}
            # in span{|psi_10_dressed>, |psi_01_dressed>} by Gram-Schmidt
            # against the bare targets |10_bare>, |01_bare>, projected
            # into the dressed span. Then g_eff = |<a|H|b>|.
            psi_10 = dressed["10"][1]
            psi_01 = dressed["01"][1]
    
            # Project bare targets onto the 2D dressed span.
            # In this span, |10_bare> = c1 |psi_10> + c2 |psi_01>
            c10_10 = _extract_scalar(psi_10.dag() * targets["10"])
            c10_01 = _extract_scalar(psi_01.dag() * targets["10"])
            c01_10 = _extract_scalar(psi_10.dag() * targets["01"])
            c01_01 = _extract_scalar(psi_01.dag() * targets["01"])
    
            # Build 2x2 coefficient matrix C: columns are the projections
            # of |10_bare>, |01_bare> onto (|psi_10>, |psi_01>).
            C = np.array([[c10_10, c01_10],
                        [c10_01, c01_01]], dtype=complex)
    
            # QR-orthonormalize the columns of C to get a 2x2 change-of-
            # basis from dressed eigenbasis to qubit-aligned basis.
            Q, _ = np.linalg.qr(C)
    
            # H restricted to the dressed span is diag(E10, E01).
            H_dressed_block = np.diag([E10.real, E01.real])
    
            # Rotate into the qubit-aligned basis.
            H_aligned = Q.conj().T @ H_dressed_block @ Q
    
            # g_eff is the off-diagonal magnitude.
            g_eff[idx] = abs(H_aligned[0, 1])
    
            overlap_log[idx] = min_ov
    
        # Single warning if any sweep point was ambiguous
        worst_overall = float(overlap_log.min())
        if worst_overall < overlap_warn_threshold:
            worst_idx = int(overlap_log.argmin())
            warnings.warn(
                f"coupling_landscape: worst dressed-state overlap was "
                f"{worst_overall:.2f} at omega_c = "
                f"{omega_c_array[worst_idx]:.4f} GHz. Values near this "
                f"point may be unreliable (avoided crossing).",
                stacklevel=2,
            )
    
        return {
            "omega_c": omega_c_array,
            "g_eff": g_eff,
            "zeta_ZZ": zeta_zz,
            "omega_c_g_zero": float(omega_c_array[int(np.argmin(np.abs(g_eff)))]),
            "omega_c_zz_zero": float(omega_c_array[int(np.argmin(np.abs(zeta_zz)))]),
            "energies": energies,
            "qubit_pair": qubit_pair,
            "min_overlap": overlap_log,
        }
    
    def extract_target_unitary(
        self,
        flux_pulse: Callable[[float, dict], float],
        t_gate: float,
        n_steps: int = 500,
        remove_single_qubit_phases: bool = True,
        solver_options: Optional[qt.Options] = None,
    ) -> np.ndarray:
        """
        Compute the noiseless gate unitary by propagating the
        full time-dependent Hamiltonian and projecting into the
        computational subspace.
    
        This uses a single call to qt.propagator rather than 2^N
        separate mesolve evolutions. The result is a consistent
        unitary up to a single global phase.
        """
        H = self.hamiltonian(flux_pulse)
        if solver_options is None:
            solver_options = {
                "nsteps":n_steps, "atol":1e-12, "rtol":1e-10,
                "store_final_state":True,
            }
    
        # propagator returns U(t_gate) for the full Hilbert space.
        # We only need the final-time propagator, not the full list.
        print("Pre propagator:")
        U_full = qt.propagator(
            H, [0.0, t_gate], c_ops=[], options=solver_options,
        )
        print("Post propagator.")
        # QuTiP may return a list-of-Qobj or a single Qobj depending
        # on version; normalize:
        if isinstance(U_full, list):
            U_full_final = U_full[-1]
        else:
            U_full_final = U_full
    
        # Project into the 2^N computational subspace.
        d = 2 ** self.n_qubits
        comp_states = self._computational_basis_states()
        U = np.zeros((d, d), dtype=complex)
        for j, psi_j in enumerate(comp_states):
            psi_out = U_full_final * psi_j
            for i, psi_i in enumerate(comp_states):
                U[i, j] = _extract_scalar(psi_i.dag() * psi_out)
    
        # Sanity: the column norms tell us how much probability
        # leaked out of the computational subspace.
        col_norms_sq = np.sum(np.abs(U) ** 2, axis=0)
        if np.any(col_norms_sq < 0.99):
            worst = float(np.min(col_norms_sq))
            warnings.warn(
                f"Target unitary has column norm-sq as low as {worst:.4f} — "
                f"significant leakage during coherent evolution. The "
                f"projection is no longer close to unitary and fidelity "
                f"numbers against it will be misleading.",
                stacklevel=2,
            )
    
        if remove_single_qubit_phases:
            U = self._remove_local_z_phases(U)
    
        return U
    
    
    # ---------------------------------------------------------------
    # Corrected local-Z phase removal
    # ---------------------------------------------------------------
    
    def _remove_local_z_phases(self, U: np.ndarray) -> np.ndarray:
        """
        Remove single-qubit Z rotations from U.
    
        The ansatz is:
            U_entangling = diag(exp(-i phi_j)) @ U
        where phi_j = global_phase + sum_{k: bit_k(j) = 1} theta_k.
    
        We fix {theta_k} and global_phase by requiring the diagonal
        entries on the single-excitation states to be real positive:
            arg U[0,0]     = global_phase  =>  phi_0 = global_phase
            arg U[2^k,2^k] = global_phase + theta_k
    
        After correction, the |00...> element is +1, all single-excitation
        diagonals are +1, and the higher-excitation diagonals retain the
        entangling content (e.g. for CZ, U_corrected[3,3] = -1).
    
        Falls back gracefully if diagonal magnitudes are too small to
        have meaningful angles.
        """
        d = U.shape[0]
        n_qubits = int(np.log2(d))
        if 2 ** n_qubits != d:
            raise ValueError(f"U has non-power-of-2 dimension {d}")
    
        MAG_TOL = 1e-6
    
        if abs(U[0, 0]) < MAG_TOL:
            warnings.warn(
                f"|U[0,0]| = {abs(U[0,0]):.2e} is tiny; local Z extraction "
                f"unreliable. Skipping phase correction.",
                stacklevel=2,
            )
            return U
    
        global_phase = np.angle(U[0, 0])
    
        thetas = np.zeros(n_qubits)
        for k in range(n_qubits):
            idx = 1 << k
            if abs(U[idx, idx]) < MAG_TOL:
                warnings.warn(
                    f"|U[{idx},{idx}]| = {abs(U[idx,idx]):.2e} too small "
                    f"for phase extraction on qubit {k}. Setting theta_k = 0.",
                    stacklevel=2,
                )
                thetas[k] = 0.0
            else:
                thetas[k] = np.angle(U[idx, idx]) - global_phase
    
        phase_diag = np.zeros(d, dtype=complex)
        for j in range(d):
            phi_j = global_phase
            for k in range(n_qubits):
                if j & (1 << k):
                    phi_j += thetas[k]
            phase_diag[j] = np.exp(-1j * phi_j)
    
        return np.diag(phase_diag) @ U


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
        omega_idle = landscape["omega_c_zz_zero"]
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
