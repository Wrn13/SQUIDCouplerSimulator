import qutip as qt
import itertools


class OperatorFactory:
    """
    Builds tensor-product operators for a composite Hilbert space.

    Convention: subsystem ordering is [Q_0, Q_1, ..., Q_{N-1}, Coupler].
    The coupler is always the *last* subsystem.
    """

    def __init__(self, dims: list[int]):
        if len(dims) < 2:
            raise ValueError(
                f"OperatorFactory needs at least 2 subsystems "
                f"(N qubits + 1 coupler), got dims={dims}."
            )
        if any(d < 2 for d in dims):
            raise ValueError(f"All subsystem dimensions must be >= 2, got {dims}.")
        self.dims = list(dims)
        self.n_subsystems = len(dims)
        self.n_qubits = self.n_subsystems - 1  # coupler is last

    def _check_index(self, index: int) -> None:
        if not 0 <= index < self.n_subsystems:
            raise IndexError(
                f"Subsystem index {index} out of range "
                f"[0, {self.n_subsystems})."
            )

    def _embed(self, op: qt.Qobj, index: int) -> qt.Qobj:
        """Embed a local operator into the full Hilbert space at `index`."""
        self._check_index(index)
        ops = [qt.qeye(d) for d in self.dims]
        ops[index] = op
        return qt.tensor(ops)

    def annihilate(self, index: int) -> qt.Qobj:
        return self._embed(qt.destroy(self.dims[index]), index)

    def number(self, index: int) -> qt.Qobj:
        # qt.num gives the number operator directly; saves a matmul
        # relative to a.dag() * a.
        return self._embed(qt.num(self.dims[index]), index)

    def identity(self) -> qt.Qobj:
        return qt.tensor([qt.qeye(d) for d in self.dims])

    def computational_projector(self) -> qt.Qobj:
        """
        Projector onto the computational subspace: each qubit in {|0>, |1>}
        and coupler in |0>.

        Use this to quantify leakage at idle (start/end of a gate).
        It is NOT meaningful during a flux pulse, where the coupler
        is intentionally populated.
        """
        projector = 0 * self.identity()
        for bits in itertools.product((0, 1), repeat=self.n_qubits):
            vecs = [qt.basis(self.dims[i], bits[i]) for i in range(self.n_qubits)]
            vecs.append(qt.basis(self.dims[-1], 0))
            psi = qt.tensor(vecs)
            projector += psi * psi.dag()
        return projector