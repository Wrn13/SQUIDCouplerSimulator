import qutip as qt
import numpy as np
import itertools

class OperatorFactory:
    """
    Builds tensor-product operators for a composite Hilbert space.

    Convention: subsystem ordering is [Q_0, Q_1, ..., Q_{N-1}, Coupler].
    The coupler is always the *last* subsystem.
    """

    def __init__(self, dims: list[int]):
        """
        Args:
            dims: List of Hilbert space dimensions for each subsystem.
                  Last entry is the coupler.
        """
        self.dims = dims
        self.n_subsystems = len(dims)

    def _embed(self, op: qt.Qobj, index: int) -> qt.Qobj:
        """Embed a local operator into the full Hilbert space at `index`."""
        ops = [qt.qeye(d) for d in self.dims]
        ops[index] = op
        return qt.tensor(ops)

    def annihilate(self, index: int) -> qt.Qobj:
        return self._embed(qt.destroy(self.dims[index]), index)

    def number(self, index: int) -> qt.Qobj:
        a = self.annihilate(index)
        return a.dag() * a

    def identity(self) -> qt.Qobj:
        return qt.tensor([qt.qeye(d) for d in self.dims])

    def computational_projector(self, n_qubits: int) -> qt.Qobj:
        """
        Projector onto the computational subspace: qubit levels {0,1}
        and coupler in |0>.

        This is used to quantify leakage.
        """
        # Build projector |comp><comp| by summing over computational basis
        projector = qt.Qobj(
            np.zeros((np.prod(self.dims), np.prod(self.dims))),
            dims=[self.dims, self.dims],
        )
        # Iterate over all computational basis states
        for bits in itertools.product(*[range(min(d, 2)) for d in self.dims[:n_qubits]]):
            state_indices = list(bits) + [0]  # coupler in |0>
            basis_vecs = [
                qt.basis(self.dims[i], state_indices[i])
                for i in range(self.n_subsystems)
            ]
            psi = qt.tensor(basis_vecs)
            projector += psi * psi.dag()
        return projector


