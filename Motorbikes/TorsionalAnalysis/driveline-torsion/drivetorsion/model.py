"""Lumped torsional chain: data container and system matrices (all referred to the crank)."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Driveline:
    node_names: list
    J: np.ndarray                 # reduced inertias [kg m^2]
    el_names: list
    a: np.ndarray                 # element input node (0-based)
    b: np.ndarray                 # element output node (0-based)
    k: np.ndarray                 # reduced stiffness [Nm/rad]
    c: np.ndarray                 # reduced damping [Nm s/rad]
    zeta: np.ndarray
    c_node: np.ndarray            # absolute damping to ground
    nl: dict = field(default_factory=dict)   # element index -> dict(lash, phi_stop, k_stop)

    @property
    def n(self):
        return len(self.J)

    @property
    def m(self):
        return len(self.k)

    def incidence(self):
        """B (m x n): element twist  delta = B @ phi  (delta = phi_a - phi_b)."""
        B = np.zeros((self.m, self.n))
        B[np.arange(self.m), self.a] = 1.0
        B[np.arange(self.m), self.b] = -1.0
        return B

    def matrices(self):
        B = self.incidence()
        M = np.diag(self.J)
        K = B.T @ np.diag(self.k) @ B
        C = B.T @ np.diag(self.c) @ B + np.diag(self.c_node)
        return M, K, C

    def el_index(self, name):
        return self.el_names.index(name)

    def node_index(self, name):
        return self.node_names.index(name)


def build(inp):
    """Build the reduced model from an inputs module (see inputs.py)."""
    names = [n for n, _ in inp.NODES]
    n_r = np.asarray(inp.NODE_RATIO, float)
    J = np.array([j for _, j in inp.NODES]) * n_r**2
    el_names = [e[0] for e in inp.ELEMENTS]
    a = np.array([e[1] - 1 for e in inp.ELEMENTS])
    b = np.array([e[2] - 1 for e in inp.ELEMENTS])
    e_r = np.array([n_r[ai] if r is None else r for ai, r in zip(a, inp.ELEMENT_RATIO)])
    k = np.array([e[3] for e in inp.ELEMENTS]) * e_r**2
    zeta = np.array([e[4] for e in inp.ELEMENTS])
    ref = [e[5] if len(e) > 5 else "L" for e in inp.ELEMENTS]
    Jup = np.array([J[:ai + 1].sum() for ai in a])
    Jdn = np.array([J[bi:].sum() for bi in b])
    Jeff = np.where(np.array(ref) == "S", Jup * Jdn / (Jup + Jdn), J[a] * J[b] / (J[a] + J[b]))
    c = 2.0 * zeta * np.sqrt(k * Jeff)
    nl = {el_names.index(nm): dict(p) for nm, p in inp.NONLINEAR.items()}
    return Driveline(names, J, el_names, a, b, k, c, zeta, np.asarray(inp.NODE_DAMPING, float) * n_r**2, nl)
