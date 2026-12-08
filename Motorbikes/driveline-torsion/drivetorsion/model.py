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
    groups: list = None                      # reduced models: full-model node names lumped into each node
    C_extra: np.ndarray = None               # reduced models: extra series compliance per element [rad/Nm]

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

    def locate(self, name):
        """Index of the node that contains full-model node `name` (same as node_index for unreduced models)."""
        if name in self.node_names:
            return self.node_names.index(name)
        for i, g in enumerate(self.groups or []):
            if name in g:
                return i
        raise KeyError(name)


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


def reduce_small_inertias(dl, J_min):
    """Merge nodes with J < J_min (model-order reduction for transient runs).
    Interior node: its two elements become one series element (k and c in series), J split half/half
    to the neighbours. End node: J added to the neighbour, end element dropped.
    Removes the very high local modes; the low modes are practically unchanged (check with modal)."""
    names, J = list(dl.node_names), list(dl.J)
    els = [dict(name=dl.el_names[e], a=int(dl.a[e]), b=int(dl.b[e]), k=dl.k[e], c=dl.c[e], z=dl.zeta[e],
                nl=dl.nl.get(e)) for e in range(dl.m)]
    cn = list(dl.c_node)
    while True:
        cand = [i for i in range(len(J)) if J[i] < J_min]
        if not cand:
            break
        i = cand[0]
        left = [e for e in els if e["b"] == i]
        right = [e for e in els if e["a"] == i]
        if any(e["nl"] for e in left + right):
            raise ValueError(f"node {names[i]} touches a nonlinear element")
        if left and right:
            l, r = left[0], right[0]
            J[l["a"]] += J[i] / 2
            J[r["b"]] += J[i] / 2
            new = dict(name=f"{l['name']}+{r['name']}", a=l["a"], b=r["b"], k=1 / (1 / l["k"] + 1 / r["k"]),
                       c=1 / (1 / l["c"] + 1 / r["c"]) if l["c"] > 0 and r["c"] > 0 else 0.0, z=l["z"], nl=None)
            els = [e for e in els if e is not l and e is not r] + [new]
        else:
            e = (left or right)[0]
            nb = e["a"] if left else e["b"]
            J[nb] += J[i]
            els = [x for x in els if x is not e]
        cn_i = cn[i]
        # renumber
        del names[i], J[i], cn[i]
        for e in els:
            e["a"] -= e["a"] > i
            e["b"] -= e["b"] > i
        if cn_i:
            cn[min(i, len(cn) - 1)] += cn_i
    els.sort(key=lambda e: e["a"])
    nl = {k: e["nl"] for k, e in enumerate(els) if e["nl"]}
    return Driveline(names, np.array(J), [e["name"] for e in els], np.array([e["a"] for e in els]),
                     np.array([e["b"] for e in els]), np.array([e["k"] for e in els]),
                     np.array([e["c"] for e in els]), np.array([e["z"] for e in els]), np.array(cn), nl)


def build_transient(inp):
    """Model used for the transient runs (Python and Modelica): full or reduced (inputs.TRANSIENT_J_MIN)."""
    dl = build(inp)
    jm = getattr(inp, "TRANSIENT_J_MIN", 0.0)
    return reduce_small_inertias(dl, jm) if jm > 0 else dl
