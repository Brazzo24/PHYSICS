"""Phasor (order-domain) analysis of the torsional chain.

Steady state at engine speed Omega: every engine order k is a harmonic at w = k*Omega and every
quantity is one complex number (phasor) per order, with  x(t) = Re( X e^{j w t} ).

    Z(w) X = F                      Z = K - w^2 M + j w C   (one linear solve per rpm and order)
    velocity      V = j w X          (leads X by 90 deg)
    acceleration  A = -w^2 X         (180 deg)
    element twist D = B X,  element torque T = (k + j w c) D       (loss angle atan(w c / k))
    power         P_in,i  = 1/2 Re( F_i conj(V_i) )                 (mean power fed in at node i)
                  P_diss,e = 1/2 w^2 c_e |D_e|^2                    (mean power dissipated in e)
                  -> sum P_in = sum P_diss  (energy balance, used as a check)

Excitation: per cylinder the order spectrum of gas + oscillating-mass torque from the
crank-torsion-rootcause study of the same engine (T(theta) = Re(A_k e^{j k theta}), theta from firing
TDC); a cylinder firing at crank angle theta_f contributes A_k e^{-j k theta_f} at its crank-pin node.

Linear only (stage-1 damper rate, no friction disc, no lash). Nonlinear elements -> transient model
or (later) describing functions.
"""
import os
import sys
import importlib.util
from dataclasses import dataclass
import numpy as np


# ------------------------------------------------------------------------------------- excitation
def load_rootcause(inp):
    """Import the engine and pressure model of crank-torsion-rootcause (same engine)."""
    d = os.path.abspath(inp.ROOTCAUSE_DIR)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"crank-torsion-rootcause not found at {d} (inputs.ROOTCAUSE_DIR)")
    if d not in sys.path:
        sys.path.append(d)                      # append: our own 'inputs' module keeps priority
    spec = importlib.util.spec_from_file_location("rc_inputs", os.path.join(d, "inputs.py"))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    from torsion import excitation as rcx       # noqa: E402  (package of crank-torsion-rootcause)
    return rc, rcx


@dataclass
class EngineExcitation:
    rpm: np.ndarray                 # [n_rpm]
    orders: np.ndarray              # [n_ord]
    names: list                     # cylinder names
    nodes: np.ndarray               # 0-based node index (in the model used) per cylinder
    fire_deg: np.ndarray            # firing angle per cylinder
    A: np.ndarray                   # [n_cyl, n_rpm, n_ord] complex torque phasor incl. firing phase
    Tmean: np.ndarray               # [n_cyl, n_rpm] mean torque per cylinder
    imep: np.ndarray                # [n_rpm]


def engine_excitation(inp, dl, rpm, orders, gas=True, inertia=True):
    rc, rcx = load_rootcause(inp)
    eng, pm = rc.engine(inp.FIRING), rc.pressure()
    e = rcx.build_excitation(eng, pm, np.asarray(rpm, float), np.asarray(orders, float))
    C = (e.Cg if gas else 0) + (e.Ci if inertia else 0)
    names, nodes, fire, A = [], [], [], []
    for c in eng.cylinders:
        names.append(c.name)
        nodes.append(dl.locate(inp.NODES[inp.CYLINDER_NODES[c.name] - 1][0]))
        fire.append(c.fire_deg)
        A.append(C * np.exp(-1j * np.asarray(orders)[None, :] * np.deg2rad(c.fire_deg)))
    Tm = np.array([e.Tmean for _ in names])
    return EngineExcitation(np.asarray(rpm, float), np.asarray(orders, float), names, np.array(nodes),
                            np.array(fire), np.array(A), Tm, e.imep_bar)


_TABLES = {}


def excitation_tables(inp, dl):
    """Per-cylinder order phasors on inp.EXC_RPM_GRID for the transient models (orders <= TRANSIENT_MAX_ORDER).
    Returns dict(nodes [c], orders [k], grid [r], G [c, r, k] gas, M [c, r, k] oscillating mass) incl. firing phase."""
    orders = np.arange(0.5, inp.TRANSIENT_MAX_ORDER + 1e-9, 0.5)
    key = (tuple(dl.node_names), tuple(orders), tuple(inp.EXC_RPM_GRID), inp.FIRING)
    if key not in _TABLES:
        g = engine_excitation(inp, dl, inp.EXC_RPM_GRID, orders, gas=True, inertia=False)
        m = engine_excitation(inp, dl, inp.EXC_RPM_GRID, orders, gas=False, inertia=True)
        _TABLES[key] = dict(nodes=g.nodes, names=g.names, orders=orders, grid=np.asarray(inp.EXC_RPM_GRID, float),
                            G=g.A, M=m.A, fire_deg=g.fire_deg)
    return _TABLES[key]


def ripple_excitation(inp, dl, rpm, ripple):
    """Excitation of the transient model: sum_k A_k sin(k phi_crank), shared equally by the crank pins
    (used to verify the phasor solver against the time-domain model). sin -> phasor -j."""
    orders = np.array(sorted(ripple))
    pins = [dl.locate(inp.NODES[i - 1][0]) for i in inp.EXC_NODES]
    A = np.array([[[-1j * ripple[k] / len(pins) for k in orders]] * len(rpm) for _ in pins])
    return EngineExcitation(np.asarray(rpm, float), orders, [f"pin{i}" for i in range(len(pins))],
                            np.array(pins), np.zeros(len(pins)), A, np.zeros((len(pins), len(rpm))),
                            np.zeros(len(rpm)))


def force_vector(dl, exc):
    """F [n_rpm, n_ord, n] (cylinders on the same node are summed)."""
    F = np.zeros((len(exc.rpm), len(exc.orders), dl.n), complex)
    for c, nd in enumerate(exc.nodes):
        F[:, :, nd] += exc.A[c]
    return F


# ------------------------------------------------------------------------------------- solver
@dataclass
class PhasorResult:
    rpm: np.ndarray
    orders: np.ndarray
    w: np.ndarray                   # [n_rpm, n_ord] rad/s
    F: np.ndarray                   # [n_rpm, n_ord, n]
    X: np.ndarray                   # [n_rpm, n_ord, n]   angle phasors
    D: np.ndarray                   # [n_rpm, n_ord, m]   element twist phasors
    T: np.ndarray                   # [n_rpm, n_ord, m]   element torque phasors
    P_in: np.ndarray                # [n_rpm, n_ord, n]   mean input power per node [W]
    P_diss: np.ndarray              # [n_rpm, n_ord, m + n]  dissipation per element, then per node damper

    @property
    def V(self):
        return 1j * self.w[..., None] * self.X

    @property
    def Acc(self):
        return -(self.w[..., None] ** 2) * self.X


def solve(dl, exc, F=None):
    M, K, C = dl.matrices()
    B = dl.incidence()
    F = force_vector(dl, exc) if F is None else F
    w = exc.rpm[:, None] * np.pi / 30 * exc.orders[None, :]
    Z = K[None, None] - (w ** 2)[..., None, None] * M[None, None] + 1j * w[..., None, None] * C[None, None]
    X = np.linalg.solve(Z, F[..., None])[..., 0]
    D = X @ B.T
    T = (dl.k + 1j * w[..., None] * dl.c) * D
    V = 1j * w[..., None] * X
    P_in = 0.5 * np.real(F * np.conj(V))
    P_diss = np.concatenate([0.5 * w[..., None] ** 2 * dl.c * np.abs(D) ** 2,
                             0.5 * w[..., None] ** 2 * dl.c_node * np.abs(X) ** 2], axis=-1)
    return PhasorResult(exc.rpm, exc.orders, w, F, X, D, T, P_in, P_diss)


# ------------------------------------------------------------------------------------- modal views
def modal_coordinates(dl, f, Phi, res):
    """Modal decomposition with diagonal (proportional-approximation) damping:
    q_r = phi_r^T F / (w_r^2 - w^2 + j w c_r),  c_r = phi_r^T C phi_r.  Returns q [n_rpm, n_ord, n_modes]."""
    _, _, C = dl.matrices()
    wr = 2 * np.pi * f
    cr = np.einsum("ir,ij,jr->r", Phi, C, Phi)
    g = res.F @ Phi                                                   # modal forces
    w = res.w[..., None]
    return g / (wr ** 2 - w ** 2 + 1j * w * cr)


def element_modal_contributions(dl, Phi, q, w, e):
    """Torque phasor of element e split into modal contributions [..., n_modes]."""
    B = dl.incidence()
    return (dl.k[e] + 1j * w[..., None] * dl.c[e]) * (B[e] @ Phi)[None, None, :] * q


def phase_star_efficiency(Phi, nodes, fire_deg, orders):
    """eta[r, k] = |sum_c phi_r(c) e^{-j k theta_c}| / sum_c |phi_r(c)|  (0: cylinders cancel, 1: all in phase).
    Pure geometry x firing order x mode shape (identical cylinders assumed)."""
    ph = Phi[nodes, :]                                                # [n_cyl, n_modes]
    e = np.exp(-1j * np.outer(np.deg2rad(fire_deg), orders))          # [n_cyl, n_ord]
    num = np.abs(np.einsum("cr,ck->rk", ph, e))
    return num / np.maximum(np.abs(ph).sum(0)[:, None], 1e-300)


# ------------------------------------------------------------------------------------- synthesis
def mean_element_torque(dl, exc):
    """Quasi-static mean torque per element [n_rpm, m] (chain: sum of cylinder mean torques upstream)."""
    Tm = np.zeros((len(exc.rpm), dl.m))
    for c, nd in enumerate(exc.nodes):
        Tm[:, dl.a >= nd] += exc.Tmean[c][:, None]
    return Tm


def synthesize(P, orders, n_theta=1440):
    """Time signal over one 720 deg cycle from order phasors P [..., n_ord] -> [..., n_theta]."""
    th = np.linspace(0, 4 * np.pi, n_theta, endpoint=False)
    return np.real(P @ np.exp(1j * np.outer(orders, th)))
