"""
weave.aero
==========
Aerodynamic forces for the linearised multibody model (:mod:`weave.multibody`).

Each :class:`AeroElement` is a force acting at a centre of pressure (CoP) fixed
to the rear frame or to the steering assembly.  With the air at rest and the
CoP moving with world velocity v_P, the relative wind is w = -v_P and

    drag        F_D = 1/2 rho CdA |w| w                (along the relative wind)
    down-force  F_L = -1/2 rho ClA |w|^2 z_b           (body-fixed, ROTATES with the
                                                        parent body -> follower force)
    side force  F_S = 1/2 rho CyA |w| (w . y_b) y_b    (linear in the air sideslip
                                                        beta ~ -(w . y_b)/|w|)

The generalised forces Q_i = F . dP/dq_i are linearised exactly with the same
second-order jets that build the Lagrangian:

    dQ_i/dz_j = sum_k  dF_k/dz_j dP_k/dq_i  +  F_k d2P_k/dq_i dq_j,   z = (q, qdot)

so geometric ("follower") stiffness, aero damping and the stiffness that a
constant force acquires through the constraint geometry (the analogue of the
gravity terms) all come out without hand derivation.

Two consequences of aero that act through the *trim* rather than through the
virtual work of the aero forces themselves are included as options:

* drive balance : the rear tyre delivers a longitudinal force equal to the total
  drag (constant speed), applied at the rear contact point along the wheel
  heading.  Without it the drag would be an unbalanced external force.
* load transfer : steady wheel loads with down-force and the pitch moment of
  drag and drive; the tyres are re-linearised at these loads with the legacy
  Magic-Formula functions (cornering and camber stiffness depend on Fz).

Usage
-----
>>> bike = from_legacy()
>>> aero = AeroModel.motogp_like(bike)
>>> lb   = linearize_aero(bike, aero)       # drop-in replacement for linearize()
>>> modes_at(lb, 250/3.6)
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple
import csv
import numpy as np

from .jets import Jet, jsqrt, vdot, matvec
from .multibody import LinearBike, linearize, _Kin, NQ, N, IY
from .params import BikeModel, Tyre, G
from ._legacy.pacejka_moto_stage12 import MotorcycleParams
from ._legacy.pacejka_moto_stage3 import cornering_stiffness, camber_stiffness

RHO = 1.20


@dataclass
class AeroElement:
    """One aerodynamic force element.

    pos    : CoP in rear-frame axes, origin = rear-wheel centre (x fwd, z up) [m]
    parent : 'rear' (frame/fairing) or 'front' (steers with the fork)
    CdA    : drag area [m^2]
    ClA    : DOWN-force area [m^2] (negative = lift), body-fixed (rotates with parent)
    CyA    : side-force derivative area [m^2/rad]: F_side = -q CyA beta
    """
    name: str
    pos: Tuple[float, float, float]
    parent: str = "rear"
    CdA: float = 0.0
    ClA: float = 0.0
    CyA: float = 0.0


@dataclass
class AeroModel:
    elements: List[AeroElement] = field(default_factory=list)
    rho: float = RHO
    drive_balance: bool = True      # rear tyre drive force = total drag
    load_transfer: bool = True      # re-linearise tyres at aero-modified wheel loads
    legacy_params: Optional[MotorcycleParams] = None   # for the Magic-Formula tyre functions
    rear_trail_factor: float = 0.85                    # as in from_legacy()

    # -- presets --------------------------------------------------------------
    @staticmethod
    def motogp_like(bike: BikeModel, winglet_ClA: float = 0.07, winglet_LD: float = 6.0,
                    body_CdA: float = 0.30, body_CyA: float = 0.0,
                    cop_height: float = 0.70, cop_x: float = 0.75,
                    winglet_x: Optional[float] = None, winglet_height: float = 0.68,
                    **kw) -> "AeroModel":
        """Body (rider+fairing) drag at a high CoP plus a front winglet package.
        Defaults follow notebook 01: total front-aero ClA 0.07 m^2 (35-50 kg at
        350 km/h), L/D 6, CoP 0.70 m above ground.  Heights are above ground."""
        r = bike.geom.r_rear
        wx = bike.geom.wheelbase - 0.15 if winglet_x is None else winglet_x
        els = [AeroElement("body (rider+fairing)", (cop_x, 0.0, cop_height - r), "rear",
                           CdA=body_CdA, CyA=body_CyA)]
        if winglet_ClA:
            els.append(AeroElement("front winglets", (wx, 0.0, winglet_height - r), "rear",
                                   CdA=winglet_ClA / winglet_LD, ClA=winglet_ClA))
        return AeroModel(els, **kw)

    @staticmethod
    def winglets_from_map(csv_path: str, bike: BikeModel, lean_deg: float = 0.0, scale: float = 1.0,
                          x: Optional[float] = None, height: float = 0.68) -> AeroElement:
        """Winglet element from the VLM aero map (notebook 02, columns ClA_inplane_m2,
        CdA_induced_m2, CdA_profile_m2).  For the straight-running linearisation only
        the upright row matters: the out-of-plane part grows ~phi^3 and drops out."""
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        row = min(rows, key=lambda r_: abs(float(r_["lean_deg"]) - lean_deg))
        ClA = scale * float(row["ClA_inplane_m2"])
        CdA = scale * (float(row["CdA_induced_m2"]) + float(row["CdA_profile_m2"]))
        wx = bike.geom.wheelbase - 0.15 if x is None else x
        return AeroElement("winglets (VLM map)", (wx, 0.0, height - bike.geom.r_rear), "rear",
                           CdA=CdA, ClA=ClA)

    # -- steady quantities ------------------------------------------------------
    def total_drag(self, u: float) -> float:
        return 0.5 * self.rho * u * u * sum(e.CdA for e in self.elements)

    def wheel_loads(self, bike: BikeModel, u: float) -> Tuple[float, float]:
        """Steady normal loads (front, rear) at speed u, upright.  Moments about the
        rear contact: weight, down-force at x_k, drag at height h_k (above ground);
        the drive force acts in the ground plane and has no moment there."""
        Fz_f0, Fz_r0 = bike.static_loads()
        if not self.load_transfer:
            return Fz_f0, Fz_r0
        q = 0.5 * self.rho * u * u
        w, r = bike.geom.wheelbase, bike.geom.r_rear
        L = sum(q * e.ClA for e in self.elements)
        M = sum(q * e.ClA * e.pos[0] - q * e.CdA * (e.pos[2] + r) for e in self.elements)
        Fz_f = Fz_f0 + M / w
        return Fz_f, Fz_r0 + L - M / w

    def tyres_at(self, bike: BikeModel, u: float) -> Tuple[Tyre, Tyre]:
        if not self.load_transfer:
            return bike.tyre_front, bike.tyre_rear
        p = self.legacy_params or MotorcycleParams()
        Fz_f, Fz_r = self.wheel_loads(bike, u)
        tf = replace(bike.tyre_front, c_alpha=cornering_stiffness(Fz_f, p),
                     c_gamma=camber_stiffness(Fz_f, p))
        tr = replace(bike.tyre_rear, c_alpha=cornering_stiffness(Fz_r, p),
                     c_gamma=camber_stiffness(Fz_r, p))
        return tf, tr


# ---------------------------------------------------------------------------
# linearised generalised forces
# ---------------------------------------------------------------------------
def _J(x):
    return x if isinstance(x, Jet) else Jet.const(x, N)


def _col(R, j):
    return [_J(R[0][j]), _J(R[1][j]), _J(R[2][j])]


def _virtual_work_jacobian(P, F):
    """Q_i = F . dP/dq_i  ->  (Q0 [NQ], dQ/dz [NQ, N])."""
    Q0 = np.zeros(NQ)
    J = np.zeros((NQ, N))
    for Pk, Fk in zip(P, F):
        Pk, Fk = _J(Pk), _J(Fk)
        Q0 += Fk.v * Pk.g[:NQ]
        J += np.outer(Pk.g[:NQ], Fk.g) + Fk.v * Pk.H[:NQ, :]
    return Q0, J


def _world_point(kin, rel):
    """World position of a point (relative offset rel from O) as Jets.  The
    longitudinal position of O is cyclic and carries no virtual displacement."""
    return [_J(rel[0]), kin.q[IY] + rel[1], kin.zO + rel[2]]


def aero_generalized_forces(bike: BikeModel, aero: AeroModel, u: float,
                            world_fixed_down: bool = False):
    """Linearised aero generalised forces at speed u: returns (Q0, dQ/dq, dQ/dqdot).
    ``world_fixed_down`` makes the down-force act along -z(world) instead of the
    body axis (conservative; used by the tests)."""
    kin = _Kin(bike, u)
    rho = aero.rho
    Q0 = np.zeros(NQ)
    J = np.zeros((NQ, N))
    for e in aero.elements:
        R = kin.orientation(e.parent)
        rel = kin.rel_pos(e.parent, e.pos)
        P = _world_point(kin, rel)
        v = kin.velocity(rel)
        w = [-_J(x) for x in v]                          # relative wind
        w2 = vdot(w, w)
        sp = jsqrt(w2)
        F = [Jet.const(0.0, N)] * 3
        if e.CdA:
            F = [F[i] + 0.5 * rho * e.CdA * sp * w[i] for i in range(3)]
        if e.ClA:
            zb = [_J(0.0), _J(0.0), _J(1.0)] if world_fixed_down else _col(R, 2)
            F = [F[i] - 0.5 * rho * e.ClA * w2 * zb[i] for i in range(3)]
        if e.CyA:
            yb = _col(R, 1)
            wy = vdot(w, yb)
            F = [F[i] + 0.5 * rho * e.CyA * sp * wy * yb[i] for i in range(3)]
        q0, j = _virtual_work_jacobian(P, F)
        Q0 += q0
        J += j
    if aero.drive_balance and aero.total_drag(u) > 0:
        q0, j = _drive_force(bike, kin, aero.total_drag(u))
        Q0 += q0
        J += j
    return Q0, J[:, :NQ], J[:, NQ:]


def _drive_force(bike: BikeModel, kin, Fx: float):
    """Rear-tyre longitudinal force Fx at the contact point, along the wheel heading."""
    r = bike.geom.r_rear
    R = kin.RB
    n = [_J(R[0][1]), _J(R[1][1]), _J(R[2][1])]
    nz = n[2]
    inv = 1.0 / jsqrt(1.0 - nz * nz)
    ez = [0.0, 0.0, 1.0]
    d = [-(ez[i] - nz * n[i]) * (r * inv) for i in range(3)]      # centre -> contact
    ex_ = [n[1] * inv, -n[0] * inv, _J(0.0)]                      # heading in ground plane
    P = _world_point(kin, d)
    F = [Fx * ex_[i] for i in range(3)]
    return _virtual_work_jacobian(P, F)


# ---------------------------------------------------------------------------
class AeroLinearBike(LinearBike):
    """LinearBike with aerodynamic stiffness / damping and speed-dependent tyres.
    Works with modes_at, speed_sweep, critical_speeds, simulate unchanged."""

    def __init__(self, base: LinearBike, aero: AeroModel):
        super().__init__(base.model, base.H0, base.H1, base.H2, base.g0, base.tyres)
        self.base_model = base.model
        self.aero = aero
        self._cache = {}

    def _aero_terms(self, u):
        key = round(float(u), 9)
        if key not in self._cache:
            self._cache[key] = aero_generalized_forces(self.base_model, self.aero, u)
        return self._cache[key]

    def MCK(self, u: float):
        M, C, K = super().MCK(u)
        _, Jq, Jqd = self._aero_terms(u)
        return M, C - Jqd, K - Jq

    def full_state_space(self, u: float):
        tf, tr = self.aero.tyres_at(self.base_model, u)
        self.model = replace(self.base_model, tyre_front=tf, tyre_rear=tr)
        try:
            return super().full_state_space(u)
        finally:
            self.model = self.base_model

    def residual_force(self, u: float) -> np.ndarray:
        """Aero generalised force at the reference state (should be ~0 for a
        symmetric bike: straight running stays an equilibrium)."""
        return self._aero_terms(u)[0]


def linearize_aero(model: BikeModel, aero: AeroModel) -> AeroLinearBike:
    """Drop-in replacement for :func:`weave.linearize` with aerodynamics."""
    return AeroLinearBike(linearize(model), aero)
