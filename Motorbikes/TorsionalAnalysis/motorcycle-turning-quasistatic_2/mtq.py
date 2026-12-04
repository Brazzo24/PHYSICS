"""
mtq.py - Motorcycle Turning, Quasi-static
=========================================

A deliberately *transparent* quasi-static model of a motorcycle in a steady turn.
It is not meant to be a high-fidelity simulator. Each effect can be switched
on or off on its own, so that a discussion can go "effect by effect".

Conventions (used everywhere in the notebooks)
----------------------------------------------
* Left-hand turn. Turn centre on +y. Lean angle phi > 0 = leaning into the turn.
* x forward, y left, z up (ground frame, SAE-like but y left / z up).
* Lateral tyre force Fy > 0 points towards the turn centre.
* Slip angle alpha > 0 produces a positive Fy (towards the centre).
* Yaw moment N > 0 = yaws INTO the turn (tightens the line).
* lf = horizontal distance CoG -> front contact, lr = CoG -> rear contact, p = lf + lr.
* ax > 0 = accelerating (driving), ax < 0 = braking.
* Steering torque tau > 0 = the rider applies a torque that steers INTO the turn.

Effect switches (`Effects`)
---------------------------
tyre_width     contact point moves to the side of the tyre (crown radius)
gyro           roll moment from spinning wheels on a yawing bike
xoffset_yaw    yaw moment of longitudinal tyre forces acting at the contact
               line, which is laterally offset from the leaning CoG
load_sens      normalised tyre stiffnesses drop with vertical load
combined_slip  friction ellipse: Fx reduces the lateral capacity/stiffness
front_camber   steering adds front-wheel camber (delta * sin(eps))
aero_drag      drag needs drive force (matters for the x-offset yaw term)

Everything is kept explicit (no hidden state) so it can be read alongside the
notebook derivations.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace, asdict
import numpy as np

G = 9.81
RHO = 1.2

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass
class Tyre:
    """Normalised, very simple tyre (per unit vertical load).

    Fy_lin / Fz = k_alpha * alpha + k_gamma * gamma          (linear part)
    Fy / Fz     = mu * tanh( Fy_lin / (mu * Fz) )            (saturation)

    k_alpha [1/rad] : normalised cornering stiffness  C_alpha / Fz
    k_gamma [1/rad] : normalised camber stiffness      C_gamma / Fz
    q_load  [-]     : load sensitivity, k(Fz) = k0 * (1 - q * (Fz/Fz0 - 1))
    Fz0     [N]     : nominal load of the tyre (where k = k0)
    mu      [-]     : peak friction coefficient
    crown   [m]     : crown (cross-section) radius of the tyre
    tp      [m]     : pneumatic trail (aligning moment = -tp * Fy_slip)
    """
    k_alpha: float = 14.0
    k_gamma: float = 1.0
    q_load: float = 0.15
    Fz0: float = 1250.0
    mu: float = 1.3
    crown: float = 0.06
    tp: float = 0.02


@dataclass
class Bike:
    """Generic sports bike + rider. All lengths in m, masses in kg."""
    name: str = "baseline"
    m: float = 245.0            # bike + rider
    p: float = 1.42             # wheelbase
    lr: float = 0.74            # CoG -> rear contact (horizontal). front share = lr/p
    h: float = 0.62             # CoG height (upright)
    rf: float = 0.30            # front wheel radius
    rr: float = 0.32            # rear wheel radius
    Iwf: float = 0.55           # front wheel spin inertia (incl. discs)
    Iwr: float = 0.85           # rear wheel spin inertia (incl. sprocket, + engine share)
    eps_deg: float = 24.0       # rake (caster) angle
    trail: float = 0.100        # ground trail a (measured on the ground)
    m_ff: float = 12.0          # steered mass (front assembly)
    e_ff: float = 0.02          # front assembly CoG offset ahead of steering axis
    CdA: float = 0.30           # drag area (rider tucked)
    f_roll: float = 0.015       # rolling resistance coefficient
    rider_frac: float = 0.30    # rider mass fraction (for hang-off studies)
    hang_off: float = 0.0       # lateral shift of rider CoG into the turn [m]
    brake_front_share: float = 0.85
    front: Tyre = field(default_factory=lambda: Tyre(k_alpha=15.0, k_gamma=0.90, crown=0.060,
                                                     Fz0=1250.0, tp=0.020))
    rear: Tyre = field(default_factory=lambda: Tyre(k_alpha=13.0, k_gamma=0.90, crown=0.085,
                                                    Fz0=1150.0, tp=0.025))

    # ---- derived ---------------------------------------------------------
    @property
    def lf(self) -> float:
        return self.p - self.lr

    @property
    def eps(self) -> float:
        return np.deg2rad(self.eps_deg)

    @property
    def front_share(self) -> float:
        return self.lr / self.p

    @property
    def normal_trail(self) -> float:
        """Mechanical (normal) trail a_n = a * cos(eps)."""
        return self.trail * np.cos(self.eps)

    @property
    def crown_eff(self) -> float:
        """Load-weighted mean crown radius used for the roll balance."""
        fs = self.front_share
        return fs * self.front.crown + (1 - fs) * self.rear.crown

    def with_front_share(self, share: float) -> "Bike":
        """Move the CoG horizontally so that the static front share = share."""
        return replace(self, lr=share * self.p)

    def copy(self, **kw) -> "Bike":
        return replace(self, **kw)


@dataclass
class Effects:
    tyre_width: bool = True
    gyro: bool = True
    xoffset_yaw: bool = True
    load_sens: bool = True
    combined_slip: bool = True
    front_camber: bool = True
    aero_drag: bool = True

    @classmethod
    def none(cls) -> "Effects":
        return cls(**{k: False for k in asdict(cls())})

    def but(self, **kw) -> "Effects":
        return replace(self, **kw)


ALL = Effects()
NONE = Effects.none()

# ---------------------------------------------------------------------------
# 1. Roll balance - lean angle
# ---------------------------------------------------------------------------


def lean_point_mass(ay):
    """Level 1: thin tyres, no gyro: tan(phi) = ay/g."""
    return np.arctan(np.asarray(ay) / G)


def gyro_factor(bike: Bike, eff: Effects = ALL) -> float:
    """Roll balance with spinning wheels: tan(phi0) = ay/g * (1 + k_gyro).

    Gyroscopic roll moment = (Iwf/rf + Iwr/rr) * V * (V/R) * cos(phi)
    acts in the same direction as the centrifugal roll moment m*ay*h*cos(phi).
    """
    if not eff.gyro:
        return 0.0
    return (bike.Iwf / bike.rf + bike.Iwr / bike.rr) / (bike.m * bike.h)


def lean_angle(bike: Bike, ay, eff: Effects = ALL):
    """Bike (frame) lean angle phi for a steady turn with lateral acc. ay.

    phi0 = angle of the line contact -> combined CoG (what the physics wants)
    phi  = angle of the bike symmetry plane (what you see)

    tyre width: phi = phi0 + asin( t sin(phi0) / (h - t) )         (Cossalter)
    hang-off  : rider CoG shifted laterally by d_r -> combined shift d = frac*d_r
                solved numerically: atan2((h-t) sin(phi) + d cos(phi), t + (h-t) cos(phi) - d sin(phi)) = phi0
    """
    ay = np.asarray(ay, dtype=float)
    phi0 = np.arctan(ay / G * (1.0 + gyro_factor(bike, eff)))
    t = bike.crown_eff if eff.tyre_width else 0.0
    d = bike.rider_frac * bike.hang_off
    hc = bike.h - t
    if d == 0.0:
        return phi0 + np.arcsin(np.clip(t * np.sin(phi0) / hc, -1, 1))
    # general case (hang-off): Newton on phi
    phi = phi0.copy() if phi0.ndim else np.array(phi0)
    for _ in range(30):
        y = hc * np.sin(phi) + d * np.cos(phi)
        z = t + hc * np.cos(phi) - d * np.sin(phi)
        f = np.arctan2(y, z) - phi0
        # numerical derivative
        dp = 1e-6
        y2 = hc * np.sin(phi + dp) + d * np.cos(phi + dp)
        z2 = t + hc * np.cos(phi + dp) - d * np.sin(phi + dp)
        df = (np.arctan2(y2, z2) - np.arctan2(y, z)) / dp
        phi = phi - f / df
    return phi


def cog_lateral_offset(bike: Bike, phi, eff: Effects = ALL):
    """Lateral distance (ground plane) between contact line and combined CoG,
    positive = CoG is on the inside of the contact line."""
    t = bike.crown_eff if eff.tyre_width else 0.0
    d = bike.rider_frac * bike.hang_off
    return (bike.h - t) * np.sin(phi) + d * np.cos(phi)


def cog_height(bike: Bike, phi, eff: Effects = ALL):
    """Height of the combined CoG above ground when leaned."""
    t = bike.crown_eff if eff.tyre_width else 0.0
    d = bike.rider_frac * bike.hang_off
    return t + (bike.h - t) * np.cos(phi) - d * np.sin(phi)


# ---------------------------------------------------------------------------
# 2. Kinematics
# ---------------------------------------------------------------------------


def ground_steer_from_handlebar(bike: Bike, delta, phi):
    """Kinematic (ground-plane) steer angle Delta from handlebar angle delta.
    Small-angle approximation (Cossalter):  Delta ~= delta * cos(eps) / cos(phi)."""
    return delta * np.cos(bike.eps) / np.cos(phi)


def handlebar_from_ground_steer(bike: Bike, Delta, phi):
    return Delta * np.cos(phi) / np.cos(bike.eps)


# ---------------------------------------------------------------------------
# 3. Tyre model
# ---------------------------------------------------------------------------


def tyre_coeffs(tyre: Tyre, Fz, Fx=0.0, eff: Effects = ALL):
    """Return effective (k_alpha, k_gamma, mu_y) for given load and Fx."""
    Fz = np.maximum(np.asarray(Fz, dtype=float), 1.0)
    scale = 1.0
    if eff.load_sens:
        scale = np.clip(1.0 - tyre.q_load * (Fz / tyre.Fz0 - 1.0), 0.3, 1.7)
    ka = tyre.k_alpha * scale
    kg = tyre.k_gamma * scale
    mu = tyre.mu
    mu_y = mu * np.ones_like(Fz)
    if eff.combined_slip:
        ux = np.asarray(Fx) / Fz
        mu_y = np.sqrt(np.clip(mu ** 2 - ux ** 2, 1e-6, None))
        # Kamm-circle scaling of the lateral stiffnesses
        ka = ka * mu_y / mu
        kg = kg * mu_y / mu
    return ka, kg, mu_y


def tyre_Fy(tyre: Tyre, Fz, alpha, gamma, Fx=0.0, eff: Effects = ALL):
    """Forward tyre model: lateral force [N]."""
    ka, kg, mu_y = tyre_coeffs(tyre, Fz, Fx, eff)
    lin = ka * alpha + kg * gamma
    return Fz * mu_y * np.tanh(lin / mu_y)


def tyre_alpha_required(tyre: Tyre, Fz, Fy, gamma, Fx=0.0, eff: Effects = ALL):
    """Inverse tyre model: slip angle needed to deliver Fy at camber gamma.
    Returns nan where the demand exceeds the (remaining) grip."""
    ka, kg, mu_y = tyre_coeffs(tyre, Fz, Fx, eff)
    u = np.asarray(Fy) / (np.asarray(Fz) * mu_y)
    with np.errstate(invalid="ignore", divide="ignore"):
        lin = mu_y * np.arctanh(np.where(np.abs(u) < 0.9999, u, np.nan))
    return (lin - kg * gamma) / ka


# ---------------------------------------------------------------------------
# 4. Steady-state cornering solver ("trim")
# ---------------------------------------------------------------------------


@dataclass
class Trim:
    V: float
    R: float
    ax: float
    ay: float
    phi: float
    phi0: float
    Fzf: float
    Fzr: float
    Fxf: float
    Fxr: float
    Fyf: float
    Fyr: float
    alpha_f: float
    alpha_r: float
    gamma_f: float
    gamma_r: float
    Delta_kin: float
    Delta: float
    delta: float
    mu_util_f: float
    mu_util_r: float
    N_xoffset: float
    y_cg: float
    h_cg: float
    ok: bool

    def as_dict(self):
        return asdict(self)


def drag_force(bike: Bike, V, eff: Effects = ALL):
    return 0.5 * RHO * bike.CdA * V ** 2 if eff.aero_drag else 0.0


def trim(bike: Bike, V: float, R: float, ax: float = 0.0, eff: Effects = ALL) -> Trim:
    """Steady (quasi-static) turn at speed V on radius R with longitudinal acc. ax.

    Order of evaluation (one effect per step - mirrors notebook 02-04):
      1. ay = V^2/R ; lean from roll balance
      2. vertical loads incl. longitudinal load transfer (CoG height when leaned)
      3. longitudinal forces (drive / brake / drag / rolling)
      4. lateral forces from Fy-sum + yaw-moment equilibrium about CoG
      5. tyre slips from inverse tyre model (camber + slip)
      6. steer angle: Delta = p/R + alpha_f - alpha_r
    """
    b = bike
    ay = V ** 2 / R
    phi = float(lean_angle(b, ay, eff))
    phi0 = float(np.arctan(ay / G * (1 + gyro_factor(b, eff))))
    hcg = float(cog_height(b, phi, eff))
    ycg = float(cog_lateral_offset(b, phi, eff))

    # vertical loads
    Fzf = b.m * G * b.lr / b.p - b.m * ax * hcg / b.p
    Fzr = b.m * G * b.lf / b.p + b.m * ax * hcg / b.p

    # longitudinal forces
    Fres = drag_force(b, V, eff) + b.f_roll * b.m * G
    Fx_tot = b.m * ax + Fres                      # what the tyres must deliver
    if Fx_tot >= 0:
        Fxf, Fxr = 0.0, Fx_tot
    else:
        Fxf, Fxr = b.brake_front_share * Fx_tot, (1 - b.brake_front_share) * Fx_tot

    # lateral forces: Fyf + Fyr = m ay ; lf Fyf - lr Fyr + y_cg*(Fxf+Fxr) = 0
    Nx = ycg * (Fxf + Fxr) if eff.xoffset_yaw else 0.0
    Fyf = (b.m * ay * b.lr - Nx) / b.p
    Fyr = (b.m * ay * b.lf + Nx) / b.p

    # tyre slips - front camber depends on steer -> small fixed-point loop
    Delta_kin = b.p / R
    gamma_r = phi
    delta = handlebar_from_ground_steer(b, Delta_kin, phi)
    alpha_f = alpha_r = np.nan
    for _ in range(6):
        gamma_f = phi + (delta * np.sin(b.eps) if eff.front_camber else 0.0)
        alpha_f = float(tyre_alpha_required(b.front, Fzf, Fyf, gamma_f, Fxf, eff))
        alpha_r = float(tyre_alpha_required(b.rear, Fzr, Fyr, gamma_r, Fxr, eff))
        Delta = Delta_kin + alpha_f - alpha_r
        delta = handlebar_from_ground_steer(b, Delta, phi)
    _, _, muyf = tyre_coeffs(b.front, Fzf, Fxf, eff)
    _, _, muyr = tyre_coeffs(b.rear, Fzr, Fxr, eff)
    util_f = np.hypot(Fyf, Fxf) / (b.front.mu * Fzf)
    util_r = np.hypot(Fyr, Fxr) / (b.rear.mu * Fzr)
    ok = bool(np.isfinite(alpha_f) and np.isfinite(alpha_r) and Fzf > 0 and Fzr > 0)
    return Trim(V, R, ax, ay, phi, phi0, Fzf, Fzr, Fxf, Fxr, Fyf, Fyr, alpha_f, alpha_r,
                gamma_f, gamma_r, Delta_kin, Delta, delta, float(util_f), float(util_r),
                Nx, ycg, hcg, ok)


def sweep(bike: Bike, V=None, R=None, ay=None, ax=0.0, eff: Effects = ALL):
    """Convenience: sweep one quantity. Give two of (V, R, ay); one may be an array.
    Returns a dict of numpy arrays (all Trim fields)."""
    ax_in = np.atleast_1d(ax).astype(float)
    if ay is not None and V is not None:
        V_, ay_, ax_ = np.broadcast_arrays(np.atleast_1d(V).astype(float), np.atleast_1d(ay).astype(float), ax_in)
        R_ = V_ ** 2 / ay_
    elif ay is not None and R is not None:
        R_, ay_, ax_ = np.broadcast_arrays(np.atleast_1d(R).astype(float), np.atleast_1d(ay).astype(float), ax_in)
        V_ = np.sqrt(ay_ * R_)
    else:
        V_, R_, ax_ = np.broadcast_arrays(np.atleast_1d(V).astype(float), np.atleast_1d(R).astype(float), ax_in)
    rows = [trim(bike, v, r, a, eff) for v, r, a in zip(V_.ravel(), R_.ravel(), ax_.ravel())]
    out = {k: np.array([getattr(t, k) for t in rows]).reshape(V_.shape) for k in Trim.__dataclass_fields__}
    return out


def understeer_gradient(bike: Bike, V=25.0, ay_range=(0.3, 0.7), ax=0.0, eff: Effects = ALL):
    """K = d(alpha_f - alpha_r)/d(ay/g)  [deg per g] at constant speed.
    K > 0: understeer (needs more steer than kinematic), K < 0: oversteer."""
    a = np.linspace(*ay_range, 2) * G
    s = sweep(bike, V=V, ay=a, ax=ax, eff=eff)
    d = np.rad2deg(s["alpha_f"] - s["alpha_r"])
    return (d[1] - d[0]) / ((a[1] - a[0]) / G)


# ---------------------------------------------------------------------------
# 5. Yaw-moment diagram (Milliken Moment Method, single-track version)
# ---------------------------------------------------------------------------


def ay_from_lean(bike: Bike, phi, eff: Effects = ALL):
    """Inverse of lean_angle(): lateral acceleration that matches a bike lean phi."""
    from scipy.optimize import brentq
    phi = float(phi)
    if abs(phi) < 1e-9:
        return 0.0
    f = lambda a: float(lean_angle(bike, a, eff)) - phi
    s = np.sign(phi)
    return brentq(f, 0.0, s * 3 * G) if s > 0 else brentq(f, s * 3 * G, 0.0)


def mmm_point(bike: Bike, V, phi, beta, delta, ax=0.0, eff: Effects = ALL):
    """Lateral force and yaw moment for an imposed state (lean phi, body slip beta,
    handlebar angle delta) at speed V.

    Why the lean is imposed (and not computed from the forces):
    for a single-track vehicle the camber thrust grows with lean and the lean
    grows with ay - the 'self-consistent' ay is ill-posed (the bike is a
    roll-unstable system that the rider stabilises). So the rider *holds* the
    lean phi; it defines the target ay of the roll balance and the yaw rate
    r = ay_target / V. We then ask: with this beta and steer, how much lateral
    acceleration do the tyres deliver, and which yaw moment is left over?
    Trim = (ay_tyres == ay_target) and (N == 0).

    Returns dict(ay=..., N=..., ay_target=..., alpha_f, alpha_r, Fyf, Fyr)
    """
    b = bike
    ay_t = ay_from_lean(b, phi, eff)
    hcg = float(cog_height(b, phi, eff))
    ycg = float(cog_lateral_offset(b, phi, eff))
    Fzf = b.m * G * b.lr / b.p - b.m * ax * hcg / b.p
    Fzr = b.m * G * b.lf / b.p + b.m * ax * hcg / b.p
    Fx_tot = b.m * ax + drag_force(b, V, eff) + b.f_roll * b.m * G
    Fxf, Fxr = (0.0, Fx_tot) if Fx_tot >= 0 else (b.brake_front_share * Fx_tot,
                                                   (1 - b.brake_front_share) * Fx_tot)
    r = ay_t / V
    Delta = ground_steer_from_handlebar(b, delta, phi)
    alpha_f = Delta - beta - b.lf * r / V
    alpha_r = -beta + b.lr * r / V
    gamma_f = phi + (delta * np.sin(b.eps) if eff.front_camber else 0.0)
    Fyf = tyre_Fy(b.front, Fzf, alpha_f, gamma_f, Fxf, eff)
    Fyr = tyre_Fy(b.rear, Fzr, alpha_r, phi, Fxr, eff)
    Nx = ycg * (Fxf + Fxr) if eff.xoffset_yaw else 0.0
    ay = (Fyf * np.cos(Delta) + Fyr) / b.m
    N = b.lf * Fyf * np.cos(Delta) - b.lr * Fyr + Nx
    return dict(ay=ay, N=N, ay_target=ay_t, alpha_f=alpha_f, alpha_r=alpha_r, Fyf=Fyf, Fyr=Fyr)


def mmm_grid(bike: Bike, V, phi, betas_deg, deltas_deg, ax=0.0, eff: Effects = ALL):
    """Vectorised MMM grid at fixed lean. Arrays indexed [beta, delta]."""
    B, D = np.meshgrid(np.deg2rad(betas_deg), np.deg2rad(deltas_deg), indexing="ij")
    out = mmm_point(bike, V, phi, B, D, ax, eff)
    return out


def mmm_trim(bike: Bike, V, phi, ax=0.0, eff: Effects = ALL):
    """Solve (beta, delta) such that ay = ay_target and N = 0."""
    from scipy.optimize import fsolve

    def res(x):
        o = mmm_point(bike, V, phi, x[0], x[1], ax, eff)
        return [(o["ay"] - o["ay_target"]) / G, o["N"] / (bike.m * G * bike.p)]
    sol, info, ier, msg = fsolve(res, [0.0, 0.01], full_output=True)
    return dict(beta=sol[0], delta=sol[1], ok=ier == 1)


def yaw_derivatives(bike: Bike, V, phi, ax=0.0, eff: Effects = ALL, h=1e-4):
    """Stability (N_beta) and control (N_delta) derivatives around the trim [Nm/rad].
    N_beta > 0 : directionally stable (the bike yaws back to its velocity vector).
    x_nsp      : neutral-steer point (where a beta-induced lateral force acts), + = ahead of CoG
    static_margin = -x_nsp/p : > 0 understeer-like / stable, < 0 oversteer-like."""
    t = mmm_trim(bike, V, phi, ax, eff)
    f = lambda b_, d_: mmm_point(bike, V, phi, b_, d_, ax, eff)
    Nb = (f(t["beta"] + h, t["delta"])["N"] - f(t["beta"] - h, t["delta"])["N"]) / (2 * h)
    Nd = (f(t["beta"], t["delta"] + h)["N"] - f(t["beta"], t["delta"] - h)["N"]) / (2 * h)
    Yb = bike.m * (f(t["beta"] + h, t["delta"])["ay"] - f(t["beta"] - h, t["delta"])["ay"]) / (2 * h)
    x_nsp = Nb / Yb                      # neutral-steer point, + = ahead of CoG
    return dict(N_beta=Nb, N_delta=Nd, Y_beta=Yb, x_nsp=x_nsp, static_margin=-x_nsp / bike.p, **t)


# ---------------------------------------------------------------------------
# 6. Steady-state steering torque (about the steering axis)
# ---------------------------------------------------------------------------


def steering_torque(bike: Bike, tr: Trim, eff: Effects = ALL, parts=False):
    """Rider steering torque needed to hold a steady turn (tau > 0 = into the turn).

    Moments of the ground/inertial actions about the steering axis
    (derivation in notebook 06; small steer angle, front frame inertia neglected):

    M_lat    = -a_n * (Fyf cos(phi) - Fzf sin(phi))  : lateral + normal force at
               the (normal) trail. Zero if the front resultant lies in the wheel plane.
    M_crown  = -t_f sin(phi) sin(eps) * (Fzf cos(phi) + Fyf sin(phi)) : contact point
               displaced to the side of the tyre by the crown radius
    M_align  = -tp * Fy_slip,f * cos(phi) * cos(eps) : pneumatic trail (only the slip part
               of the front force produces an aligning moment)
    M_gyro   = -(Iwf V/rf) * r_yaw * cos(phi) * sin(eps) : torque the steering has to
               supply to precess the front wheel (enters with minus: it must be provided)
    M_mass   = m_ff g e_ff sin(phi) : weight of the steered mass ahead of the axis
    M_brake  = -t_f sin(phi) cos(eps) * Fxf : front brake force (Fxf < 0) acting at the
               contact point, which the crown radius has moved to the INSIDE of the wheel
               plane -> steers the wheel INTO the turn ("stand-up" moment, notebook 08)

    tau_rider = -(sum of the moments above)
    """
    b = bike
    phi = tr.phi
    an = b.normal_trail
    M_lat = -an * (tr.Fyf * np.cos(phi) - tr.Fzf * np.sin(phi))
    tf = b.front.crown if eff.tyre_width else 0.0
    M_crown = -tf * np.sin(phi) * np.sin(b.eps) * (tr.Fzf * np.cos(phi) + tr.Fyf * np.sin(phi))
    ka, kg, muy = tyre_coeffs(b.front, tr.Fzf, tr.Fxf, eff)
    Fy_slip = tr.Fzf * ka * tr.alpha_f
    M_align = -b.front.tp * Fy_slip * np.cos(phi) * np.cos(b.eps)
    yaw_rate = tr.V / tr.R
    M_gyro = -(b.Iwf * tr.V / b.rf) * yaw_rate * np.cos(phi) * np.sin(b.eps) if eff.gyro else 0.0
    M_mass = b.m_ff * G * b.e_ff * np.sin(phi)
    M_brake = -tf * np.sin(phi) * np.cos(b.eps) * tr.Fxf
    comps = dict(lateral_vs_normal=M_lat, crown_offset=M_crown, aligning=M_align,
                 gyroscopic=M_gyro, steered_mass=M_mass, brake_force=M_brake)
    tau = -sum(comps.values())
    if parts:
        return tau, {k: -v for k, v in comps.items()}  # as rider-torque contributions
    return tau


# ---------------------------------------------------------------------------
# 7. Rear suspension / chain geometry: anti-squat and pitch under drive
# ---------------------------------------------------------------------------


@dataclass
class Chassis:
    """Planar rear-geometry data, origin at rear contact patch, x forward, z up."""
    swingarm: float = 0.58        # pivot -> rear axle
    pivot_z: float = 0.44         # swingarm pivot height
    cs_dx: float = 0.075          # countershaft relative to pivot (+ forward)
    cs_dz: float = 0.015          # countershaft relative to pivot (+ up)
    r_cs: float = 0.0382          # front sprocket pitch radius (15T, 520)
    r_sp: float = 0.1063          # rear sprocket pitch radius (42T, 520)
    k_rear: float = 95e3          # rear wheel rate [N/m]
    k_front: float = 2 * 10e3     # front wheel rate (two fork legs) [N/m]
    fork_offset: float = 0.030    # triple-clamp + axle offset (normal to steering axis)


def rear_geometry(ch: Chassis, rr: float, pivot_x: float):
    """Rear axle, pivot and countershaft positions for a given pivot x."""
    dz = ch.pivot_z - rr
    dx = np.sqrt(max(ch.swingarm ** 2 - dz ** 2, 1e-9))
    axle = np.array([0.0, rr])
    pivot = np.array([dx, ch.pivot_z])
    cs = pivot + np.array([ch.cs_dx, ch.cs_dz])
    return axle, pivot, cs


def _upper_tangent(c1, r1, c2, r2):
    """Upper external tangent between circles (c1,r1) and (c2,r2). Returns (P1, P2)."""
    d = c2 - c1
    L = np.linalg.norm(d)
    ang = np.arctan2(d[1], d[0])
    a = np.arcsin((r1 - r2) / L)
    nrm_ang = ang + np.pi / 2 - a      # normal direction pointing 'up'
    n = np.array([np.cos(nrm_ang), np.sin(nrm_ang)])
    return c1 + r1 * n, c2 + r2 * n


def _intersect(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    s, _ = np.linalg.solve(A, p2 - p1)
    return p1 + s * d1


def anti_squat(ch: Chassis, bike: Bike):
    """Anti-squat ratio (chain drive), with the instant centre = intersection of
    swingarm line and upper chain run. AS = tan(theta_IC) / (h / p).
    Returns dict with geometry for plotting."""
    axle, pivot, cs = rear_geometry(ch, bike.rr, 0)
    P1, P2 = _upper_tangent(axle, ch.r_sp, cs, ch.r_cs)
    ic = _intersect(axle, pivot - axle, P1, P2 - P1)
    contact = np.array([0.0, 0.0])
    tan_th = ic[1] / ic[0]
    AS = tan_th / (bike.h / bike.p)
    sa_angle = np.degrees(np.arctan2(pivot[1] - axle[1], pivot[0] - axle[0]))
    return dict(AS=AS, ic=ic, axle=axle, pivot=pivot, cs=cs, chain=(P1, P2),
                contact=contact, swingarm_angle=sa_angle, tan_theta=tan_th)


def trail_from_rake(rf, eps, offset):
    """Ground trail from wheel radius, rake and fork offset."""
    return (rf * np.sin(eps) - offset) / np.cos(eps)


def pitch_under_drive(ch: Chassis, bike: Bike, ax):
    """Quasi-static pitch (nose-up positive) under longitudinal acceleration ax.

    dFz = m ax h / p is transferred to the rear. The rear spring sees (1-AS)*dFz,
    the front spring sees -dFz (fork extends). Returns dict incl. new rake/trail.
    """
    g = anti_squat(ch, bike)
    dF = bike.m * ax * bike.h / bike.p
    z_r = -(1 - g["AS"]) * dF / ch.k_rear       # negative = squat
    z_f = dF / ch.k_front                       # positive = fork extends
    theta = np.arctan2(z_f - z_r, bike.p)       # nose-up pitch [rad]
    eps_new = bike.eps + theta
    a0 = trail_from_rake(bike.rf, bike.eps, ch.fork_offset)
    a1 = trail_from_rake(bike.rf, eps_new, ch.fork_offset)
    return dict(AS=g["AS"], dFz=dF, z_rear=z_r, z_front=z_f, pitch_deg=np.degrees(theta),
                rake_deg=np.degrees(eps_new), trail0=a0, trail=a1, dtrail=a1 - a0)


def bike_with_swingarm(bike: Bike, ch: Chassis, swingarm: float, ch_ref: Chassis | None = None):
    """Change swingarm length keeping frame (pivot, CoG, front) fixed.
    The rear contact moves backwards by the change of the horizontal projection.
    Returns (new_bike, new_chassis)."""
    ch_ref = ch_ref or ch
    dz = ch_ref.pivot_z - bike.rr
    dx_old = np.sqrt(ch_ref.swingarm ** 2 - dz ** 2)
    dx_new = np.sqrt(swingarm ** 2 - dz ** 2)
    dp = dx_new - dx_old
    new_bike = replace(bike, p=bike.p + dp, lr=bike.lr + dp)
    return new_bike, replace(ch_ref, swingarm=swingarm)


# ---------------------------------------------------------------------------
# 8. Plot helpers
# ---------------------------------------------------------------------------

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#1f2328"
MUTED = "#6e7781"
GRID = "#d8dee4"


def style():
    """Clean, presentation-friendly matplotlib defaults."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.figsize": (8, 4.6),
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
        "font.size": 10.5,
    })


def label_end(ax, x, y, text, color=INK, dx=4, **kw):
    """Direct label at the end of a line."""
    ax.annotate(text, (x[-1], y[-1]), xytext=(dx, 0), textcoords="offset points",
                va="center", fontsize=9, color=color, **kw)


def draw_topview(ax, bike: Bike, tr: Trim, scale=None, title=None, show_fx=True):
    """Free-body diagram in the ground plane (top view), forces drawn to scale."""
    from matplotlib.patches import FancyArrowPatch, Circle
    b = bike
    scale = scale or 0.55 / (b.m * G)          # m per N
    ax.set_aspect("equal")
    rear = np.array([-b.lr, 0.0])
    front = np.array([b.lf, 0.0])
    cg = np.array([0.0, tr.y_cg])
    # bike line and contact line
    ax.plot([rear[0], front[0]], [0, 0], color=MUTED, lw=6, solid_capstyle="round", alpha=0.35)
    ax.plot([rear[0], front[0]], [0, 0], color=INK, lw=1)
    # front wheel direction
    D = tr.Delta
    L = 0.18
    ax.plot([front[0] - L * np.cos(D), front[0] + L * np.cos(D)],
            [front[1] - L * np.sin(D), front[1] + L * np.sin(D)], color=INK, lw=3)
    ax.plot([rear[0] - L, rear[0] + L], [0, 0], color=INK, lw=3)
    ax.add_patch(Circle(cg, 0.025, color=INK, zorder=5))
    ax.annotate("CoG\n(projected)", cg, xytext=(6, 6), textcoords="offset points", fontsize=8, color=MUTED)

    def arrow(p, v, c, lab):
        a = FancyArrowPatch(p, p + v * scale, arrowstyle="-|>", mutation_scale=12, lw=2, color=c)
        ax.add_patch(a)
        if lab:
            ax.annotate(lab, p + v * scale, xytext=(4, 2), textcoords="offset points", fontsize=8, color=INK)

    nf = np.array([-np.sin(D), np.cos(D)])
    arrow(front, nf * tr.Fyf, PALETTE[0], f"Fyf {tr.Fyf:.0f} N")
    arrow(rear, np.array([0, 1.0]) * tr.Fyr, PALETTE[1], f"Fyr {tr.Fyr:.0f} N")
    arrow(cg, np.array([0, -1.0]) * b.m * tr.ay, MUTED, "m·ay")
    if show_fx and abs(tr.Fxr) > 1:
        arrow(rear, np.array([1.0, 0]) * tr.Fxr, PALETTE[2], f"Fxr {tr.Fxr:.0f} N")
    if show_fx and abs(tr.Fxf) > 1:
        arrow(front, np.array([np.cos(D), np.sin(D)]) * tr.Fxf, PALETTE[2], f"Fxf {tr.Fxf:.0f} N")
    ax.set_xlim(-b.lr - 0.45, b.lf + 0.6)
    ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel("x [m] (forward)")
    ax.set_ylabel("y [m] (to turn centre)")
    ax.grid(False)
    if title:
        ax.set_title(title)


def draw_rearview(ax, bike: Bike, tr: Trim, eff: Effects = ALL, title=None):
    """Rear view: bike plane, combined CoG, tyre crown, resultant force line."""
    from matplotlib.patches import Circle, FancyArrowPatch
    b = bike
    phi = tr.phi
    t = b.crown_eff if eff.tyre_width else 0.0
    ax.set_aspect("equal")
    ax.axhline(0, color=INK, lw=1)
    # crown circle centre: above contact by t, lateral 0 in ground frame;
    # contact point at y = 0, crown centre at (0, t); bike plane passes through crown centre
    c = np.array([0.0, t])
    up = np.array([np.sin(phi), np.cos(phi)])        # bike plane direction (y to the left = +)
    top = c + up * (b.h + 0.45 - t)
    ax.plot([c[0] - up[0] * t, top[0]], [c[1] - up[1] * t, top[1]], color=MUTED, lw=1, ls="--")
    if t > 0:
        ax.add_patch(Circle(c, t, fill=False, color=INK, lw=1.5))
    # bike CoG (in plane) and combined CoG (with hang-off)
    g_bike = c + up * (b.h - t)
    d = b.rider_frac * b.hang_off
    side = np.array([np.cos(phi), -np.sin(phi)])     # in-plane lateral unit (to the inside)
    g = g_bike + side * d
    ax.add_patch(Circle(g, 0.025, color=INK, zorder=5))
    ax.annotate("CoG", g, xytext=(6, 0), textcoords="offset points", fontsize=8)
    # resultant: from contact towards CoG
    ax.add_patch(FancyArrowPatch((0, 0), g * 1.15, arrowstyle="-|>", mutation_scale=12,
                                 color=PALETTE[0], lw=2))
    ax.annotate(f"phi (bike) = {np.degrees(phi):.1f}°\nphi0 (resultant) = {np.degrees(tr.phi0):.1f}°",
                (0.02, 0.97), xycoords="axes fraction", va="top", fontsize=9)
    ax.set_xlim(-0.5, 1.0)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("lateral [m]  (+ = to turn centre)")
    ax.grid(False)
    if title:
        ax.set_title(title)


# ---------------------------------------------------------------------------
# 9. Suspension trim: pitch, dive, rake/trail/wheelbase change (notebook 08)
# ---------------------------------------------------------------------------


def suspension_trim(bike: Bike, ch: Chassis, V: float, R: float, ax: float = 0.0,
                    eff: Effects = ALL, iters: int = 5):
    """Quasi-static trim incl. suspension deflection and the resulting geometry.

    Reference = static, upright (sag) state, where the geometry of `bike` applies.
    Suspension loads act in the BIKE plane: N = Fz cos(phi) + Fy sin(phi)
    (a leaned bike in a steady turn already sees ~ Fz / cos(phi0)).

    Front (telescopic fork, axial rate k_ax = k_front / cos^2 eps):
        F_axial = dN_f cos(eps) - Fxf sin(eps)     (brake force Fxf<0 also compresses: 'pro-dive')
        s_f     = F_axial / k_ax                   (fork compression, + = shorter)
        front axle drop z_f = -s_f cos(eps), wheelbase change dp = -s_f sin(eps)
    Rear (swingarm): equivalent wheel force Fs = N_r - tan(theta) * Fxr
        theta = contact -> chain IC (drive) or contact -> swingarm pivot (rear brake on swingarm)
        z_r = -(Fs - Fs0) / k_rear                 (+ = rear rises)
    Pitch (nose-down +): theta = (z_r - z_f) / p ; rake eps' = eps - theta
    trail' from the rake change with fixed fork offset; CoG height from the axle heights.
    The trim is iterated because loads depend on h and p.

    Returns (Trim, bike_pitched, info dict)
    """
    b0 = bike
    eps0 = b0.eps
    Nf0 = b0.m * G * b0.lr / b0.p
    Nr0 = b0.m * G * b0.lf / b0.p
    g = anti_squat(ch, b0)
    tan_drive = g["tan_theta"]
    tan_brake = g["pivot"][1] / g["pivot"][0]
    k_ax = ch.k_front / np.cos(eps0) ** 2
    b = b0
    info = {}
    for _ in range(iters):
        t = trim(b, V, R, ax, eff)
        phi = t.phi
        Nf = t.Fzf * np.cos(phi) + t.Fyf * np.sin(phi)
        Nr = t.Fzr * np.cos(phi) + t.Fyr * np.sin(phi)
        F_ax = (Nf - Nf0) * np.cos(eps0) - t.Fxf * np.sin(eps0)
        s_f = F_ax / k_ax
        tan_r = tan_drive if t.Fxr >= 0 else tan_brake
        Fs = Nr - tan_r * t.Fxr
        z_r = -(Fs - Nr0) / ch.k_rear
        z_f = -s_f * np.cos(eps0)
        dp = -s_f * np.sin(eps0)
        p_new = b0.p + dp
        theta = (z_r - z_f) / p_new
        eps_new = eps0 - theta
        trail_new = b0.trail + trail_from_rake(b0.rf, eps_new, ch.fork_offset) - trail_from_rake(b0.rf, eps0, ch.fork_offset)
        h_new = b0.h + (b0.lf / b0.p) * z_r + (b0.lr / b0.p) * z_f
        b = replace(b0, p=p_new, lr=b0.lr, h=h_new, eps_deg=float(np.degrees(eps_new)), trail=float(trail_new))
        info = dict(N_f=Nf, N_r=Nr, fork_axial_force=F_ax, fork_travel=s_f, rear_travel=-z_r,
                    z_front=z_f, z_rear=z_r, pitch_deg=float(np.degrees(theta)), rake_deg=float(np.degrees(eps_new)),
                    trail=float(trail_new), wheelbase=p_new, h=h_new,
                    pro_dive_share=float(max(-t.Fxf, 0.0) * np.sin(eps0) / F_ax) if F_ax > 0 else 0.0)
    t = trim(b, V, R, ax, eff)
    return t, b, info


def max_decel(bike: Bike, V: float, phi: float, front_share: float, eff: Effects = ALL, ax_min=-14.0):
    """Largest deceleration (most negative ax) at lean phi before either tyre reaches
    utilisation 1, for a given brake split. Returns (ax_lim, limiting_tyre)."""
    from scipy.optimize import brentq
    b = replace(bike, brake_front_share=front_share)
    ay = max(ay_from_lean(b, max(phi, np.deg2rad(0.5)), eff), 1e-3)
    R = V ** 2 / ay

    def u(a):
        t = trim(b, V, R, a, eff)
        if not (t.Fzf > 0 and t.Fzr > 0):
            return 2.0
        return max(t.mu_util_f, t.mu_util_r) - 1.0
    if u(0.0) > 0:
        return np.nan, "none"
    grid = np.linspace(0.0, ax_min, 57)
    vals = [u(a) for a in grid]
    for k in range(len(grid) - 1):
        if vals[k] <= 0 < vals[k + 1]:
            a = brentq(u, grid[k + 1], grid[k])
            t = trim(b, V, R, a, eff)
            return a, ("front" if t.mu_util_f >= t.mu_util_r else "rear")
    return ax_min, "none"
