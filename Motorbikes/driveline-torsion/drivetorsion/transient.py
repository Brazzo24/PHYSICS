"""Time-domain simulation with nonlinear elements, implicit solver (scipy Radau, analytic Jacobian).

Element laws (identical in the Modelica package, DrivelineTorsion.TorsionElement):
    delta = phi_a - phi_b,  ddelta = w_a - w_b
    linear element:     T = k*delta + c*ddelta
    lash element:       |delta| <= lash  -> T = 0
                        delta >  lash    -> T = max(0, k*(delta-lash) + k_stop*max(0, delta-phi_stop) + c*ddelta)
                        delta < -lash    -> T = min(0, k*(delta+lash) + k_stop*min(0, delta+phi_stop) + c*ddelta)
    primary damper:     T = sK*spring(delta) + k_stop*(max(0, delta-phi_stop) + min(0, delta+phi_stop))
                            + c*ddelta + T_f
                        dT_f/dt = (T_fric*ddelta - sqrt(ddelta^2 + w_eps^2)*T_f) / phi_presl   (Dahl friction)
Excitation and load: see inputs.py, section 6.
"""
import time
import numpy as np
from scipy.integrate import solve_ivp


def interp(x, xs, ys):
    """Piecewise linear with linear extrapolation (same as DrivelineTorsion.interp)."""
    i = int(np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2))
    s = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
    return ys[i] + s * (x - xs[i]), s


class Simulator:
    def __init__(self, dl, man, inp, pd=None):
        """man: manoeuvre dict (inputs.manoeuvres()); pd: primary-damper dict (default inputs.PRIMARY_DAMPER)."""
        self.dl, self.man = dl, man
        self.B = dl.incidence()
        self.exc = np.array([dl.locate(inp.NODES[i - 1][0]) for i in inp.EXC_NODES])
        self.ic = dl.locate(inp.NODES[inp.CRANK_NODE - 1][0])
        self.T_ref = inp.ENGINE["T_max"]
        self.tT = np.array([p[0] for p in man["T_pts"]], float)
        self.vT = np.array([p[1] for p in man["T_pts"]], float)
        self.tW = np.array([p[0] for p in man["rpm_pts"]], float)
        self.vW = np.array([p[1] for p in man["rpm_pts"]], float) * np.pi / 30
        self.J_sum = dl.J.sum()
        nlin = man["nonlinear"]
        self.lash_idx = [e for e in sorted(dl.nl)] if nlin else []
        self.pd = dict(inp.PRIMARY_DAMPER if pd is None else pd)
        self.ipd = dl.el_index(self.pd["element"]) if nlin else None
        self.n_rhs = 0

    # ---------------------------------------------------------------- loads
    def prog(self, t):
        T = interp(t, self.tT, self.vT)[0]
        return self.man["ef"] * T if T > 0 else T

    def engine_torque(self, t, phi_crank):
        T = self.prog(t)
        rip = sum(A * np.sin(k * phi_crank) for k, A in self.man["ripple"].items())
        return T + rip * max(0.0, T) / self.T_ref

    def load_torque(self, t, w_last):
        w_ref, a_ref = interp(t, self.tW, self.vW)
        return self.J_sum * a_ref - self.prog(t) - self.man["kp"] * (w_last - w_ref)

    # ---------------------------------------------------------------- elements
    def lash_torque(self, e, d, dd):
        dl = self.dl
        k, c, p = dl.k[e], dl.c[e], dl.nl[e]
        L, S, ks = p["lash"], p["phi_stop"], p["k_stop"]
        if d > L:
            return max(0.0, k * (d - L) + ks * max(0.0, d - S) + c * dd)
        if d < -L:
            return min(0.0, k * (d + L) + ks * min(0.0, d + S) + c * dd)
        return 0.0

    def damper_torque(self, d, dd, Tf, tangent=False):
        p = self.pd
        sp, sl = interp(d, p["phi_pts"], p["T_pts"])
        S, ks = p["phi_stop"], p["k_stop"]
        T = p["sK"] * sp + ks * (max(0.0, d - S) + min(0.0, d + S)) + self.dl.c[self.ipd] * dd + Tf
        if tangent:
            return T, p["sK"] * sl + (ks if abs(d) > S else 0.0)
        return T

    def el_torques(self, d, dd, Tf):
        T = self.dl.k * d + self.dl.c * dd
        for e in self.lash_idx:
            T[e] = self.lash_torque(e, d[e], dd[e])
        if self.ipd is not None:
            T[self.ipd] = self.damper_torque(d[self.ipd], dd[self.ipd], Tf)
        return T

    def friction_rate(self, dd, Tf):
        p = self.pd
        return (p["T_fric"] * dd - np.sqrt(dd**2 + p["w_eps"]**2) * Tf) / p["phi_presl"]

    # ---------------------------------------------------------------- ODE  y = [phi, w, (T_f)]
    def rhs(self, t, y):
        self.n_rhs += 1
        dl, n = self.dl, self.dl.n
        phi, w = y[:n], y[n:2 * n]
        Tf = y[2 * n] if self.ipd is not None else 0.0
        d, dd = self.B @ phi, self.B @ w
        tau = -(self.B.T @ self.el_torques(d, dd, Tf)) - dl.c_node * w
        np.add.at(tau, self.exc, self.engine_torque(t, phi[self.ic]) / len(self.exc))
        tau[-1] += self.load_torque(t, w[-1])
        out = [w, tau / dl.J]
        if self.ipd is not None:
            out.append([self.friction_rate(dd[self.ipd], Tf)])
        return np.concatenate(out)

    def jac(self, t, y):
        dl, n, B = self.dl, self.dl.n, self.B
        phi, w = y[:n], y[n:2 * n]
        d, dd = B @ phi, B @ w
        kt, ct = dl.k.copy(), dl.c.copy()
        for e in self.lash_idx:
            T = self.lash_torque(e, d[e], dd[e])
            if T == 0.0:
                kt[e] = ct[e] = 0.0
            elif abs(d[e]) > dl.nl[e]["phi_stop"]:
                kt[e] = dl.k[e] + dl.nl[e]["k_stop"]
        nf = 1 if self.ipd is not None else 0
        Jm = np.zeros((2 * n + nf, 2 * n + nf))
        Jm[:n, n:2 * n] = np.eye(n)
        Jinv = (1.0 / dl.J)[:, None]
        if nf:
            e = self.ipd
            Tf = y[2 * n]
            _, kt[e] = self.damper_torque(d[e], dd[e], Tf, tangent=True)
            Jm[n:2 * n, 2 * n] = -B[e] / dl.J
            sa = np.sqrt(dd[e]**2 + self.pd["w_eps"]**2)
            g = (self.pd["T_fric"] - dd[e] / sa * Tf) / self.pd["phi_presl"]
            Jm[2 * n, n:2 * n] = g * B[e]
            Jm[2 * n, 2 * n] = -sa / self.pd["phi_presl"]
        Kt = B.T @ (kt[:, None] * B)
        Ct = B.T @ (ct[:, None] * B) + np.diag(dl.c_node)
        Ct[-1, -1] += self.man["kp"]
        Jm[n:2 * n, :n] = -Jinv * Kt
        Jm[n:2 * n, n:2 * n] = -Jinv * Ct
        return Jm

    def run(self, method="Radau", rtol=1e-7, atol_phi=1e-10, atol_w=1e-7, atol_T=1e-6):
        n = self.dl.n
        nf = 1 if self.ipd is not None else 0
        y0 = np.concatenate([np.zeros(n), np.full(n, self.vW[0]), np.zeros(nf)])
        t_eval = np.arange(0.0, self.man["t_end"] + 1e-12, self.man["dt_out"])
        atol = np.concatenate([np.full(n, atol_phi), np.full(n, atol_w), np.full(nf, atol_T)])
        t0 = time.perf_counter()
        sol = solve_ivp(self.rhs, (0.0, self.man["t_end"]), y0, method=method, t_eval=t_eval,
                        rtol=rtol, atol=atol, jac=self.jac)
        cpu = time.perf_counter() - t0
        if not sol.success:
            raise RuntimeError(sol.message)
        phi, w = sol.y[:n].T, sol.y[n:2 * n].T
        Tf = sol.y[2 * n] if nf else np.zeros(len(sol.t))
        d, dd = phi @ self.B.T, w @ self.B.T
        tq = np.array([self.el_torques(d[i], dd[i], Tf[i]) for i in range(len(sol.t))])
        Teng = np.array([self.engine_torque(t, p) for t, p in zip(sol.t, phi[:, self.ic])])
        return dict(t=sol.t, phi=phi, w=w, delta=d, tq=tq, Tf=Tf, Teng=Teng, cpu=cpu, nfev=sol.nfev,
                    njev=sol.njev, label="Python " + method)
