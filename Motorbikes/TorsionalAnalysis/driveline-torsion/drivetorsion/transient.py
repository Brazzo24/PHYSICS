"""Time-domain simulation with nonlinear soft elements (lash + end stop), implicit solver.

Element law (identical in the Modelica package, DrivelineTorsion.TorsionElement):
    delta = phi_a - phi_b,  ddelta = w_a - w_b
    linear element:     T = k*delta + c*ddelta
    nonlinear element:  |delta| <= lash             -> T = 0
                        delta  >  lash              -> T = max(0, k*(delta-lash) + k_stop*max(0, delta-phi_stop) + c*ddelta)
                        delta  < -lash              -> T = min(0, k*(delta+lash) + k_stop*min(0, delta+phi_stop) + c*ddelta)
    (damping only in contact, clipped so that the element can only push - like MSL ElastoBacklash)
"""
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy import sparse


def smooth_step(x):
    x = np.clip(x, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * x))


class Simulator:
    def __init__(self, dl, man, exc_nodes, crank_node):
        self.dl, self.man = dl, man
        self.B = dl.incidence()
        self.Bs = sparse.csr_matrix(self.B)
        self.exc = np.asarray(exc_nodes) - 1
        self.ic = crank_node - 1
        self.nl_idx = np.array(sorted(dl.nl)) if man["nonlinear"] else np.array([], int)
        self.lin_mask = np.ones(dl.m, bool)
        self.lin_mask[self.nl_idx] = False
        self.w0 = man["rpm0"] * np.pi / 30.0
        self.n_rhs = 0

    # ---------------------------------------------------------------- loads
    def ramp_in(self, t):
        return smooth_step(t / self.man["t_init"])

    def engine_torque(self, t, phi_crank):
        m = self.man
        T = m["T0"] * self.ramp_in(t) + (m["T1"] - m["T0"]) * smooth_step((t - m["t_step"]) / m["t_ramp"])
        rip = sum(A * np.sin(k * phi_crank) for k, A in m["ripple"].items())
        return T + rip * self.ramp_in(t)

    def load_torque(self, t, w_last):
        return -(self.man["T0"] * self.ramp_in(t) + self.man["kp"] * (w_last - self.w0))

    # ---------------------------------------------------------------- elements
    def el_torque(self, e, d, dd):
        """Scalar element law (also used for plotting the characteristic)."""
        dl = self.dl
        k, c = dl.k[e], dl.c[e]
        if e not in dl.nl or not self.man["nonlinear"]:
            return k * d + c * dd
        p = dl.nl[e]
        L, S, ks = p["lash"], p["phi_stop"], p["k_stop"]
        if d > L:
            return max(0.0, k * (d - L) + ks * max(0.0, d - S) + c * dd)
        if d < -L:
            return min(0.0, k * (d + L) + ks * min(0.0, d + S) + c * dd)
        return 0.0

    def el_torques(self, d, dd):
        dl = self.dl
        T = dl.k * d + dl.c * dd
        for e in self.nl_idx:
            T[e] = self.el_torque(e, d[e], dd[e])
        return T

    def el_tangent(self, d, dd):
        """d T / d delta and d T / d ddelta per element (for the Jacobian)."""
        kt, ct = self.dl.k.copy(), self.dl.c.copy()
        for e in self.nl_idx:
            p = self.dl.nl[e]
            T = self.el_torque(e, d[e], dd[e])
            if T == 0.0:
                kt[e] = ct[e] = 0.0
            else:
                kt[e] = self.dl.k[e] + (p["k_stop"] if abs(d[e]) > p["phi_stop"] else 0.0)
        return kt, ct

    # ---------------------------------------------------------------- ODE
    def rhs(self, t, y):
        self.n_rhs += 1
        dl, n = self.dl, self.dl.n
        phi, w = y[:n], y[n:]
        d, dd = self.Bs @ phi, self.Bs @ w
        tau = -(self.Bs.T @ self.el_torques(d, dd)) - dl.c_node * w
        tau[self.exc] += self.engine_torque(t, phi[self.ic]) / len(self.exc)
        tau[-1] += self.load_torque(t, w[-1])
        return np.concatenate([w, tau / dl.J])

    def jac(self, t, y):
        dl, n = self.dl, self.dl.n
        phi, w = y[:n], y[n:]
        kt, ct = self.el_tangent(self.B @ phi, self.B @ w)
        Kt = self.B.T @ (kt[:, None] * self.B)
        Ct = self.B.T @ (ct[:, None] * self.B) + np.diag(dl.c_node)
        Ct[-1, -1] += self.man["kp"]
        Jinv = (1.0 / dl.J)[:, None]
        return np.block([[np.zeros((n, n)), np.eye(n)], [-Jinv * Kt, -Jinv * Ct]])

    def run(self, method="Radau", rtol=1e-7, atol_phi=1e-10, atol_w=1e-7):
        n = self.dl.n
        y0 = np.concatenate([np.zeros(n), np.full(n, self.w0)])
        t_eval = np.arange(0.0, self.man["t_end"] + 1e-12, self.man["dt_out"])
        atol = np.concatenate([np.full(n, atol_phi), np.full(n, atol_w)])
        t0 = time.perf_counter()
        sol = solve_ivp(self.rhs, (0.0, self.man["t_end"]), y0, method=method, t_eval=t_eval,
                        rtol=rtol, atol=atol, jac=self.jac)
        cpu = time.perf_counter() - t0
        if not sol.success:
            raise RuntimeError(sol.message)
        phi, w = sol.y[:n].T, sol.y[n:].T
        d, dd = phi @ self.B.T, w @ self.B.T
        tq = np.array([self.el_torques(d[i], dd[i]) for i in range(len(sol.t))])
        Teng = np.array([self.engine_torque(t, p) for t, p in zip(sol.t, phi[:, self.ic])])
        return dict(t=sol.t, phi=phi, w=w, delta=d, tq=tq, Teng=Teng, cpu=cpu, nfev=sol.nfev,
                    njev=sol.njev, label="Python " + method)
