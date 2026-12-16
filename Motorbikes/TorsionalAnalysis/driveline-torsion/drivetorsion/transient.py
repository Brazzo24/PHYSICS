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
Excitation and load: see inputs.py, section 6 (per-cylinder order phasors of crank-torsion-rootcause,
interpolated at the actual crank speed; identical in the Modelica package).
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
        self.ic = dl.locate(inp.NODES[inp.CRANK_NODE - 1][0])
        if man["ripple"]:
            from . import phasor
            tb = phasor.excitation_tables(inp, dl)
            self.cyl = np.asarray(tb["nodes"])
            self.ko, self.grid, self.Gt, self.Mt = tb["orders"], tb["grid"], tb["G"], tb["M"]
        else:
            self.cyl = np.array([dl.locate(inp.NODES[i - 1][0]) for i in inp.EXC_NODES])
            self.ko = None
        self.exc = self.cyl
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
        # clutch slip (Disc_Package) and gear change (RotSD3), only for manoeuvres that define them
        self.cl = man.get("clutch") if nlin else None
        self.ec = dl.el_index(self.cl["element"]) if self.cl else None
        self.sh = man.get("shift")
        if self.sh:
            gb = inp.GEARBOX
            self.eg = dl.el_index(gb["element"])
            self.gin, self.gout = int(np.argmax(self.B[self.eg])), int(np.argmin(self.B[self.eg]))
            self.g_gap = gb["dog_gap"]
        else:
            self.eg = None
        n = dl.n
        nf = 1 if self.ipd is not None else 0
        self.iTf = 2 * n
        self.iTc = 2 * n + nf
        self.ith = 2 * n + nf + (1 if self.cl else 0)
        self.nx = self.ith + (2 if self.sh else 0)

    # ---------------------------------------------------------------- loads
    def prog(self, t):
        T = interp(t, self.tT, self.vT)[0]
        return self.man["ef"] * T if T > 0 else T

    def cylinder_torques(self, t, phi_crank, w_crank):
        """Torque per cylinder [c]: mean share + gas ripple (scaled with load) + oscillating-mass ripple."""
        T = self.prog(t)
        out = np.full(len(self.cyl), T / len(self.cyl))
        if self.ko is None:
            return out
        rpm = w_crank * 30.0 / np.pi
        x = np.clip((rpm - self.grid[0]) / (self.grid[1] - self.grid[0]), 0, len(self.grid) - 1.000001)
        i = int(x)
        a = x - i
        G = self.Gt[:, i] * (1 - a) + self.Gt[:, i + 1] * a
        M = self.Mt[:, i] * (1 - a) + self.Mt[:, i + 1] * a
        e = np.exp(1j * self.ko * phi_crank)
        lf = max(0.0, T) / self.T_ref
        s0 = min(1.0, t / self.man.get("t_init", 0.2))
        return out + np.real((lf * G + s0 * M) @ e)

    def engine_torque(self, t, phi_crank, w_crank=None):
        w_crank = self.vW[0] if w_crank is None else w_crank
        return float(np.sum(self.cylinder_torques(t, phi_crank, w_crank)))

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

    def el_torques(self, d, dd, Tf, Tc=0.0):
        T = self.dl.k * d + self.dl.c * dd
        for e in self.lash_idx:
            T[e] = self.lash_torque(e, d[e], dd[e])
        if self.ipd is not None:
            T[self.ipd] = self.damper_torque(d[self.ipd], dd[self.ipd], Tf)
        if self.ec is not None:                  # damping on the elastic rate only (not on the slip)
            T[self.ec] = Tc + self.dl.c[self.ec] / self.dl.k[self.ec] * self.clutch_rate(dd[self.ec], Tc)
        if self.eg is not None:
            T[self.eg] = 0.0                     # gearbox torque is applied by gear_torques
        return T

    def gear_phase(self, t):
        """(e_a, e_b): old dog engagement factor (ramps out), new dog active (after free flight)."""
        sh = self.sh
        t1 = sh["t0"] + sh["t_dis"]
        ea = 1.0 if t < t1 else max(0.0, 1.0 - (t - t1) / sh["dt_dis"])
        eb = 1.0 if t >= sh["t0"] + sh["t_eng"] else 0.0
        return ea, eb

    def gear_torques(self, t, w, th):
        """Output-side torques of the old and new gear (referred), and their tangents."""
        sh, e = self.sh, self.eg
        k, c = self.dl.k[e], self.dl.c[e]
        ea, eb = self.gear_phase(t)
        ra = sh["q_old"] * w[self.gin] - w[self.gout]
        rb = sh["q_new"] * w[self.gin] - w[self.gout]
        ta = ea * (k * th[0] + c * ra)
        L = self.g_gap
        tb, kb, cb = 0.0, 0.0, 0.0
        if eb:
            if th[1] > L:
                tb = max(0.0, k * (th[1] - L) + c * rb)
            elif th[1] < -L:
                tb = min(0.0, k * (th[1] + L) + c * rb)
            if tb != 0.0:
                kb, cb = k, c
        return ta, tb, (ea * k, ea * c, kb, cb, eb)

    def clutch_cap(self, Tc):
        """Slip torque: drive side T_cap, coast side T_cap_coast (anti-hopping ramp opens the clutch)."""
        p = self.cl
        return p["T_cap"] if Tc >= 0 else p.get("T_cap_coast", p["T_cap"])

    def clutch_rate(self, dd, Tc):
        p = self.cl
        s = np.sqrt(dd**2 + p["w_eps"]**2)
        x = Tc / self.clutch_cap(Tc)
        f = np.sign(x) * abs(x)**p["n"]
        return self.dl.k[self.ec] * (dd - s * f)

    def friction_rate(self, dd, Tf):
        p = self.pd
        return (p["T_fric"] * dd - np.sqrt(dd**2 + p["w_eps"]**2) * Tf) / p["phi_presl"]

    # ---------------------------------------------------------------- ODE  y = [phi, w, (T_f)]
    def rhs(self, t, y):
        self.n_rhs += 1
        dl, n = self.dl, self.dl.n
        phi, w = y[:n], y[n:2 * n]
        Tf = y[self.iTf] if self.ipd is not None else 0.0
        Tc = y[self.iTc] if self.cl else 0.0
        d, dd = self.B @ phi, self.B @ w
        tau = -(self.B.T @ self.el_torques(d, dd, Tf, Tc)) - dl.c_node * w
        np.add.at(tau, self.cyl, self.cylinder_torques(t, phi[self.ic], w[self.ic]))
        tau[-1] += self.load_torque(t, w[-1])
        if self.sh:
            th = y[self.ith:self.ith + 2]
            ta, tb, _ = self.gear_torques(t, w, th)
            tau[self.gin] -= self.sh["q_old"] * ta + self.sh["q_new"] * tb
            tau[self.gout] += ta + tb
        out = [w, tau / dl.J]
        if self.ipd is not None:
            out.append([self.friction_rate(dd[self.ipd], Tf)])
        if self.cl:
            out.append([self.clutch_rate(dd[self.ec], Tc)])
        if self.sh:
            _, eb = self.gear_phase(t)
            out.append([self.sh["q_old"] * w[self.gin] - w[self.gout],
                        eb * (self.sh["q_new"] * w[self.gin] - w[self.gout])])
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
        Jm = np.zeros((self.nx, self.nx))
        Jm[:n, n:2 * n] = np.eye(n)
        Jinv = (1.0 / dl.J)[:, None]
        if nf:
            e = self.ipd
            i = self.iTf
            Tf = y[i]
            _, kt[e] = self.damper_torque(d[e], dd[e], Tf, tangent=True)
            Jm[n:2 * n, i] = -B[e] / dl.J
            sa = np.sqrt(dd[e]**2 + self.pd["w_eps"]**2)
            g = (self.pd["T_fric"] - dd[e] / sa * Tf) / self.pd["phi_presl"]
            Jm[i, n:2 * n] = g * B[e]
            Jm[i, i] = -sa / self.pd["phi_presl"]
        if self.cl:
            e, i, p = self.ec, self.iTc, self.cl
            Tc = y[i]
            kt[e] = 0.0
            Jm[n:2 * n, i] = -B[e] / dl.J
            sa = np.sqrt(dd[e]**2 + p["w_eps"]**2)
            cap = self.clutch_cap(Tc)
            x = Tc / cap
            f = np.sign(x) * abs(x)**p["n"]
            fp = p["n"] * abs(x)**(p["n"] - 1) / cap
            Jm[i, n:2 * n] = dl.k[e] * (1.0 - dd[e] / sa * f) * B[e]
            Jm[i, i] = -dl.k[e] * sa * fp
            ct[e] = dl.c[e] * (1.0 - dd[e] / sa * f)         # d tau / d ddelta
            Jm[n:2 * n, i] = -(1.0 - dl.c[e] * sa * fp) * B[e] / dl.J
        if self.sh:
            e, a, b, i = self.eg, self.gin, self.gout, self.ith
            kt[e] = ct[e] = 0.0
            qa, qb = self.sh["q_old"], self.sh["q_new"]
            _, _, (ka, ca, kb, cb, eb) = self.gear_torques(t, w, y[i:i + 2])
            # tau_a = ka*th_a + ca*(qa*w_a - w_b),  tau_b = kb*(th_b -+ L) + cb*(qb*w_a - w_b)
            dta = np.zeros(self.nx); dta[i] = ka; dta[n + a] += ca * qa; dta[n + b] -= ca
            dtb = np.zeros(self.nx); dtb[i + 1] = kb; dtb[n + a] += cb * qb; dtb[n + b] -= cb
            Jm[n + a] -= (qa * dta + qb * dtb) / dl.J[a]
            Jm[n + b] += (dta + dtb) / dl.J[b]
            Jm[i, n + a], Jm[i, n + b] = qa, -1.0
            Jm[i + 1, n + a], Jm[i + 1, n + b] = eb * qb, -eb
        Kt = B.T @ (kt[:, None] * B)
        Ct = B.T @ (ct[:, None] * B) + np.diag(dl.c_node)
        Ct[-1, -1] += self.man["kp"]
        Jm[n:2 * n, :n] += -Jinv * Kt
        Jm[n:2 * n, n:2 * n] += -Jinv * Ct
        return Jm

    def run(self, method="Radau", rtol=1e-7, atol_phi=1e-10, atol_w=1e-7, atol_T=1e-6):
        n = self.dl.n
        nf = 1 if self.ipd is not None else 0
        y0 = np.concatenate([np.zeros(n), np.full(n, self.vW[0]), np.zeros(self.nx - 2 * n)])
        t_end = self.man["t_end"]
        t_eval = np.arange(0.0, t_end + 1e-12, self.man["dt_out"])
        atol = np.concatenate([np.full(n, atol_phi), np.full(n, atol_w), np.full(self.nx - 2 * n, atol_T)])
        if self.sh:
            atol[self.ith:] = atol_phi
        br = [0.0, t_end]
        if self.sh:
            sh = self.sh
            br += [sh["t0"] + sh["t_dis"], sh["t0"] + sh["t_dis"] + sh["dt_dis"], sh["t0"] + sh["t_eng"]]
        br = sorted(set(b for b in br if 0.0 <= b <= t_end))
        t0 = time.perf_counter()
        ts, ys, nfev, njev = [], [], 0, 0
        for a, b in zip(br[:-1], br[1:]):
            last = b >= t_end
            te = t_eval[(t_eval >= a) & ((t_eval <= b) if last else (t_eval < b))]
            sol = solve_ivp(self.rhs, (a, b), y0, method=method, t_eval=np.append(te, b) if not last else te,
                            rtol=rtol, atol=atol, jac=self.jac)
            if not sol.success:
                raise RuntimeError(sol.message)
            k = len(te)
            ts.append(sol.t[:k]); ys.append(sol.y[:, :k])
            y0 = sol.y[:, -1]
            nfev, njev = nfev + sol.nfev, njev + sol.njev
        cpu = time.perf_counter() - t0
        sol.t, sol.y, sol.nfev, sol.njev = np.concatenate(ts), np.hstack(ys), nfev, njev
        phi, w = sol.y[:n].T, sol.y[n:2 * n].T
        Tf = sol.y[self.iTf] if nf else np.zeros(len(sol.t))
        Tc = sol.y[self.iTc] if self.cl else np.zeros(len(sol.t))
        d, dd = phi @ self.B.T, w @ self.B.T
        tq = np.array([self.el_torques(d[i], dd[i], Tf[i], Tc[i]) for i in range(len(sol.t))])
        if self.sh:
            th = sol.y[self.ith:self.ith + 2].T
            for i, t in enumerate(sol.t):
                ta, tb, _ = self.gear_torques(t, w[i], th[i])
                tq[i, self.eg] = ta + tb
            d[:, self.eg] = np.where(sol.t >= self.sh["t0"] + self.sh["t_eng"], th[:, 1], th[:, 0])
        Teng = np.array([self.engine_torque(t, p, ww) for t, p, ww in zip(sol.t, phi[:, self.ic], w[:, self.ic])])
        return dict(t=sol.t, phi=phi, w=w, delta=d, tq=tq, Tf=Tf, Teng=Teng, cpu=cpu, nfev=sol.nfev,
                    njev=sol.njev, label="Python " + method)
