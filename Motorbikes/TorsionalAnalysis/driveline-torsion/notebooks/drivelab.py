"""
drivelab.py - small lumped torsional chains for the explanation notebooks.

Same element laws as the full driveline model (drivetorsion/transient.py, Modelica library):
    spring          T = k*delta + c*ddelta
    damper          spring + bump stop + friction disc in parallel (friction as a smoothed elasto-plastic state)
    clutch          disc package k in series with a friction interface that slips at Tc
    dog             contact with free play +-gap, active from t_on, optional speed ratio on the input side

Every result carries an energy account: kinetic + stored + dissipated = initial + work of external
torques + work of prescribed-speed nodes. It closes to the integration accuracy - use it to check hand
calculations that are based on energy.

    ch = Chain()
    e  = ch.inertia("engine", 0.0133, w0=1600)
    b  = ch.inertia("basket", 0.001, w0=1600)
    ch.damper("PD", e, b, k=4412, Tf=30)
    ch.torque(e, lambda t: 120.0)
    r  = ch.simulate(0.1)
    r.delta("PD"), r.tau("PD"), r.w("engine"), r.energy
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import solve_ivp

RPM = 30.0 / np.pi          # rad/s -> rpm


def smooth_friction_rate(v, T, k_el, T_max, n=4.0, w_eps=1e-3):
    """Elasto-plastic friction state: stiff (k_el) while |T| < T_max, slides at T = T_max*sign(v).
    dT/dt = k_el * (v - sqrt(v^2 + w_eps^2) * sign(T) * |T/T_max|^n)"""
    x = T / T_max
    return k_el * (v - np.sqrt(v * v + w_eps * w_eps) * np.sign(x) * abs(x) ** n)


@dataclass
class Node:
    name: str
    J: float = 0.0                      # 0 -> prescribed speed (ground)
    w0: float = 0.0
    w_fun: object = None                # prescribed speed w(t) for ground nodes


@dataclass
class Element:
    name: str
    kind: str
    a: int
    b: int
    p: dict = field(default_factory=dict)
    istate: int = -1                    # index of the internal state


class Result:
    def __init__(self, chain, t, phi, w, tau, delta, xs, energy):
        self.chain, self.t, self.phi_all, self.w_all = chain, t, phi, w
        self._tau, self._delta, self.xs, self.energy = tau, delta, xs, energy

    def _n(self, name):
        return [n.name for n in self.chain.nodes].index(name)

    def _e(self, name):
        return [e.name for e in self.chain.elements].index(name)

    def w(self, node):
        return self.w_all[:, self._n(node)]

    def rpm(self, node):
        return self.w(node) * RPM

    def phi(self, node):
        return self.phi_all[:, self._n(node)]

    def tau(self, el):
        return self._tau[:, self._e(el)]

    def delta(self, el):
        return self._delta[:, self._e(el)]

    def deg(self, el):
        return np.degrees(self.delta(el))

    def state(self, el):
        e = self.chain.elements[self._e(el)]
        return self.xs[:, e.istate]


class Chain:
    def __init__(self):
        self.nodes, self.elements, self.loads, self.breaks = [], [], [], []

    # ---------------------------------------------------------------- building
    def inertia(self, name, J, w0=0.0):
        self.nodes.append(Node(name, J, w0))
        return name

    def ground(self, name, w=0.0):
        """Node with prescribed speed: w is a number [rad/s] or a function w(t)."""
        f = w if callable(w) else (lambda t, w=w: w)
        self.nodes.append(Node(name, 0.0, f(0.0), f))
        return name

    def _add(self, name, kind, a, b, **p):
        names = [n.name for n in self.nodes]
        self.elements.append(Element(name, kind, names.index(a), names.index(b), p))
        return name

    def spring(self, name, a, b, k, c=0.0):
        return self._add(name, "spring", a, b, k=k, c=c)

    def damper(self, name, a, b, k, Tf=0.0, c=0.0, phi_stop=None, k_stop=1e5, phi_presl=np.radians(0.05),
               w_eps=1e-3, n=4.0, k_coast=None):
        """Primary damper: spring k + friction disc Tf in parallel (+ bump stop at +-phi_stop).
        k_coast: rate for negative twist (asymmetric, bilinear spring); default = k."""
        return self._add(name, "damper", a, b, k=k, Tf=Tf, c=c, phi_stop=phi_stop, k_stop=k_stop,
                         phi_presl=phi_presl, w_eps=w_eps, n=n, k_coast=k if k_coast is None else k_coast)

    def clutch(self, name, a, b, Tc, k=1.1e5, c=0.0, w_eps=1e-3, n=4.0, Tc_coast=None):
        """Clutch: disc package k in series with friction that slips at Tc (c damps the elastic part only).
        Tc_coast: slip torque for negative torque (anti-hopping clutch); default = Tc."""
        return self._add(name, "clutch", a, b, Tc=Tc, k=k, c=c, w_eps=w_eps, n=n,
                         Tc_coast=Tc if Tc_coast is None else Tc_coast)

    def dog(self, name, a, b, k, c=0.0, gap=0.0, t_on=0.0, ratio=1.0):
        """Dog / gear contact: free play +-gap, active from t_on. Relative angle th, d(th)/dt = ratio*w_a - w_b
        after t_on (th = 0 at t_on). Torque on a is -ratio*T, on b +T."""
        self.breaks.append(t_on)
        return self._add(name, "dog", a, b, k=k, c=c, gap=gap, t_on=t_on, ratio=ratio)

    def torque(self, node, f, breaks=()):
        """External torque f(t) [Nm] on a node (positive = accelerating)."""
        names = [n.name for n in self.nodes]
        g = f if callable(f) else (lambda t, f=f: f)
        self.loads.append((names.index(node), g))
        self.breaks += list(breaks)

    # ---------------------------------------------------------------- equations
    def _setup(self):
        self.nn = len(self.nodes)
        self.idyn = [i for i, n in enumerate(self.nodes) if n.J > 0]
        self.igr = [i for i, n in enumerate(self.nodes) if n.J == 0]
        self.J = np.array([self.nodes[i].J for i in self.idyn])
        ns = self.nn + len(self.idyn)
        for e in self.elements:
            if e.kind in ("damper", "clutch", "dog"):
                e.istate = ns - (self.nn + len(self.idyn))
                ns += 1
        self.nint = ns - (self.nn + len(self.idyn))      # internal states
        self.iwork = ns                                  # work integrals: one per element + external work
        self.nx = ns + len(self.elements) + 1

    def _speeds(self, t, y):
        w = np.zeros(self.nn)
        w[self.idyn] = y[self.nn:self.nn + len(self.idyn)]
        for i in self.igr:
            w[i] = self.nodes[i].w_fun(t)
        return w

    def _element(self, e, t, phi, w, x):
        """(torque, ga, delta, internal-state rate). Torque on node a = -ga*T, on node b = +T."""
        p = e.p
        if e.kind == "dog":
            th = x[e.istate]
            on = t >= p["t_on"]
            v = p["ratio"] * w[e.a] - w[e.b]
            T = 0.0
            if on and th > p["gap"]:
                T = max(0.0, p["k"] * (th - p["gap"]) + p["c"] * v)
            elif on and th < -p["gap"]:
                T = min(0.0, p["k"] * (th + p["gap"]) + p["c"] * v)
            return T, p["ratio"], th, (v if on else 0.0)
        d, v = phi[e.a] - phi[e.b], w[e.a] - w[e.b]
        if e.kind == "spring":
            return p["k"] * d + p["c"] * v, 1.0, d, None
        if e.kind == "damper":
            Tf = x[e.istate]
            T = (p["k"] if d >= 0 else p["k_coast"]) * d + p["c"] * v + Tf
            if p["phi_stop"] is not None:
                T += p["k_stop"] * (max(0.0, d - p["phi_stop"]) + min(0.0, d + p["phi_stop"]))
            rate = smooth_friction_rate(v, Tf, p["Tf"] / p["phi_presl"], p["Tf"], p["n"], p["w_eps"]) \
                if p["Tf"] > 0 else 0.0
            return T, 1.0, d, rate
        if e.kind == "clutch":
            Tc = x[e.istate]
            rate = smooth_friction_rate(v, Tc, p["k"], p["Tc"] if Tc >= 0 else p["Tc_coast"], p["n"], p["w_eps"])
            return Tc + p["c"] / p["k"] * rate, 1.0, d, rate
        raise ValueError(e.kind)

    def _rhs(self, t, y):
        phi = y[:self.nn]
        w = self._speeds(t, y)
        x = y[self.nn + len(self.idyn):self.iwork]
        tq = np.zeros(self.nn)
        dx = np.zeros(len(x))
        pw = np.zeros(len(self.elements) + 1)
        for j, e in enumerate(self.elements):
            T, ga, _, r = self._element(e, t, phi, w, x)
            tq[e.a] -= ga * T
            tq[e.b] += T
            pw[j] = T * (ga * w[e.a] - w[e.b])            # power into the element
            if r is not None:
                dx[e.istate] = r
        for i in self.igr:                               # ground supplies -(element torques on it)
            pw[-1] += -tq[i] * w[i]
        for i, f in self.loads:
            ft = f(t)
            tq[i] += ft
            pw[-1] += ft * w[i]
        return np.concatenate([w, tq[self.idyn] / self.J, dx, pw])

    # ---------------------------------------------------------------- simulation
    def simulate(self, t_end, dt=2e-5, rtol=1e-8, atol=1e-10, method="LSODA", x0=None, phi0=None):
        """Integrate from 0 to t_end; output every dt. Splits the integration at all break times."""
        self._setup()
        y0 = np.zeros(self.nx)
        if phi0 is not None:
            for name, v in phi0.items():
                y0[[n.name for n in self.nodes].index(name)] = v
        y0[self.nn:self.nn + len(self.idyn)] = [self.nodes[i].w0 for i in self.idyn]
        if x0 is not None:
            for name, v in x0.items():
                e = self.elements[[el.name for el in self.elements].index(name)]
                y0[self.nn + len(self.idyn) + e.istate] = v
        t_out = np.arange(0.0, t_end + 0.5 * dt, dt)
        br = sorted(set([0.0, t_end] + [b for b in self.breaks if 0.0 < b < t_end]))
        ts, ys = [], []
        for a, b in zip(br[:-1], br[1:]):
            last = b >= t_end
            te = t_out[(t_out >= a) & ((t_out <= b) if last else (t_out < b))]
            sol = solve_ivp(self._rhs, (a, b), y0, method=method, t_eval=np.append(te, b) if not last else te,
                            rtol=rtol, atol=atol, max_step=dt * 5)
            if not sol.success:
                raise RuntimeError(sol.message)
            ts.append(sol.t[:len(te)])
            ys.append(sol.y[:, :len(te)])
            y0 = sol.y[:, -1]
        t, Y = np.concatenate(ts), np.hstack(ys)
        return self._result(t, Y)

    def _result(self, t, Y):
        nt, ne = len(t), len(self.elements)
        phi = Y[:self.nn].T
        w = np.array([self._speeds(t[i], Y[:, i]) for i in range(nt)])
        xs = Y[self.nn + len(self.idyn):self.iwork].T
        self._W = Y[self.iwork:].T
        tau, delta, rates = np.zeros((nt, ne)), np.zeros((nt, ne)), np.zeros((nt, ne))
        tq_nodes = np.zeros((nt, self.nn))
        for i in range(nt):
            for j, e in enumerate(self.elements):
                T, ga, d, r = self._element(e, t[i], phi[i], w[i], xs[i] if xs.size else [])
                tau[i, j], delta[i, j] = T, d
                rates[i, j] = r if r is not None else 0.0
                tq_nodes[i, e.a] -= ga * T
                tq_nodes[i, e.b] += T
        energy = self._energy(t, phi, w, xs, tau, delta, tq_nodes)
        return Result(self, t, phi, w, tau, delta, xs, energy)

    def _energy(self, t, phi, w, xs, tau, delta, tq_nodes):
        """Energy account. stored: springs incl. the elastic part of friction elements;
        dissipated per element = work done on it - change of its stored energy."""
        E = {}
        E["kinetic"] = 0.5 * (w[:, self.idyn] ** 2) @ self.J
        stored_tot = np.zeros(len(t))
        diss_tot = np.zeros(len(t))
        for j, e in enumerate(self.elements):
            p, d = e.p, delta[:, j]
            if e.kind == "spring":
                s = 0.5 * p["k"] * d ** 2
            elif e.kind == "damper":
                s = 0.5 * np.where(d >= 0, p["k"], p["k_coast"]) * d ** 2
                if p["phi_stop"] is not None:
                    ex = np.maximum(0, d - p["phi_stop"]) + np.minimum(0, d + p["phi_stop"])
                    s = s + 0.5 * p["k_stop"] * ex ** 2
                if p["Tf"] > 0:
                    s = s + 0.5 * xs[:, e.istate] ** 2 / (p["Tf"] / p["phi_presl"])
            elif e.kind == "clutch":
                s = 0.5 * xs[:, e.istate] ** 2 / p["k"]
            else:  # dog
                ex = np.maximum(0, d - p["gap"]) + np.minimum(0, d + p["gap"])
                s = np.where(t >= p["t_on"], 0.5 * p["k"] * ex ** 2, 0.0)
            work = self._W[:, j] - self._W[0, j]          # integrated in the ODE (exact to solver accuracy)
            dis = work - (s - s[0])
            E[f"stored {e.name}"], E[f"dissipated {e.name}"] = s, dis
            stored_tot += s
            diss_tot += dis
        E["work in"] = self._W[:, -1] - self._W[0, -1]
        E["stored"], E["dissipated"] = stored_tot, diss_tot
        E["balance error"] = (E["kinetic"] + stored_tot + diss_tot) - (E["kinetic"][0] + stored_tot[0] + E["work in"])
        return E


# ---------------------------------------------------------------------------------- plot helpers
def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.figsize": (9, 4), "axes.grid": True, "grid.alpha": 0.3, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 9})


def values_from_full_model():
    """Lumped values from the real chain (inputs.py), so the notebooks use the same numbers as the full model.
    All values are CRANK-REFERRED, like the model (n_PD = damper speed / crank speed converts back:
    angle at the damper = angle x n_PD, torque at the damper = torque / n_PD).
    Engine side = all inertias up to the primary gear; basket = Clutch_PD; input = ClutchPackage + PrimaryShaft."""
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))
    import inputs
    from drivetorsion import model
    dl = model.build_transient(inputs)
    J = dict(zip(dl.node_names, dl.J))
    k = dict(zip(dl.el_names, dl.k))
    names = dl.node_names
    J_E = sum(J[n] for n in names[:names.index("Primary_Gear") + 1])
    pd = inputs.PRIMARY_DAMPER
    return dict(
        J_E=J_E, J_B=J["Clutch_PD"], J_I=J["ClutchPackage"] + J["PrimaryShaft"],
        J_O=J["SecondaryShaft"] + J["Sprock_HUB"],
        k_PD=k["Primary_Damper"], c_PD=dict(zip(dl.el_names, dl.c))["Primary_Damper"],
        k_PD_coast=pd["T_pts"][0] / pd["phi_pts"][0], n_PD=pd.get("ratio", 1.0),
        T_fric=pd["T_fric"], phi_stop=pd["phi_stop"], k_disc=k["Disc_Package"], k_dog=k["RotSD3"],
        T_cap=inputs.CLUTCH["T_cap"], T_max=inputs.ENGINE["T_max"], T_coast=inputs.ENGINE["T_coast"],
        q_step=inputs.GEARBOX["ratios"][5] / inputs.GEARBOX["ratios"][4],
        primary_ratio=inputs.PRIMARY_RATIO, ratios=inputs.GEARBOX["ratios"])
