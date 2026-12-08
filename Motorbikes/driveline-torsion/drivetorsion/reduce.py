"""Reduction of the torsional chain to a few concentrated inertias ("lumped" / "equivalent" systems).

The chain is cut at a set of KEPT elements (usually the soft ones: dampers, chain, tyre). Every run of
nodes between two kept elements becomes one concentrated inertia ("group"); the kept elements become
the connections between the groups. Four ways to choose the group inertias J_g and connection rates k_c:

  "rigid"     J_g = sum J_i                      k_c = k of the kept element
              groups assumed rigid; ignores the compliance inside the groups.
  "centroid"  J_g = sum J_i, placed at the inertia-weighted centroid of the group in the compliance
              coordinate s (s_{i+1} = s_i + 1/k_i);   1/k_c = s_centroid(g+1) - s_centroid(g)
              classic engine-design equivalent system: keeps the total compliance between the groups.
  "modal"     energy- and momentum-consistent for ONE target mode r of the full chain:
              J_g = (sum J_i phi_i)^2 / sum J_i phi_i^2,   phi_g = sum J_i phi_i^2 / sum J_i phi_i
              k_c = w_r^2 * (sum of J_i phi_i upstream of the cut) / (phi_g - phi_g+1)    (Holzer torque)
              -> the reduced system has mode r EXACTLY (frequency, group kinetic and strain energy).
  "fitted"    J_g = sum J_i; k_c fitted (least squares, log scale) so that the reduced system's N-1
              frequencies equal the full-chain modes dominated by the kept elements.

Nonlinear kept elements (primary damper, lash elements) keep their law. When k_c differs from the
element's own rate, the difference is treated as an extra linear compliance in series,
C_extra = 1/k_c - 1/k_el, and the characteristic is transformed exactly for a piecewise-linear law:
twist breakpoints move by C_extra * T, stage rates become 1/(1/k + C_extra). The element's own twist is
recovered as delta_el = delta_c - C_extra * T. Friction and viscous damping stay on the connection
(approximation, exact for C_extra = 0, i.e. "rigid").
"""
import numpy as np
from scipy.optimize import least_squares
from .model import Driveline
from . import modal

METHODS = ("rigid", "centroid", "modal", "fitted")


# ----------------------------------------------------------------------------------------- helpers
def _cut_indices(dl, cuts):
    idx = sorted(dl.el_index(c) for c in cuts)
    for e in idx:
        if dl.b[e] != dl.a[e] + 1:
            raise ValueError("chain expected")
    return idx


def groups_of(dl, cuts):
    """List of node-index lists, one per group, in chain order."""
    idx = _cut_indices(dl, cuts)
    bounds = [0] + [dl.b[e] for e in idx] + [dl.n]
    return [list(range(bounds[g], bounds[g + 1])) for g in range(len(bounds) - 1)], idx


def compliance_coordinate(dl):
    s = np.zeros(dl.n)
    for e in range(dl.m):                       # chain: element e connects e -> e+1
        s[dl.b[e]] = s[dl.a[e]] + 1.0 / dl.k[e]
    return s


def dominant_modes(dl, cuts, f=None, Phi=None):
    """For each kept element: the full-chain mode with the largest strain-energy share in it."""
    if f is None:
        f, Phi = modal.normal_modes(dl)
    _, se, _ = modal.energy_distribution(dl, Phi)
    out, used = [], set()
    for e in _cut_indices(dl, cuts):
        order = np.argsort(-np.nan_to_num(se[e, 1:])) + 1
        r = next(int(x) for x in order if int(x) not in used)
        used.add(r)
        out.append(r)
    return out


def suggest_cuts(dl, f_max, min_share=0.3):
    """Design helper: elements that carry most strain energy in the modes below f_max.
    Returns [(element, mode, f, SE share)], one per mode (if the share >= min_share)."""
    f, Phi = modal.normal_modes(dl)
    _, se, _ = modal.energy_distribution(dl, Phi)
    out = []
    for r in range(1, dl.n):
        if f[r] > f_max:
            break
        e = int(np.nanargmax(se[:, r]))
        if se[e, r] >= min_share and dl.el_names[e] not in [o[0] for o in out]:
            out.append((dl.el_names[e], r, f[r], se[e, r]))
    return out


# ----------------------------------------------------------------------------------------- nonlinear laws
def series_pd(pd, C):
    """Primary-damper law with an extra series compliance C (see module doc)."""
    if C == 0:
        return dict(pd)
    q = dict(pd)
    sK = pd["sK"]
    T = sK * np.asarray(pd["T_pts"], float)
    q["phi_pts"] = np.asarray(pd["phi_pts"], float) + C * T
    k2 = sK * (pd["T_pts"][-1] - pd["T_pts"][-2]) / (pd["phi_pts"][-1] - pd["phi_pts"][-2])
    S = pd["phi_stop"]
    T_s = np.interp(S, pd["phi_pts"], T) if S <= pd["phi_pts"][-1] else T[-1] + k2 * (S - pd["phi_pts"][-1])
    q["phi_stop"] = S + C * T_s
    k2e = 1.0 / (1.0 / k2 + C)
    q["k_stop"] = 0.0
    q["stop_note"] = ""
    if pd["k_stop"] > 0:
        cs = 1.0 / (k2 + pd["k_stop"]) + C
        if cs > 0:
            q["k_stop"] = 1.0 / cs - k2e
        else:                                   # stop stiffer than 1/|C|: series formula breaks down
            q["k_stop"] = pd["k_stop"]
            q["stop_note"] = "bump-stop rate kept unchanged (negative series compliance)"
    q["C_extra"] = C
    return q


def series_lash(p, k, C):
    q = dict(p)
    T_s = k * (p["phi_stop"] - p["lash"])
    q["phi_stop"] = p["phi_stop"] + C * T_s
    ke = 1.0 / (1.0 / k + C)
    cs = 1.0 / (k + p["k_stop"]) + C
    q["k_stop"] = (1.0 / cs - ke if cs > 0 else p["k_stop"]) if p["k_stop"] > 0 else 0.0
    return q, ke


# ----------------------------------------------------------------------------------------- reduction
def reduce(dl, cuts, method, target_mode=None, pd=None):
    """Return (reduced Driveline, info). dl: full chain; cuts: names of the kept elements.
    target_mode: full-chain mode index for method "modal" (default: mode dominated by the first cut).
    pd: primary-damper dict (inputs.PRIMARY_DAMPER) -> info["pd"] is the transformed law."""
    if method not in METHODS:
        raise ValueError(method)
    G, idx = groups_of(dl, cuts)
    N = len(G)
    f, Phi = modal.normal_modes(dl)
    J = np.array([dl.J[g].sum() for g in G])
    info = dict(method=method, cuts=[dl.el_names[e] for e in idx], groups=G, warnings=[])
    if method == "rigid":
        kc = dl.k[idx].copy()
    elif method == "centroid":
        s = compliance_coordinate(dl)
        sc = np.array([np.sum(dl.J[g] * s[g]) / dl.J[g].sum() for g in G])
        kc = 1.0 / np.diff(sc)
        info["centroid_s"] = sc
    elif method == "modal":
        r = target_mode if target_mode is not None else dominant_modes(dl, cuts, f, Phi)[0]
        ph = Phi[:, r]
        p1 = np.array([np.sum(dl.J[g] * ph[g]) for g in G])         # momentum
        p2 = np.array([np.sum(dl.J[g] * ph[g] ** 2) for g in G])    # 2 x kinetic energy
        bad = np.abs(p1) < 1e-6 * np.abs(p1).max()
        if bad.any():
            info["warnings"].append("groups with ~zero net momentum in the target mode: "
                                    + ", ".join(str(i) for i in np.where(bad)[0]) + " -> sum J used")
        J = np.where(bad, J, p1 ** 2 / np.where(bad, 1, p2))
        phg = np.where(bad, 0.0, p2 / np.where(bad, 1, p1))
        w2 = (2 * np.pi * f[r]) ** 2
        kc = np.array([w2 * p1[:c + 1].sum() / (phg[c] - phg[c + 1]) for c in range(N - 1)])
        if np.any(kc <= 0):
            info["warnings"].append("non-positive connection rate (group amplitudes do not straddle the "
                                    "cut in this mode) -> replaced by the element rate")
            kc = np.where(kc > 0, kc, dl.k[idx])
        info["target_mode"] = r
        info["target_f"] = f[r]
        info["shape"] = np.concatenate([ph[g] / (phg[i] if phg[i] != 0 else 1.0) for i, g in enumerate(G)])
        info["ke_captured"] = float(np.sum(J * phg ** 2) / np.sum(dl.J * ph ** 2))
    else:  # fitted
        targets = sorted(dominant_modes(dl, cuts, f, Phi))
        ft = f[targets]
        s = compliance_coordinate(dl)
        sc = np.array([np.sum(dl.J[g] * s[g]) / dl.J[g].sum() for g in G])
        x0 = np.log(1.0 / np.diff(sc))

        def res(x):
            fr, _ = modal.normal_modes(_chain(dl, G, idx, J, np.exp(x), None))
            return np.log(fr[1:] / ft)
        sol = least_squares(res, x0, xtol=1e-12, ftol=1e-12)
        kc = np.exp(sol.x)
        info["target_modes"] = targets
        info["fit_residual_pct"] = float(np.max(np.abs(np.exp(sol.fun) - 1)) * 100)
    dr = _chain(dl, G, idx, J, kc, pd)
    info["J"], info["k"] = J, kc
    info["transient_ok"], info["transient_note"] = True, ""
    if pd is not None and pd["element"] in dr.el_names:
        q = series_pd(pd, dr.C_extra[dr.el_index(pd["element"])])
        info["pd"] = q
        if q.get("stop_note"):
            info["warnings"].append(q["stop_note"])
        if np.any(np.diff(q["phi_pts"]) <= 0) or q["phi_stop"] <= 0 or q["k_stop"] < 0:
            info["transient_ok"] = False
            info["transient_note"] = (f"{pd['element']}: k_c = {kc[dr.el_index(pd['element'])]:.0f} Nm/rad is so far above "
                                      f"the element rate that its law cannot be transferred (negative series compliance)")
    for c, p in dr.nl.items():
        if p["phi_stop"] <= p["lash"] or p["k_stop"] < 0:
            info["transient_ok"] = False
            info["transient_note"] += f" {dr.el_names[c]}: law cannot be transferred."
    return dr, info


def _chain(dl, G, idx, J, kc, pd):
    """Build the reduced Driveline: groups -> nodes, kept elements -> connections (rate kc)."""
    names = [f"G{g + 1}[{dl.node_names[grp[0]]}..{dl.node_names[grp[-1]]}]" if len(grp) > 1
             else f"G{g + 1}[{dl.node_names[grp[0]]}]" for g, grp in enumerate(G)]
    C = 1.0 / kc - 1.0 / dl.k[idx]
    nl, kk = {}, kc.copy()
    for c, e in enumerate(idx):
        if e in dl.nl:                          # lash element: transform law, linear rate in contact
            nl[c], kk[c] = series_lash(dl.nl[e], dl.k[e], C[c])
    cn = np.array([dl.c_node[g].sum() for g in G])
    return Driveline([n for n in names], np.asarray(J, float), [dl.el_names[e] for e in idx],
                     np.arange(len(idx)), np.arange(1, len(idx) + 1), kk, dl.c[idx].copy(), dl.zeta[idx].copy(),
                     cn, nl, groups=[[dl.node_names[i] for i in grp] for grp in G], C_extra=C)


# ----------------------------------------------------------------------------------------- verification
def project(dl, G, Phi):
    """Full-chain mode shapes projected on the groups (momentum-weighted mean per group)."""
    return np.array([[np.sum(dl.J[g] * Phi[g, r]) / dl.J[g].sum() for r in range(Phi.shape[1])] for g in G])


def expand(dl, G, a, shape=None):
    """Reduced mode a (per group) -> full-chain shape. Groups move rigidly, or (method "modal") with the
    target mode's shape inside each group (shape = phi_i / phi_g)."""
    x = np.zeros(dl.n)
    for g, grp in enumerate(G):
        x[grp] = a[g] * (1.0 if shape is None else shape[grp])
    return x


def verify_modal(dl, dr, info):
    """Pair reduced and full modes one-to-one (Hungarian assignment on the mass-weighted MAC between the
    rigidly expanded reduced mode and the full mode). Returns rows:
    (reduced mode, f_red, full mode, f_full, error %, MAC, KE share of the full mode in rigid group motion)."""
    from scipy.optimize import linear_sum_assignment
    f, Phi = modal.normal_modes(dl)
    fr, Pr = modal.normal_modes(dr)
    G = info["groups"]
    P = project(dl, G, Phi)
    Jg = np.array([dl.J[g].sum() for g in G])
    MAC = np.zeros((dr.n - 1, dl.n - 1))
    for q in range(1, dr.n):
        x = expand(dl, G, Pr[:, q], info.get("shape"))
        for r in range(1, dl.n):
            y = Phi[:, r]
            MAC[q - 1, r - 1] = np.sum(dl.J * x * y) ** 2 / (np.sum(dl.J * x * x) * np.sum(dl.J * y * y))
    qi, ri = linear_sum_assignment(-MAC)
    rows = []
    for q, r in zip(qi + 1, ri + 1):
        ke_rigid = np.sum(Jg * P[:, r] ** 2) / np.sum(dl.J * Phi[:, r] ** 2)
        rows.append((q, fr[q], r, f[r], (fr[q] / f[r] - 1) * 100, MAC[q - 1, r - 1], ke_rigid))
    return rows


def excitation(dr, inp):
    F = np.zeros(dr.n)
    for i in inp.EXC_NODES:
        F[dr.locate(inp.NODES[i - 1][0])] += 1.0 / len(inp.EXC_NODES)
    return F
