"""
run_solutions.py - countermeasure study for the crank-nose resonance (phasor model, full chain).

    python run_solutions.py      # ~1 min -> results/solutions/ (figures, summary.md)

Options, each evaluated over the analysis range with all orders (0.5..12):
  A  generator inertia scale        (node "Generator")
  B  Segment2 stiffness scale       (element "Segment2": generator shaft / crank nose)
  C  map A x B
  D  added damping at the generator shaft (viscous / friction coupling, element "Segment2")
  E  tuned torsional absorber on the generator (Den Hartog tuning on the crank-nose mode)
  F  isolating generator coupling: soft, damped Segment2 (rubber / spring coupling), generator mode far
     below the dangerous orders
Metrics: max dynamic torque (half peak-to-peak, all orders) in Segment2 within the analysis range,
the same for the driveline elements (side effects), and the crank-nose mode frequency.
"""
import os
import copy
import numpy as np
import matplotlib.pyplot as plt
import inputs
from drivetorsion import model, modal, phasor as ph, plots
from drivetorsion.model import Driveline

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "solutions")
NOSE = "Segment2"
SIDE = ["RotSD2", "Primary_Damper", "Chain"]
GEN = "Generator"


def evaluate(dl, rpm, orders, exc_cache):
    """Max half-p-p dynamic torque per element of interest in the analysis range, and the curve for NOSE."""
    key = tuple(dl.node_names)
    if key not in exc_cache:
        exc_cache[key] = ph.engine_excitation(inputs, dl, rpm, orders)
    res = ph.solve(dl, exc_cache[key])
    out = {}
    for nm in [NOSE] + SIDE:
        s = ph.synthesize(res.T[:, :, dl.el_index(nm)], orders, n_theta=720)
        out[nm] = 0.5 * (s.max(1) - s.min(1))
    return out


def nose_mode(dl):
    """The generator mode = the elastic mode with the largest kinetic-energy share in the generator
    (robust against mode veering with the 867 Hz gearbox mode)."""
    f, Phi = modal.normal_modes(dl)
    ke, _, _ = modal.energy_distribution(dl, Phi)
    g = dl.node_index(GEN)
    r = 1 + int(np.nanargmax(ke[g, 1:13]))
    return r, f[r], Phi


def with_absorber(dl, mu, r, f_r, Phi):
    """Add a tuned absorber (inertia J_a on spring k_a + damper c_a) to the generator node.
    mu = J_a / modal inertia of mode r at the generator (1/phi_gen^2 for mass-normalised Phi). Den Hartog:
    f_a = f_r/(1+mu), zeta_a = sqrt(3 mu / (8 (1+mu)^3))."""
    g = dl.node_index(GEN)
    m_eff = 1.0 / Phi[g, r] ** 2
    Ja = mu * m_eff
    wa = 2 * np.pi * f_r / (1 + mu)
    za = np.sqrt(3 * mu / (8 * (1 + mu) ** 3))
    d = copy.deepcopy(dl)
    return Driveline(d.node_names + ["Absorber"], np.append(d.J, Ja), d.el_names + ["Absorber_spring"],
                     np.append(d.a, g), np.append(d.b, d.n), np.append(d.k, wa ** 2 * Ja),
                     np.append(d.c, 2 * za * wa * Ja), np.append(d.zeta, za), np.append(d.c_node, 0.0), d.nl), \
        dict(Ja=Ja, ka=wa ** 2 * Ja, ca=2 * za * wa * Ja, fa=wa / 2 / np.pi, za=za, m_eff=m_eff)


def main():
    os.makedirs(OUT, exist_ok=True)
    dl0 = model.build(inputs)
    rpm = np.arange(inputs.PHASOR_RPM[0], inputs.PHASOR_RPM[1] + 1e-9, 25.0)
    orders = inputs.PHASOR_ORDERS
    cache = {}
    r0, f0, Phi0 = nose_mode(dl0)
    base = evaluate(dl0, rpm, orders, cache)
    b_nose = base[NOSE].max()
    L = ["# Crank-nose countermeasures (phasor model, full chain, all orders 0.5..12)", "",
         f"Baseline: crank-nose mode M{r0} = {f0:.0f} Hz; max dynamic torque (half p-p) in {NOSE} "
         f"{b_nose:.0f} Nm at {rpm[np.argmax(base[NOSE])]:.0f} rpm; "
         + ", ".join(f"{nm} {base[nm].max():.0f} Nm" for nm in SIDE) + f" (range {rpm[0]:.0f}-{rpm[-1]:.0f} rpm).", ""]
    rows = []

    def record(label, dl, extra=""):
        r, fr, _ = nose_mode(dl)
        ev = evaluate(dl, rpm, orders, cache)
        rows.append((label, fr, ev[NOSE].max(), rpm[np.argmax(ev[NOSE])], ev[NOSE][-1], *(ev[nm].max() for nm in SIDE), extra))
        return ev

    # A / B single-parameter sweeps
    sJ = np.array([0.5, 0.7, 0.85, 1.0, 1.25, 1.5])
    sk = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    curves = {}
    for s in sJ:
        d = copy.deepcopy(dl0)
        d.J[d.node_index(GEN)] *= s
        curves[("J", s)] = record(f"A generator inertia x{s:g}", d)
    for s in sk:
        d = copy.deepcopy(dl0)
        d.k[d.el_index(NOSE)] *= s
        curves[("k", s)] = record(f"B {NOSE} stiffness x{s:g}", d)
    # C map
    mJ = np.array([0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5])
    mk = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    MAP = np.zeros((len(mJ), len(mk)))
    FM = np.zeros_like(MAP)
    for i, a in enumerate(mJ):
        for j, b in enumerate(mk):
            d = copy.deepcopy(dl0)
            d.J[d.node_index(GEN)] *= a
            d.k[d.el_index(NOSE)] *= b
            MAP[i, j] = evaluate(d, rpm, orders, cache)[NOSE].max()
            FM[i, j] = nose_mode(d)[1]
    # D damping
    for zf in [2.0, 5.0, 10.0]:
        d = copy.deepcopy(dl0)
        d.c[d.el_index(NOSE)] *= zf
        curves[("c", zf)] = record(f"D {NOSE} damping x{zf:g}", d,
                                   f"c = {d.c[d.el_index(NOSE)]:.3f} Nm s/rad")
    # E tuned absorber
    absd = {}
    for mu in [0.05, 0.1, 0.2]:
        d, info = with_absorber(dl0, mu, r0, f0, Phi0)
        absd[mu] = info
        curves[("abs", mu)] = record(f"E tuned absorber mu={mu:g}", d,
                                     f"J_a {info['Ja'] * 1e3:.2f} g m^2 (x1e-3 kg m^2), f_a {info['fa']:.0f} Hz, "
                                     f"zeta_a {info['za']:.2f}, k_a {info['ka']:.3g} Nm/rad")

    # F isolating coupling
    for kf, zc in [(0.03, 0.15), (0.05, 0.15), (0.1, 0.15), (0.05, 0.3)]:
        d = copy.deepcopy(dl0)
        e = d.el_index(NOSE)
        d.k[e] *= kf
        Jg = d.J[d.node_index(GEN)]
        d.c[e] = 2 * zc * np.sqrt(d.k[e] * Jg)
        curves[("iso", (kf, zc))] = record(f"F isolating coupling k x{kf:g}, zeta {zc:g}", d,
                                          f"k {d.k[e]:.0f} Nm/rad, c {d.c[e]:.2f} Nm s/rad, generator on coupling "
                                          f"{np.sqrt(d.k[e] / Jg) / 2 / np.pi:.0f} Hz")

    # G primary-damper rate (linear, friction slipping): driveline ripple low / high rpm
    G_rows = []
    lo, hi = rpm <= 8000, rpm >= 8000
    figG, axG = plt.subplots(1, 3, figsize=(16, 4.4), sharex=True)
    for c_, sK in enumerate([0.4, 0.5, 0.6, 0.75, 1.0, 1.25]):
        d = copy.deepcopy(dl0)
        e = d.el_index("Primary_Damper")
        d.k[e] *= sK
        exc = cache.setdefault(tuple(d.node_names), ph.engine_excitation(inputs, d, rpm, orders))
        res = ph.solve(d, exc)
        f, Phi = modal.normal_modes(d)
        _, se, _ = modal.energy_distribution(d, Phi)
        fpd = f[1 + int(np.nanargmax(se[e, 1:8]))]
        amp = {}
        for j_, nm in enumerate(["Primary_Damper", "Chain", "RWD1"]):
            sy = ph.synthesize(res.T[:, :, d.el_index(nm)], orders, n_theta=720)
            amp[nm] = 0.5 * (sy.max(1) - sy.min(1))
            axG[j_].plot(rpm, amp[nm], color=plots.SERIES[c_], lw=1.6 if sK == 1.0 else 1.0,
                         label=f"{sK * dl0.k[e]:.0f} Nm/rad ({fpd:.0f} Hz)")
        G_rows.append((sK * dl0.k[e], fpd, 60 * fpd / 2, *(amp[nm][lo].max() for nm in amp), *(amp[nm][hi].max() for nm in amp)))
    for ax, nm in zip(axG, ["Primary_Damper", "Chain", "RWD1"]):
        ax.set_title(f"{nm}: dynamic torque (half p-p, all orders)", loc="left", fontsize=9.5)
        ax.set_xlabel("engine speed [rpm]")
        ax.set_ylabel("Nm")
    axG[0].legend(fontsize=7.5, title="damper rate (damper mode)", title_fontsize=7.5)
    figG.tight_layout()
    figG.savefig(os.path.join(OUT, "03_damper_rate_ripple.png"), dpi=110)
    plt.close(figG)

    # ------------------------------------------------ figures
    fig, axs = plt.subplots(3, 2, figsize=(15, 12), sharex=True)
    axs[2, 1].axis("off")
    for ax, (key, vals, lab) in zip(axs.ravel(), [("J", sJ, "generator inertia x"), ("k", sk, f"{NOSE} stiffness x"),
                                                  ("c", [2.0, 5.0, 10.0], f"{NOSE} damping x"),
                                                  ("abs", [0.05, 0.1, 0.2], "tuned absorber, mass ratio "),
                                                  ("iso", [(0.03, 0.15), (0.05, 0.15), (0.1, 0.15), (0.05, 0.3)],
                                                   "coupling k x, zeta ")]):
        ax.plot(rpm, base[NOSE], color=plots.INK, lw=2.0, label="baseline")
        for c_, v in enumerate([v for v in vals if not (key in "Jk" and v == 1.0)]):
            ax.plot(rpm, curves[(key, v)][NOSE], color=plots.SERIES[c_ % 8], lw=1.2,
                    label=f"{lab}{v[0]:g}, {v[1]:g}" if isinstance(v, tuple) else f"{lab}{v:g}")
        ax.set_ylabel(f"{NOSE} dynamic torque\n(half p-p, all orders) [Nm]")
        ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    axs[0, 0].set_title("A: generator inertia", loc="left")
    axs[0, 1].set_title(f"B: {NOSE} (generator shaft) stiffness", loc="left")
    axs[1, 0].set_title("D: added damping at the generator shaft", loc="left")
    axs[1, 1].set_title("E: tuned absorber on the generator (Den Hartog)", loc="left")
    axs[2, 0].set_title("F: isolating generator coupling (soft, damped Segment2)", loc="left")
    for ax in (axs[2, 0], axs[1, 1]):
        ax.set_xlabel("engine speed [rpm]")
        ax.tick_params(labelbottom=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "01_cranknose_options.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(MAP / b_nose * 100, cmap=plots.SEQ, vmin=0, vmax=150, aspect="auto", origin="lower")
    for (i, j), v in np.ndenumerate(MAP):
        ax.text(j, i, f"{v / b_nose * 100:.0f}%\n{FM[i, j]:.0f} Hz", ha="center", va="center", fontsize=7,
                color="white" if v / b_nose > 0.9 else plots.INK)
    ax.set_xticks(range(len(mk)))
    ax.set_xticklabels([f"x{b:g}" for b in mk])
    ax.set_yticks(range(len(mJ)))
    ax.set_yticklabels([f"x{a:g}" for a in mJ])
    ax.set_xlabel(f"{NOSE} stiffness")
    ax.set_ylabel("generator inertia")
    ax.grid(False)
    ax.set_title(f"Max {NOSE} dynamic torque in {rpm[0]:.0f}-{rpm[-1]:.0f} rpm, % of baseline ({b_nose:.0f} Nm); "
                 "generator mode frequency", loc="left", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.03).set_label("% of baseline")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "02_inertia_stiffness_map.png"), dpi=110)
    plt.close(fig)

    L += ["| option | generator mode [Hz] | max " + NOSE + " [Nm] | change | at rpm | at " + f"{rpm[-1]:.0f}" + " rpm [Nm] | "
          + " | ".join(f"max {nm} [Nm]" for nm in SIDE) + " | detail |",
          "|---|---:|---:|---:|---:|---:|" + "---:|" * len(SIDE) + "---|"]
    for lab, fr, mx, at, end, *side, extra in rows:
        L.append(f"| {lab} | {fr:.0f} | {mx:.0f} | {(mx / b_nose - 1) * 100:+.0f} % | {at:.0f} | {end:.0f} | "
                 + " | ".join(f"{v:.0f}" for v in side) + f" | {extra} |")
    L += ["", "## Map generator inertia x Segment2 stiffness (max Segment2 dynamic torque, % of baseline)", "",
          "| inertia \\ stiffness | " + " | ".join(f"x{b:g}" for b in mk) + " |", "|---|" + "---:|" * len(mk)]
    for i, a in enumerate(mJ):
        L.append(f"| x{a:g} | " + " | ".join(f"{MAP[i, j] / b_nose * 100:.0f} % ({FM[i, j]:.0f} Hz)" for j in range(len(mk))) + " |")
    L += ["", "## G: primary-damper rate vs driveline ripple (linear, friction disc slipping, full load)", "",
          "| damper rate [Nm/rad] | damper mode [Hz] | order-2 crossing [rpm] | max PD <= 8000 rpm [Nm] | max Chain <= 8000 | "
          "max RWD1 <= 8000 | max PD >= 8000 | max Chain >= 8000 | max RWD1 >= 8000 |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in G_rows:
        L.append("| " + " | ".join(f"{v:.0f}" for v in row) + " |")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
