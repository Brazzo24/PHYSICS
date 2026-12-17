"""
run_phasor.py - phasor (order-domain) analysis of the driveline with the engine excitation of
crank-torsion-rootcause (same engine).

    python run_phasor.py        # ~1 min (+ ~1 min time-domain check, cached) -> results/phasor/

Linear model (stage-1 damper rate, no friction disc, no lash). See PHASOR section in GUIDE.md.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import inputs
from drivetorsion import model, modal, transient, phasor as ph, plots

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "phasor")
N_MODES_MAP = 10            # modes shown in the phase-star map
N_ORD_TRACK = 6             # orders shown per element in the order tracking
EL_NOSE = "Segment2"        # crank-nose section (generator side)


def amp_total(res, Tm, e):
    """Half peak-to-peak of the synthesized element torque (all orders) and its max over the cycle."""
    s = ph.synthesize(res.T[:, :, e], res.orders)
    return 0.5 * (s.max(1) - s.min(1)), Tm[:, e] + s.max(1)


# ------------------------------------------------------------------------------- verification
def verify_time_domain(rpms=(6000.0, 10000.0)):
    """Linear transient at constant full-load speed with the transient model's per-cylinder excitation
    (orders <= TRANSIENT_MAX_ORDER), FFT over whole cycles referenced to the actual crank angle, vs the
    phasor solution of the same excitation."""
    dl = model.build_transient(inputs)
    ic = dl.locate(inputs.NODES[inputs.CRANK_NODE - 1][0])
    orders = np.arange(0.5, inputs.TRANSIENT_MAX_ORDER + 1e-9, 0.5)
    rows, cpu = [], 0.0
    for rpm in rpms:
        path = os.path.join(OUT, f"verify_td_{rpm:.0f}.npz")
        if os.path.exists(path):
            d = dict(np.load(path))
        else:
            man = dict(name="Steady", ef=1.0, t_end=1.6, dt_out=5e-5, kp=100.0, ripple=True, nonlinear=False,
                       rpm_pts=[(0.0, rpm), (100.0, rpm)],
                       T_pts=[(0, 0), (0.2, inputs.ENGINE["T_max"]), (100, inputs.ENGINE["T_max"])])
            r = transient.Simulator(dl, man, inputs).run()
            d = dict(t=r["t"], phi_c=r["phi"][:, ic], tq=r["tq"], cpu=r["cpu"])
            np.savez(path, **d)
        cpu = max(cpu, float(d["cpu"]))
        Tcyc = 120.0 / rpm
        n_cyc = int(0.4 / Tcyc)
        m = d["t"] >= d["t"][-1] - n_cyc * Tcyc
        th = d["phi_c"][m]
        exc = ph.engine_excitation(inputs, dl, np.array([rpm]), orders)
        res = ph.solve(dl, exc)
        for nm in inputs.PHASOR_ELEMENTS:
            if nm not in dl.el_names:
                continue
            e = dl.el_index(nm)
            x = d["tq"][m, e] - d["tq"][m, e].mean()
            for j, k in enumerate(orders):
                c_td = 2 * np.mean(x * np.exp(-1j * k * th))
                c_ph = res.T[0, j, e]
                rows.append((rpm, nm, k, abs(c_ph), abs(c_td), np.rad2deg(np.angle(c_td / c_ph)) if abs(c_ph) > 0 else 0))
    return rows, cpu


# ------------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    dl = model.build(inputs)
    f, Phi = modal.normal_modes(dl)
    rpm = np.arange(inputs.PHASOR_RPM[0], inputs.PHASOR_RPM[1] + 1e-9, inputs.PHASOR_RPM[2])
    orders = inputs.PHASOR_ORDERS
    exc = ph.engine_excitation(inputs, dl, rpm, orders)
    res = ph.solve(dl, exc)
    Tm = ph.mean_element_torque(dl, exc)
    q = ph.modal_coordinates(dl, f, Phi, res)
    eta = ph.phase_star_efficiency(Phi, exc.nodes, exc.fire_deg, orders)
    op = (rpm >= inputs.RPM_OPERATING[0]) & (rpm <= inputs.RPM_OPERATING[1])
    L = ["# Phasor (order-domain) analysis", "",
         f"Engine excitation: crank-torsion-rootcause (firing '{inputs.FIRING}', fire angles "
         + ", ".join(f"{n} {a:.0f} deg" for n, a in zip(exc.names, exc.fire_deg))
         + f"), cylinders on nodes " + ", ".join(f"{n}->{dl.node_names[i]}" for n, i in zip(exc.names, exc.nodes))
         + f". Orders {orders[0]:g}..{orders[-1]:g}, {rpm[0]:.0f}..{rpm[-1]:.0f} rpm. Linear model "
         "(stage-1 damper rate, no friction disc, no lash). Operating range "
         f"{inputs.RPM_OPERATING[0]:.0f}..{inputs.RPM_OPERATING[1]:.0f} rpm.", ""]

    # ---------------- verification
    M_, K_, C_ = dl.matrices()
    pin, pdis = res.P_in.sum(-1), res.P_diss.sum(-1)
    F1 = modal.excitation_vector(dl, inputs.EXC_NODES)
    fr = np.array([27.0, 102.0, 355.0, 771.0, 1301.0])
    _, tq_frf = modal.frf(dl, fr, F1)
    e1 = ph.EngineExcitation(np.array([6000.0]), fr / 100.0, ["u"], np.array([0]), np.zeros(1),
                             np.zeros((1, 1, len(fr))), np.zeros((1, 1)), np.zeros(1))
    r1 = ph.solve(dl, e1, np.broadcast_to(F1, (1, len(fr), dl.n)).copy())
    X_modal = q @ Phi.T
    td, cpu_td = verify_time_domain()

    def _err(thr, rpm_=None):
        sel = [r for r in td if r[3] > thr * max(x[3] for x in td if x[1] == r[1] and x[0] == r[0])
               and (rpm_ is None or r[0] == rpm_)]
        return (max(abs(r[4] / r[3] - 1) for r in sel) * 100, max(abs((r[5] + 180) % 360 - 180) for r in sel))
    err_amp, err_ph = _err(0.25)
    err_small, _ = _err(0.10)
    ci = {}
    for r_ in (6000, 10000):
        d_ = np.load(os.path.join(OUT, f"verify_td_{r_}.npz"))
        m_ = d_["t"] > d_["t"][-1] - 0.4
        res_ = d_["phi_c"][m_] - np.polyval(np.polyfit(d_["t"][m_], d_["phi_c"][m_], 1), d_["t"][m_])
        ci[r_] = np.rad2deg(0.5 * (res_.max() - res_.min()))
    ci6, ci10 = ci[6000], ci[10000]
    L += ["## Verification", "",
          f"* Phasor solver vs `modal.frf` (unit pin torque): max rel. difference "
          f"{np.abs(r1.T[0] - tq_frf).max() / np.abs(tq_frf).max():.1e}.",
          f"* Energy balance (input power = dissipated power, all rpm and orders): max rel. error "
          f"{np.abs(pin - pdis).max() / np.abs(pin).max():.1e}.",
          f"* Time domain: linear transient at constant speed (same per-cylinder excitation, orders <= "
          f"{inputs.TRANSIENT_MAX_ORDER:g}, 6000 and 10000 rpm), FFT over whole cycles vs phasor of the same "
          f"excitation: every order carrying > 25 % of an element's largest component within {err_amp:.1f} % and "
          f"{err_ph:.1f} deg; smaller components (10..25 %) within {err_small:.0f} %. The differences are physical: "
          f"the transient applies the excitation synchronously with the actual crank angle, and the cyclic "
          f"irregularity (crank angle oscillation +-{ci6:.1f} deg at 6000 rpm, +-{ci10:.1f} deg at 10000 rpm) "
          f"modulates it into neighbouring orders, which the constant-speed phasor model does not contain. "
          f"Phasor: < 0.1 s for both speeds; transient {cpu_td:.0f} s per speed.",
          f"* Modal superposition with diagonal damping vs exact solve: max rel. difference "
          f"{np.abs(X_modal - res.X).max() / np.abs(res.X).max() * 100:.1f} % (non-proportional damping) "
          "-> amplitudes use the exact solve, the modal split is for interpretation only.", ""]

    # ---------------- 1) phase-star map (firing x mode shape)
    modes = list(range(1, N_MODES_MAP + 1))
    fig, ax = plt.subplots(figsize=(14, 5.6))
    im = ax.imshow(eta[1:N_MODES_MAP + 1], cmap=plots.SEQ, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(modes):
        for j, k in enumerate(orders):
            rc = 60 * f[r] / k
            inop = inputs.RPM_OPERATING[0] <= rc <= inputs.RPM_OPERATING[1]
            ax.text(j, i, f"{eta[r, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if eta[r, j] > 0.6 else plots.INK, fontweight="bold" if inop else "normal")
            if inop:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=plots.SERIES[1], lw=1.6))
    ax.set_xticks(range(len(orders)))
    ax.set_xticklabels([f"{k:g}" for k in orders])
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels([f"M{r} {f[r]:.0f} Hz" for r in modes])
    ax.set_xlabel("engine order")
    ax.grid(False)
    ax.set_title("Phase-star efficiency |sum phi_c e^{-jk theta_c}| / sum |phi_c|: 0 = cylinders cancel, 1 = all in phase. "
                 "Boxed: crossing inside the operating range", loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "01_phase_star_map.png"), dpi=110)
    plt.close(fig)

    # ---------------- crossings ranked by response
    track = [nm for nm in inputs.PHASOR_ELEMENTS if nm in dl.el_names]
    cr = []
    for r in range(1, dl.n):
        for j, k in enumerate(orders):
            rc = 60 * f[r] / k
            if not (inputs.RPM_OPERATING[0] <= rc <= inputs.RPM_OPERATING[1]):
                continue
            w = (rpm >= rc * 0.97) & (rpm <= rc * 1.03)
            resp = {nm: np.abs(res.T[w, j, dl.el_index(nm)]).max() for nm in track}
            Pd = res.P_diss[w, j, :].sum(-1).max()
            cr.append(dict(r=r, f=f[r], k=k, rpm=rc, eta=eta[r, j], resp=resp, P=Pd,
                           gmod=np.abs((res.F[w, j, :] @ Phi[:, r])).max()))
    L += ["## Mode x order crossings in the operating range, ranked by the crank-nose torque "
          f"({EL_NOSE}, amplitude of that order within +-3 % rpm)", "",
          "| mode | f [Hz] | order | rpm | phase-star eff. | " + " | ".join(f"{nm} [Nm]" for nm in track)
          + " | dissipated [W] |", "|---:|---:|---:|---:|---:|" + "---:|" * len(track) + "---:|"]
    for c in sorted(cr, key=lambda c: -c["resp"][EL_NOSE])[:14]:
        L.append(f"| M{c['r']} | {c['f']:.0f} | {c['k']:g} | {c['rpm']:.0f} | {c['eta']:.2f} | "
                 + " | ".join(f"{c['resp'][nm]:.1f}" for nm in track) + f" | {c['P']:.0f} |")
    top = sorted(cr, key=lambda c: -c["resp"][EL_NOSE])[:4]
    chain_top = max(cr, key=lambda c: c["resp"]["Chain"])

    # ---------------- 2) phase stars at the top crossings
    sel = top[:3] + [chain_top] if chain_top not in top[:3] else top[:4]
    fig, axs = plt.subplots(1, len(sel), figsize=(4.6 * len(sel), 4.8))
    for ax, c in zip(axs, sel):
        j = list(orders).index(c["k"])
        i = int(np.argmin(np.abs(rpm - c["rpm"])))
        vec = np.array([Phi[nd, c["r"]] * exc.A[ci, i, j] for ci, nd in enumerate(exc.nodes)])
        vec = vec / np.abs(Phi[:, c["r"]]).max()
        p0 = 0j
        for ci, v in enumerate(vec):
            ax.annotate("", xy=(np.real(p0 + v), np.imag(p0 + v)), xytext=(np.real(p0), np.imag(p0)),
                        arrowprops=dict(arrowstyle="-|>", color=plots.SERIES[ci], lw=1.8))
            ax.text(np.real(p0 + v / 2), np.imag(p0 + v / 2), f" {exc.names[ci]}", fontsize=8, color=plots.INK)
            p0 = p0 + v
        ax.annotate("", xy=(np.real(p0), np.imag(p0)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=plots.INK, lw=2.4))
        lim = max(np.abs(np.cumsum(vec)).max(), np.abs(vec).max()) * 1.25
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.axhline(0, color=GRID_C, lw=0.6)
        ax.axvline(0, color=GRID_C, lw=0.6)
        ax.set_title(f"M{c['r']} {c['f']:.0f} Hz x order {c['k']:g}\n@ {c['rpm']:.0f} rpm, efficiency {c['eta']:.2f}",
                     loc="left", fontsize=9)
        ax.set_xlabel("Re [Nm]  (phi_r(c) x A_c, black = modal force)")
    fig.suptitle("Phase stars at the strongest crank-nose crossings: per-cylinder modal force phi_r(c) x A_c "
                 "(head to tail) and resultant (black)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "02_phase_stars.png"), dpi=110)
    plt.close(fig)

    # ---------------- 3) order tracking per element
    fig, axs = plt.subplots(len(track), 1, figsize=(12, 2.4 * len(track)), sharex=True)
    Ltab = ["", "## Dynamic torque per element (all orders superposed, linear)", "",
            "| element | max half p-p in operating range [Nm] | at rpm | max total torque [Nm] | dominant order there |",
            "|---|---:|---:|---:|---:|"]
    for ax, nm in zip(axs, track):
        e = dl.el_index(nm)
        A = np.abs(res.T[:, :, e])
        best = np.argsort(-A[op].max(0))[:N_ORD_TRACK]
        for c_, j in enumerate(sorted(best, key=lambda j: orders[j])):
            ax.plot(rpm, A[:, j], color=plots.SERIES[c_ % 8], lw=1.1, label=f"order {orders[j]:g}")
        tot, tmax = amp_total(res, Tm, e)
        ax.plot(rpm, tot, color=plots.INK, lw=1.8, label="all orders (half p-p)")
        ax.axvspan(*inputs.RPM_OPERATING, color="#f2f2f2", lw=0, zorder=0)
        ax.set_ylabel(f"{nm}\n[Nm]", fontsize=8)
        ax.legend(fontsize=7, ncol=4, loc="upper left")
        io = np.where(op)[0][np.argmax(tot[op])]
        Ltab.append(f"| {nm} | {tot[io]:.1f} | {rpm[io]:.0f} | {tmax[op].max():.1f} | {orders[np.argmax(A[io])]:g} |")
    axs[0].set_title("Order tracking: torque amplitude per order and all orders superposed (shaded: operating range)",
                     loc="left")
    axs[-1].set_xlabel("engine speed [rpm]")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "03_order_tracking.png"), dpi=110)
    plt.close(fig)
    L += Ltab

    # ---------------- 4) phasor diagrams at the top crank-nose crossing
    c = top[0]
    j = list(orders).index(c["k"])
    i = int(np.argmin(np.abs(rpm - c["rpm"])))
    e = dl.el_index(EL_NOSE)
    w = res.w[i, j]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.6))
    # (a) node angle phasors along the chain (operating deflection shape in the complex plane)
    Xs = res.X[i, j] / np.abs(res.X[i, j]).max()
    for n_ in range(dl.n):
        col = plots.SERIES[0] if n_ < 16 else plots.SERIES[1]
        axs[0].annotate("", xy=(Xs[n_].real, Xs[n_].imag), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, alpha=0.8))
    lab_nodes = [int(np.argmax(np.abs(Xs))), int(exc.nodes[0]), int(exc.nodes[-1]), int(np.argmin(np.real(Xs * np.conj(Xs[np.argmax(np.abs(Xs))]))))]
    placed = []
    for n_ in dict.fromkeys(lab_nodes):
        p_ = Xs[n_]
        if any(abs(p_ - q_) < 0.12 for q_ in placed):
            continue
        placed.append(p_)
        axs[0].text(p_.real, p_.imag, f"  {dl.node_names[n_]}", fontsize=7.5, va="center")
    axs[0].set_aspect("equal")
    axs[0].set_xlim(-1.2, 1.2)
    axs[0].set_ylim(-1.2, 1.2)
    axs[0].set_title(f"(a) node angle phasors (normalised), M{c['r']} x order {c['k']:g} @ {rpm[i]:.0f} rpm\n"
                     "blue: engine side, orange: clutch side and beyond", loc="left", fontsize=9)
    # (b) displacement / velocity / acceleration / torque of the element
    D = res.D[i, j, e]
    vecs = [("twist", D / abs(D)), ("twist rate (x1/w)", 1j * w * D / abs(w * D)),
            ("twist accel (x1/w^2)", -w ** 2 * D / abs(w ** 2 * D)),
            ("elastic torque", dl.k[e] * D / abs(res.T[i, j, e])), ("damping torque", 1j * w * dl.c[e] * D / abs(res.T[i, j, e])),
            ("element torque", res.T[i, j, e] / abs(res.T[i, j, e]))]
    placed = []
    for c_, (lab, v) in enumerate(vecs):
        axs[1].annotate("", xy=(v.real, v.imag), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=plots.SERIES[c_], lw=1.8))
        pos = v * 1.1 if abs(v) > 0.15 else v + 0.15
        while any(abs(pos - q_) < 0.13 for q_ in placed):
            pos -= 0.14j
        placed.append(pos)
        axs[1].text(pos.real, pos.imag, f"{lab} ({abs(v):.2f})" if abs(v) < 0.15 else lab, fontsize=7.5,
                    color=plots.SERIES[c_], ha="center")
    axs[1].set_aspect("equal")
    axs[1].set_xlim(-1.4, 1.4)
    axs[1].set_ylim(-1.4, 1.4)
    axs[1].set_title(f"(b) {EL_NOSE}: twist, rate, acceleration (unit length)\nand torque parts (scaled to |T|)",
                     loc="left", fontsize=9)
    # (c) modal contributions to the element torque, head to tail
    contrib = ph.element_modal_contributions(dl, Phi, q[i:i + 1, j:j + 1], res.w[i:i + 1, j:j + 1], e)[0, 0]
    order_c = np.argsort(-np.abs(contrib))
    p0 = 0j
    for c_, r in enumerate(order_c[:6]):
        v = contrib[r]
        axs[2].annotate("", xy=(np.real(p0 + v), np.imag(p0 + v)), xytext=(np.real(p0), np.imag(p0)),
                        arrowprops=dict(arrowstyle="-|>", color=plots.SERIES[c_], lw=1.8))
        if abs(v) > 0.05 * abs(res.T[i, j, e]):
            axs[2].text(np.real(p0 + v / 2), np.imag(p0 + v / 2), f"  M{r} ({f[r]:.0f} Hz, {abs(v):.0f} Nm)", fontsize=7.5)
        p0 += v
    rest = contrib[order_c[6:]].sum()
    axs[2].annotate("", xy=(np.real(p0 + rest), np.imag(p0 + rest)), xytext=(np.real(p0), np.imag(p0)),
                    arrowprops=dict(arrowstyle="-|>", color=plots.INK2, lw=1.2))
    Tex = res.T[i, j, e]
    axs[2].annotate("", xy=(Tex.real, Tex.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=plots.INK, lw=2.4))
    axs[2].text(Tex.real, Tex.imag, "  exact", fontsize=8)
    lim = max(np.abs(np.cumsum(contrib[order_c])).max(), abs(Tex)) * 1.2
    axs[2].set_xlim(-lim, lim)
    axs[2].set_ylim(-lim, lim)
    axs[2].set_aspect("equal")
    others = np.abs(contrib[order_c[1:]]).sum()
    axs[2].set_title(f"(c) {EL_NOSE} torque [Nm] = sum of modal contributions\n(all other modes together: "
                     f"{others:.0f} Nm of {abs(Tex):.0f} Nm)", loc="left", fontsize=9)
    for ax in axs:
        ax.axhline(0, color=GRID_C, lw=0.6)
        ax.axvline(0, color=GRID_C, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "04_phasor_diagrams.png"), dpi=110)
    plt.close(fig)
    loss = np.rad2deg(np.angle(res.T[i, j, e] / (dl.k[e] * res.D[i, j, e])))

    # ---------------- 5) power flow
    names = dl.el_names + [f"node {n}" for n in dl.node_names]
    Pe = res.P_diss.sum(1)                                     # sum over orders [n_rpm, m+n]
    topd = np.argsort(-Pe[op].max(0))[:6]
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
    for c_, d_ in enumerate(topd):
        axs[0].semilogy(rpm, np.maximum(Pe[:, d_], 1e-3), color=plots.SERIES[c_], lw=1.2, label=names[d_])
    axs[0].semilogy(rpm, Pe.sum(1), color=plots.INK, lw=1.8, label="total")
    axs[0].set_ylim(1e-2, None)
    axs[0].set_title("Dissipated power per element (all orders) [W]", loc="left")
    axs[0].legend(fontsize=7.5)
    Pc = np.array([0.5 * np.real(exc.A[ci] * np.conj(res.V[:, :, nd])) for ci, nd in enumerate(exc.nodes)]).sum(-1)
    for ci in range(len(exc.names)):
        axs[1].plot(rpm, Pc[ci], color=plots.SERIES[ci], lw=1.2, label=exc.names[ci])
    axs[1].plot(rpm, Pc.sum(0), color=plots.INK, lw=1.8, label="sum = total dissipated")
    axs[1].axhline(0, color=plots.INK2, lw=0.6)
    axs[1].set_title("Vibration power fed in per cylinder [W] (negative = cylinder absorbs)", loc="left")
    axs[1].legend(fontsize=7.5)
    for ax in axs:
        ax.axvspan(*inputs.RPM_OPERATING, color="#f2f2f2", lw=0, zorder=0)
        ax.set_xlabel("engine speed [rpm]")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "05_power_flow.png"), dpi=110)
    plt.close(fig)

    # ---------------- 6) primary damper: mean + dynamic twist (linear)
    e = dl.el_index("Primary_Damper")
    s = ph.synthesize(res.D[:, :, e], orders)
    Dm = Tm[:, e] / dl.k[e]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    n_pd = inputs.PRIMARY_DAMPER.get("ratio", 1.0)        # crank-referred angle x n = angle at the damper
    ax.fill_between(rpm, np.rad2deg(Dm + s.min(1)) * n_pd, np.rad2deg(Dm + s.max(1)) * n_pd, color=plots.SERIES[0],
                    alpha=0.25, lw=0, label="min..max over the cycle")
    ax.plot(rpm, np.rad2deg(Dm) * n_pd, color=plots.SERIES[0], lw=1.6, label="mean (drive-side rate)")
    ax.axhline(np.rad2deg(inputs.PRIMARY_DAMPER["phi_stop"]) * n_pd, color="#ec4647", lw=1.2, ls=":")
    ax.axvspan(*inputs.RPM_OPERATING, color="#f2f2f2", lw=0, zorder=0)
    ax.set_xlabel("engine speed [rpm]")
    ax.set_ylabel("Primary_Damper twist at the damper [deg]")
    ax.set_title("Primary damper at full load, steady state (linear: stage-1 rate, friction disc slipping freely)",
                 loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "06_primary_damper_steady.png"), dpi=110)
    plt.close(fig)

    # ---------------- interpretation numbers
    L += ["", "## Operating point of figure 04", "",
          f"M{c['r']} ({c['f']:.0f} Hz) x order {c['k']:g} at {rpm[i]:.0f} rpm: {EL_NOSE} torque {abs(res.T[i, j, dl.el_index(EL_NOSE)]):.1f} Nm, "
          f"loss angle (torque vs elastic torque) {loss:.1f} deg, dissipated {res.P_diss[i, j].sum():.0f} W.",
          "", "## Phase-star efficiency of the crank modes at the main orders", "",
          "| mode | f [Hz] | " + " | ".join(f"o{k:g}" for k in orders[:12]) + " |", "|---|---:|" + "---:|" * 12]
    for r in range(4, 9):
        L.append(f"| M{r} | {f[r]:.0f} | " + " | ".join(f"{eta[r, j_]:.2f}" for j_ in range(12)) + " |")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "verification_time_domain.csv"), "w") as fh:
        fh.write("rpm,element,order,amp_phasor,amp_timedomain,phase_diff_deg\n")
        fh.writelines(f"{a:.0f},{b},{k:g},{c_:.4f},{d_:.4f},{p:.3f}\n" for a, b, k, c_, d_, p in td)
    print("\n".join(L))


GRID_C = "#d0d0d0"

if __name__ == "__main__":
    main()
