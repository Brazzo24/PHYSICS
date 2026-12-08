"""
run_reduction.py - design helper: reduced (concentrated-inertia) models of the driveline, each one
verified against the full chain (modes, torque transfer, nonlinear transients).

    python run_reduction.py          # ~35 min (Python transients, cached in results/reduction/cache)
                                     # -> results/reduction/ (figures, summary.md, reduced_models.md)

Edit CONFIGS to try other cut sets; METHODS are described in drivetorsion/reduce.py and REDUCTION.md.
"""
import os
import time
import numpy as np
import inputs
from drivetorsion import model, modal, transient, reduce as rd, plots
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "reduction")
PD = inputs.PRIMARY_DAMPER["element"]
F_SUGGEST = 1000.0                      # Hz: cut suggestion covers the modes below this

CONFIGS = {                              # name -> kept elements (cuts)
    "2-mass": [PD],
    "3-mass": [PD, "RWD1"],
    "4-mass": [PD, "RWD1", "Tyre_to_Ground"],
    "5-mass": [PD, "Chain", "RWD1", "Tyre_to_Ground"],
    "7-mass": None,                      # None -> suggest_cuts(full chain, F_SUGGEST)
}
MANS = ["TipIn", "Quickshift"]
# transient check WITHOUT the bump stop: peak twist = required damper travel (as in run_damper_study.py)
PD_RUN = dict(inputs.PRIMARY_DAMPER, k_stop=0.0)
MCOL = {m: plots.SERIES[i] for i, m in enumerate(rd.METHODS)}


def full_transients(dl_t):
    """Reference runs with the (tiny-inertia reduced) transient chain, cached."""
    out = {}
    for man in [m for m in inputs.manoeuvres() if m["name"] in MANS]:
        path = os.path.join(OUT, f"full_{man['name']}.npz")
        if os.path.exists(path):
            out[man["name"]] = dict(np.load(path))
            continue
        r = transient.Simulator(dl_t, man, inputs, PD_RUN).run()
        e = dl_t.el_index(PD)
        d = dict(t=r["t"], twist=r["delta"][:, e], T_pd=r["tq"][:, e], T_rwd=r["tq"][:, dl_t.el_index("RWD1")],
                 cpu=r["cpu"])
        np.savez(path, **d)
        out[man["name"]] = d
    return out


def reduced_transient(dr, info, man, key):
    path = os.path.join(OUT, "cache", f"{key}_{man['name']}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    pd = info["pd"]
    r = transient.Simulator(dr, man, inputs, pd).run()
    e = dr.el_index(PD)
    T = r["tq"][:, e]
    d = dict(t=r["t"], twist=r["delta"][:, e] - pd.get("C_extra", 0.0) * T, T_pd=T, cpu=r["cpu"])
    if "RWD1" in dr.el_names:
        d["T_rwd"] = r["tq"][:, dr.el_index("RWD1")]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **d)
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    dl = model.build(inputs)
    dl_t = model.build_transient(inputs)
    f, Phi = modal.normal_modes(dl)
    sugg = rd.suggest_cuts(dl, F_SUGGEST)
    CONFIGS["7-mass"] = CONFIGS["7-mass"] or [s[0] for s in sugg]
    r_pd = rd.dominant_modes(dl, [PD], f, Phi)[0]          # target mode for "modal": the damper mode
    F_full = modal.excitation_vector(dl, inputs.EXC_NODES)
    freqs = np.geomspace(0.5, 1500, 2500)
    _, tq_full = modal.frf(dl, freqs, F_full)
    ref = full_transients(dl_t)

    L = ["# Reduced models vs. full chain", "",
         f"Full chain: {dl.n} inertias. Target mode for method 'modal': M{r_pd} ({f[r_pd]:.1f} Hz, dominated by {PD}).", "",
         f"## Cut suggestion (modes below {F_SUGGEST:.0f} Hz, element with the largest strain energy)", "",
         "| mode | f [Hz] | element | strain-energy share |", "|---:|---:|---|---:|"]
    L += [f"| {r} | {fr:.1f} | {e} | {sh * 100:.0f} % |" for e, r, fr, sh in sugg]
    M = ["# Reduced model parameters", ""]
    summary = []

    for cname, cuts in CONFIGS.items():
        G, _ = rd.groups_of(dl, cuts)
        L += ["", f"## {cname}: cuts at {', '.join(cuts)}", "",
              "Groups: " + "; ".join(f"G{i + 1} = {dl.node_names[g[0]]} .. {dl.node_names[g[-1]]} ({len(g)} nodes)"
                                      for i, g in enumerate(G)), ""]
        res = {}
        for m in rd.METHODS:
            dr, info = rd.reduce(dl, cuts, m, target_mode=r_pd if m == "modal" else None, pd=PD_RUN)
            rows = rd.verify_modal(dl, dr, info)
            _, tq = modal.frf(dr, freqs, rd.excitation(dr, inputs))
            res[m] = dict(dr=dr, info=info, rows=rows, tq=tq)
            M += [f"## {cname} / {m}", "", "| node | J [kg m^2] | lumps |", "|---|---:|---|"]
            M += [f"| {dr.node_names[i]} | {dr.J[i]:.4e} | {len(G[i])} nodes |" for i in range(dr.n)]
            M += ["", "| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |", "|---|---:|---:|---:|"]
            M += [f"| {dr.el_names[c]} | {info['k'][c]:.4g} | {dl.k[dl.el_index(dr.el_names[c])]:.4g} | {dr.c[c]:.4g} |"
                  for c in range(dr.m)]
            M += [""] + ([f"Warnings: {'; '.join(info['warnings'])}", ""] if info["warnings"] else [])
        # modal table
        L += ["### Modes (reduced mode -> best-matching full mode; MAC on the expanded shape; "
              "KE = share of the full mode's kinetic energy in rigid group motion = cut quality)", "",
              "| full mode | f full [Hz] | KE in groups | " + " | ".join(f"{m} f [Hz] (err, MAC)" for m in rd.METHODS) + " |",
              "|---:|---:|---:|" + "---|" * len(rd.METHODS)]
        full_modes = sorted({r[2] for m in rd.METHODS for r in res[m]["rows"]})
        for fm in full_modes:
            cells, ke = [], np.nan
            for m in rd.METHODS:
                row = [r for r in res[m]["rows"] if r[2] == fm]
                if row:
                    q, fr, _, ff, e, mac, ke = row[0]
                    cells.append(f"{fr:.1f} ({e:+.1f} %, {mac:.2f})")
                else:
                    cells.append("-")
            L.append(f"| M{fm} | {f[fm]:.1f} | {ke:.2f} | " + " | ".join(cells) + " |")
        # FRF
        kept_show = [k for k in (PD, "RWD1") if k in cuts]
        fig, axs = plt.subplots(1, len(kept_show), figsize=(7.5 * len(kept_show), 4.6), squeeze=False)
        for ax, k in zip(axs[0], kept_show):
            ax.loglog(freqs, np.abs(tq_full[:, dl.el_index(k)]), color=plots.INK, lw=2.2, label="full chain")
            for m in rd.METHODS:
                ax.loglog(freqs, np.abs(res[m]["tq"][:, res[m]["dr"].el_index(k)]), color=MCOL[m], lw=1.2,
                          ls="--", label=m)
            ax.set_xlim(0.5, 1500)
            ax.set_ylim(1e-3, None)
            ax.set_xlabel("frequency [Hz]")
            ax.set_ylabel(f"|T {k}| per 1 Nm crank torque")
            ax.set_title(f"{cname}: torque transfer to {k}", loc="left")
        axs[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"frf_{cname}.png"), dpi=110)
        plt.close(fig)
        band = (freqs >= 1) & (freqs <= 300)
        e_full = np.abs(tq_full[band, dl.el_index(PD)])
        # transients
        tr = {}
        for m in rd.METHODS:
            if not res[m]["info"]["transient_ok"]:
                continue
            for man in [x for x in inputs.manoeuvres() if x["name"] in MANS]:
                tr[(m, man["name"])] = reduced_transient(res[m]["dr"], res[m]["info"], man, f"{cname}_{m}")
        fig, axs = plt.subplots(2, len(MANS), figsize=(15, 7), sharex="col")
        for j, mn in enumerate(MANS):
            R = ref[mn]
            w = (R["t"] >= 0.95) & (R["t"] <= 1.6)
            axs[0, j].plot(R["t"][w], np.rad2deg(R["twist"][w]), color=plots.INK, lw=2.2, label="full chain")
            axs[1, j].plot(R["t"][w], R["T_pd"][w], color=plots.INK, lw=2.2)
            for m in rd.METHODS:
                if (m, mn) in tr:
                    d = tr[(m, mn)]
                    axs[0, j].plot(d["t"][w], np.rad2deg(d["twist"][w]), color=MCOL[m], lw=1.2, ls="--", label=m)
                    axs[1, j].plot(d["t"][w], d["T_pd"][w], color=MCOL[m], lw=1.2, ls="--")
            axs[0, j].axhline(np.rad2deg(inputs.PRIMARY_DAMPER["phi_stop"]), color="#ec4647", lw=1.0, ls=":")
            axs[0, j].set_title(f"{cname}: {mn}", loc="left")
            axs[1, j].set_xlabel("time [s]")
        axs[0, 0].set_ylabel(f"{PD} twist [deg] (no bump stop)")
        axs[1, 0].set_ylabel(f"{PD} torque [Nm]")
        axs[0, 0].legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"transient_{cname}.png"), dpi=110)
        plt.close(fig)
        # summary rows
        L += ["", "### Torque transfer and transients", "",
              f"| method | {PD} static gain err | {PD} FRF RMS err 1-300 Hz [dB] | "
              + " | ".join(f"{mn}: required travel [deg] (full)" for mn in MANS) + " | twist RMS err TipIn | CPU speed-up |",
              "|---|---:|---:|" + "---:|" * len(MANS) + "---:|---:|"]
        for m in rd.METHODS:
            a = np.abs(res[m]["tq"][band, res[m]["dr"].el_index(PD)])
            g0 = np.abs(res[m]["tq"][0, res[m]["dr"].el_index(PD)]) / np.abs(tq_full[0, dl.el_index(PD)]) - 1
            db = np.sqrt(np.mean((20 * np.log10(a / e_full)) ** 2))
            cells, rms, spd = [], "-", "-"
            for mn in MANS:
                if (m, mn) in tr:
                    d, R = tr[(m, mn)], ref[mn]
                    cells.append(f"{np.rad2deg(d['twist'].max()):.2f} ({np.rad2deg(R['twist'].max()):.2f})")
                else:
                    cells.append("n/a")
            if (m, "TipIn") in tr:
                d, R = tr[(m, "TipIn")], ref["TipIn"]
                w = (R["t"] >= 0.95) & (R["t"] <= 2.0)
                rms = f"{np.sqrt(np.mean((d['twist'][w] - R['twist'][w]) ** 2)) / np.sqrt(np.mean(R['twist'][w] ** 2)) * 100:.1f} %"
                spd = f"{(R['cpu'] + ref['Quickshift']['cpu']) / (d['cpu'] + tr[(m, 'Quickshift')]['cpu']):.0f}x"
            L.append(f"| {m} | {g0 * 100:+.1f} % | {db:.1f} | " + " | ".join(cells) + f" | {rms} | {spd} |")
            summary.append((cname, m, res[m]["rows"], db, cells, rms, res[m]["info"]))
        notes = [f"{m}: {res[m]['info']['transient_note']}" for m in rd.METHODS if not res[m]["info"]["transient_ok"]]
        notes += [f"{m}: {w}" for m in rd.METHODS for w in res[m]["info"]["warnings"]]
        if notes:
            L += ["", "Notes: " + " / ".join(notes)]
        print(f"{cname} done", flush=True)

    # overview figure: frequency error per config and method
    fig, axs = plt.subplots(1, len(CONFIGS), figsize=(4.2 * len(CONFIGS), 4.2), sharey=True)
    for ax, cname in zip(axs, CONFIGS):
        for k, m in enumerate(rd.METHODS):
            rows = [s for s in summary if s[0] == cname and s[1] == m][0][2]
            x = [r[3] for r in rows]
            y = [r[4] for r in rows]
            ax.semilogx(x, y, "o", color=MCOL[m], ms=7 - k, mec="white", mew=0.8, label=m, alpha=0.95)
        ax.axhline(0, color=plots.INK2, lw=0.8)
        ax.set_title(cname, loc="left")
        ax.set_xlabel("full-chain mode [Hz]")
        ax.set_ylim(-40, 40)
    axs[0].set_ylabel("frequency error of the reduced model [%] (clipped at +-40)")
    axs[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "00_frequency_error_overview.png"), dpi=110)
    plt.close(fig)
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "reduced_models.md"), "w") as fh:
        fh.write("\n".join(M) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
