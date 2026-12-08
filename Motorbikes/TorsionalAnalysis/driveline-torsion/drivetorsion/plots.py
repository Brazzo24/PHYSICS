"""Report figures (matplotlib, static PNG)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def mode_shapes(dl, f, Phi, se, n_modes, path):
    cols = 4
    rows = int(np.ceil(n_modes / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(15, 2.6 * rows), sharex=True)
    x = np.arange(1, dl.n + 1)
    for ax, r in zip(axs.ravel(), range(1, n_modes + 1)):
        v = Phi[:, r] / np.max(np.abs(Phi[:, r]))
        ax.axhline(0, color=INK2, lw=0.6)
        ax.plot(x, v, color=SERIES[0], lw=1.4, marker="o", ms=3.5)
        ie = int(np.nanargmax(se[:, r]))
        ax.axvspan(dl.a[ie] + 1, dl.b[ie] + 1, color=SERIES[1], alpha=0.18, lw=0)
        ax.set_title(f"Mode {r}: {f[r]:.1f} Hz", loc="left")
        ax.text(0.99, 0.04, f"max strain: {dl.el_names[ie]} ({se[ie, r]*100:.0f}%)", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color=INK2)
        ax.set_ylim(-1.15, 1.15)
    for ax in axs.ravel()[n_modes:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{i} {n}" for i, n in zip(x, dl.node_names)], rotation=90, fontsize=6.5)
    fig.suptitle("Mode shapes (normalised to max |phi| = 1); shaded = element with the largest strain energy",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def energy_maps(dl, f, ke, se, de, n_modes, path):
    modes = range(1, n_modes + 1)
    ylab = [f"{r}: {f[r]:.0f} Hz" for r in modes]
    damp_names = dl.el_names + [f"node {n}" for n in dl.node_names]
    keep_d = np.where(np.nansum(de[:, 1:n_modes + 1], axis=1) > 0)[0]
    panels = [("Kinetic energy share per inertia", ke[:, 1:n_modes + 1], dl.node_names),
              ("Strain energy share per element", se[:, 1:n_modes + 1], dl.el_names),
              ("Dissipated energy share per damper", de[keep_d, 1:n_modes + 1], [damp_names[i] for i in keep_d])]
    fig, axs = plt.subplots(1, 3, figsize=(17, 0.33 * n_modes + 3.2), sharey=True)
    for ax, (title, E, names) in zip(axs, panels):
        im = ax.imshow(E.T * 100, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_yticks(range(n_modes))
        ax.set_yticklabels(ylab, fontsize=7.5)
        ax.grid(False)
        ax.set_title(title, loc="left")
        for (j, i), v in np.ndenumerate(E.T):
            if v >= 0.10:
                ax.text(i, j, f"{v*100:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.5 else INK)
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
    cb.set_label("% of mode total (labels shown >= 10 %)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def campbell(f, orders, rpm_max, f_top, crossings, path, rpm_min=1000.0):
    fig, ax = plt.subplots(figsize=(10, 6.5))
    rpm = np.linspace(0, rpm_max, 200)
    for k in orders:
        main = float(k).is_integer()
        ax.plot(rpm, k * rpm / 60, color=INK2 if main else "#b5b5b5", lw=0.9 if main else 0.6)
        r_end = min(rpm_max, 60 * f_top / k)
        ax.text(r_end, k * r_end / 60, f" {k:g}", fontsize=7, color=INK2, va="bottom")
    groups = []                                   # merge labels of modes closer than 3 % of the axis
    for r, fr in enumerate(f):
        if 0 < fr < f_top:
            ax.axhline(fr, color=SERIES[0], lw=1.2)
            if groups and fr - groups[-1][-1][1] < 0.03 * f_top:
                groups[-1].append((r, fr))
            else:
                groups.append([(r, fr)])
    for g in groups:
        ax.text(150, g[-1][1] + 0.006 * f_top, " / ".join(f"M{r} {fr:.0f} Hz" for r, fr in g),
                fontsize=7.5, color=INK, va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    cr = np.array([(c[3], c[1]) for c in crossings if c[1] < f_top and c[3] >= rpm_min])
    if len(cr):
        ax.plot(cr[:, 0], cr[:, 1], "o", color=SERIES[1], ms=5, mec="white", mew=1.0, label=f"order x mode crossing (> {rpm_min:.0f} rpm)")
        ax.legend(loc="upper center")
    ax.set_xlim(0, rpm_max)
    ax.set_ylim(0, f_top)
    ax.set_xlabel("engine speed [rpm]")
    ax.set_ylabel("frequency [Hz]")
    ax.set_title("Campbell diagram: natural frequencies vs. engine orders", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def frf_torque(freqs, tq, dl, names, f_modes, f_top, path):
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, nm in enumerate(names):
        e = dl.el_index(nm)
        ax.loglog(freqs, np.abs(tq[:, e]), color=SERIES[i % 8], lw=1.4, label=nm)
    for r, fr in enumerate(f_modes):
        if 0 < fr < f_top:
            ax.axvline(fr, color="#c8c8c8", lw=0.6, zorder=0)
            ax.text(fr, 1.02, f"M{r}", transform=ax.get_xaxis_transform(), fontsize=7, color=INK2, ha="center")
    ax.set_xlim(freqs[0], f_top)
    ax.set_ylim(1e-4, None)
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("|element torque| per 1 Nm crank-pin torque [-]")
    ax.set_title("Torque transmissibility: crank pins -> driveline elements (damped)", loc="left", pad=16)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def transient(res_list, dl, names, path, title, labels=None, t_window=None):
    """res_list: list of dicts with 't', 'tq' (nt x m), 'delta' (nt x m), 'w' (nt x n).
    One row per element: torque; last row speed of first/last node."""
    labels = labels or [r.get("label", "") for r in res_list]
    styles = [dict(lw=1.3), dict(lw=1.1, ls="--"), dict(lw=1.0, ls=":")]
    nrow = len(names) + 1
    fig, axs = plt.subplots(nrow, 1, figsize=(12, 1.85 * nrow), sharex=True)
    for ax, nm in zip(axs, names):
        e = dl.el_index(nm)
        for j, r in enumerate(res_list):
            ax.plot(r["t"], r["tq"][:, e], color=SERIES[j % 8], label=labels[j], **styles[j % 3])
        ax.set_ylabel(f"{nm}\n[Nm]", fontsize=8)
    for j, r in enumerate(res_list):
        axs[-1].plot(r["t"], (r["w"][:, 5] - r["w"][:, -1]) * 30 / np.pi, color=SERIES[j % 8], **styles[j % 3])
    axs[-1].set_ylabel("crank - Generic\nspeed [rpm]", fontsize=8)
    axs[-1].set_xlabel("time [s]")
    if t_window:
        axs[-1].set_xlim(*t_window)
    if len(res_list) > 1:
        axs[0].legend(loc="upper right", ncol=len(res_list))
    axs[0].set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def characteristic(dl, sim, path):
    """Quasi-static characteristics: primary damper (spring + stop, friction band) and lash elements."""
    names = [sim.pd["element"]] + [dl.el_names[e] for e in sorted(dl.nl)]
    fig, axs = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4))
    for ax, nm in zip(np.atleast_1d(axs), names):
        e = dl.el_index(nm)
        if nm == sim.pd["element"]:
            p = sim.pd
            S = p["phi_stop"]
            d = np.linspace(-1.15 * S, 1.15 * S, 801)
            T = np.array([sim.damper_torque(x, 0.0, 0.0) for x in d])
            ax.fill_between(np.rad2deg(d), T - p["T_fric"], T + p["T_fric"], color=SERIES[0], alpha=0.15, lw=0,
                            label=f"+- friction disc {p['T_fric']:.0f} Nm")
            ax.plot(np.rad2deg(d), T, color=SERIES[0], label=f"spring + bump stop (sK = {p['sK']:g})")
            ax.set_title(f"{nm}: bump stop at +-{np.rad2deg(S):.0f} deg", loc="left")
            ax.set_ylim(-1.6 * np.max(np.abs(p["T_pts"])) * p["sK"], 1.6 * np.max(np.abs(p["T_pts"])) * p["sK"])
        else:
            p = dl.nl[e]
            d = np.linspace(-1.3 * p["phi_stop"], 1.3 * p["phi_stop"], 800)
            T = [sim.lash_torque(e, x, 0.0) for x in d]
            ax.plot(np.rad2deg(d), T, color=SERIES[0], label="nonlinear (transient)")
            ax.set_title(f"{nm}: lash +-{np.rad2deg(p['lash']):.1f} deg, stop at +-{np.rad2deg(p['phi_stop']):.0f} deg",
                         loc="left")
        ax.plot(np.rad2deg(d), dl.k[e] * d, color=INK2, lw=1.0, ls="--", label="linear k (modal)")
        ax.set_xlabel("twist [deg]")
        ax.set_ylabel("torque [Nm]")
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
