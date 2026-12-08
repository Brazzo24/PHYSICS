"""
run_modal.py - frequency-domain analysis of the torsional driveline.
    python run_modal.py      -> results/modal/  (figures, CSV tables, summary.md)
"""
import os
import csv
import numpy as np
import inputs
from drivetorsion import model, modal, plots

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "modal")
F_SHAPES = 6500.0          # Hz, modes below this are plotted / tabulated in detail


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    dl = model.build(inputs)
    f, Phi = modal.normal_modes(dl)
    ke, se, de = modal.energy_distribution(dl, Phi)
    fd, fn, zeta = modal.damped_modes(dl, Phi)
    n_sh = int(np.sum((f > 0) & (f < F_SHAPES)))

    # ---------------- tables
    rows = []
    for r in range(dl.n):
        ie = int(np.nanargmax(se[:, r])) if r else -1
        iJ = int(np.argmax(ke[:, r]))
        rows.append([r, f"{f[r]:.3f}", f"{fd[r]:.3f}", f"{zeta[r]:.4f}",
                     dl.el_names[ie] if r else "-", f"{se[ie, r]:.3f}" if r else "-",
                     dl.node_names[iJ], f"{ke[iJ, r]:.3f}"])
    write_csv(os.path.join(OUT, "modes.csv"),
              ["mode", "f_undamped_Hz", "f_damped_Hz", "zeta", "max_strain_element", "SE_share",
               "max_kinetic_inertia", "KE_share"], rows)
    write_csv(os.path.join(OUT, "mode_shapes.csv"), ["node", "name"] + [f"M{r}_{f[r]:.1f}Hz" for r in range(dl.n)],
              [[i + 1, dl.node_names[i]] + list(Phi[i] / np.max(np.abs(Phi), axis=0)) for i in range(dl.n)])
    write_csv(os.path.join(OUT, "strain_energy_share.csv"), ["element"] + [f"M{r}" for r in range(1, dl.n)],
              [[dl.el_names[e]] + list(se[e, 1:]) for e in range(dl.m)])
    write_csv(os.path.join(OUT, "kinetic_energy_share.csv"), ["node"] + [f"M{r}" for r in range(1, dl.n)],
              [[dl.node_names[i]] + list(ke[i, 1:]) for i in range(dl.n)])
    cross = modal.campbell_crossings(f, inputs.ORDERS, inputs.RPM_MAX)
    write_csv(os.path.join(OUT, "campbell_crossings.csv"), ["mode", "f_Hz", "order", "rpm"],
              [[r, f"{fr:.2f}", k, f"{rpm:.0f}"] for r, fr, k, rpm in cross])

    # ---------------- forced response (1 Nm total on the crank pins)
    F = modal.excitation_vector(dl, inputs.EXC_NODES)
    freqs = modal.frequency_grid(f, 0.5, inputs.F_MAX_PLOT)
    _, tq = modal.frf(dl, freqs, F)
    peaks = []
    for nm in inputs.RESP_ELEMENTS:
        e = dl.el_index(nm)
        a = np.abs(tq[:, e])
        i = np.argmax(a[freqs > 2.0]) + np.argmax(freqs > 2.0)
        peaks.append((nm, freqs[i], a[i], a[0]))

    # ---------------- figures
    plots.mode_shapes(dl, f, Phi, se, n_sh, os.path.join(OUT, "01_mode_shapes.png"))
    plots.energy_maps(dl, f, ke, se, de, n_sh, os.path.join(OUT, "02_energy_distribution.png"))
    plots.campbell(f, inputs.ORDERS, inputs.RPM_MAX, 1600.0, cross, os.path.join(OUT, "03_campbell.png"))
    plots.frf_torque(freqs, tq, dl, inputs.RESP_ELEMENTS, f, inputs.F_MAX_PLOT, os.path.join(OUT, "04_frf_element_torque.png"))

    # ---------------- summary
    L = ["# Modal summary", "",
         f"Model: {dl.n} inertias, {dl.m} elements, all referred to the crank "
         f"(node ratios {'= 1, sheet values used as given' if np.allclose(inputs.NODE_RATIO, 1) else 'from inputs.NODE_RATIO'}).",
         f"Total inertia {dl.J.sum():.4f} kg m^2, crank pins {dl.J[np.array(inputs.EXC_NODES) - 1].sum():.4e} kg m^2.", "",
         "| mode | f undamped [Hz] | f damped [Hz] | zeta | max strain energy | max kinetic energy |",
         "|---:|---:|---:|---:|---|---|"]
    for r in range(1, dl.n):
        ie = int(np.nanargmax(se[:, r]))
        iJ = int(np.argmax(ke[:, r]))
        L.append(f"| {r} | {f[r]:.1f} | {fd[r]:.1f} | {zeta[r]:.3f} | {dl.el_names[ie]} ({se[ie, r]*100:.0f} %) "
                 f"| {dl.node_names[iJ]} ({ke[iJ, r]*100:.0f} %) |")
    L += ["", "Sensitivity rule: d ln f_r / d ln k_e = SE_e,r / 2 and d ln f_r / d ln J_i = -KE_i,r / 2. "
          "A +10 % change of an element with 60 % strain energy shifts that mode by about +3 %.", "",
          "## Order crossings below 1600 Hz (rpm <= %.0f)" % inputs.RPM_MAX, "",
          "| mode | f [Hz] | order | rpm |", "|---:|---:|---:|---:|"]
    for r, fr, k, rpm in cross:
        if fr < 1600 and rpm > 1000:
            L.append(f"| {r} | {fr:.0f} | {k:g} | {rpm:.0f} |")
    L += ["", "## Torque transmissibility peaks (1 Nm on the crank pins, damped)", "",
          "| element | peak at [Hz] | peak gain [-] | static gain [-] |", "|---|---:|---:|---:|"]
    for nm, fp, ap, a0 in peaks:
        L.append(f"| {nm} | {fp:.1f} | {ap:.2f} | {a0:.2f} |")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
