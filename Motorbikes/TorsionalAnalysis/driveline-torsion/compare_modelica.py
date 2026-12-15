"""
compare_modelica.py - code-to-code check Python (Radau) vs OpenModelica (DASSL).
  1. python run_transient.py
  2. cd modelica && omc run_all.mos > omc_log.txt
  3. python compare_modelica.py   -> results/compare/ (overlay figures, comparison.md)
"""
import os
import re
import csv
import numpy as np
import inputs
from drivetorsion import model, modal, plots

HERE = os.path.dirname(os.path.abspath(__file__))
OMDIR = os.path.join(HERE, "modelica")
PYDIR = os.path.join(HERE, "results", "transient")
OUT = os.path.join(HERE, "results", "compare")
SHOW = ["RotSD2", "Primary_Damper", "Chain", "RWD1", "Tyre_to_Ground"]


def read_csv(path):
    with open(path) as fh:
        r = csv.reader(fh)
        head = [h.strip('"') for h in next(r)]
        d = np.array([[float(x) for x in row] for row in r])
    _, idx = np.unique(d[:, 0], return_index=True)          # drop duplicate event rows
    return {k: d[idx, i] for i, k in enumerate(head)}


def om_timings():
    txt = open(os.path.join(OMDIR, "omc_log.txt")).read()
    names = re.findall(r"Examples\.(\w+)_res\.csv", txt)
    tsim = [float(x) for x in re.findall(r"timeSimulation = ([0-9.eE+-]+)", txt)]
    ttot = [float(x) for x in re.findall(r"timeTotal = ([0-9.eE+-]+)", txt)]
    return {n: (s, t) for n, s, t in zip(names, tsim, ttot)}


def to_result(dl, D, om):
    if om:
        from export_modelica import ident                     # Modelica block names of the diagram
        tq = np.column_stack([D[f"{ident(n)}.tau"] for n in dl.el_names])
        de = np.column_stack([D[f"{ident(n)}.delta"] for n in dl.el_names])
        w = np.column_stack([D[f"{ident(n)}.w"] for n in dl.node_names])
    else:
        tq = np.column_stack([D[f"tau_{n}"] for n in dl.el_names])
        de = np.column_stack([D[f"delta_{n}"] for n in dl.el_names])
        w = np.column_stack([D[f"w_{n}"] for n in dl.node_names])
    return dict(t=D["time"], tq=tq, delta=de, w=w)


def shuffle_frequency(t, x, t0, t1):
    """Mean frequency from zero crossings of x - mean in [t0, t1]."""
    m = (t >= t0) & (t <= t1)
    y = x[m] - x[m][-1]
    s = np.where(np.diff(np.sign(y)) != 0)[0]
    if len(s) < 3:
        return np.nan
    tz = t[m][s]
    return 0.5 / np.mean(np.diff(tz))


def main():
    os.makedirs(OUT, exist_ok=True)
    dfull = model.build(inputs)
    f, Phi = modal.normal_modes(dfull)
    _, _, z = modal.damped_modes(dfull, Phi)
    dl = model.build_transient(inputs)
    tim = om_timings()
    pyt = {}
    for line in open(os.path.join(PYDIR, "timing_python.md")).read().splitlines()[2:]:
        c = [x.strip() for x in line.strip("|").split("|")]
        pyt[c[0]] = float(c[2])

    L = ["# Python (scipy Radau) vs OpenModelica 1.27 (DASSL)", "",
         "Both runs use rtol = 1e-7 and output every 0.2 ms, on the reduced transient chain (inputs.TRANSIENT_J_MIN). Differences are evaluated on the Python time grid.", "",
         "| manoeuvre | element | peak Python [Nm] | peak OM [Nm] | max abs diff [Nm] | RMS diff / RMS signal |",
         "|---|---|---:|---:|---:|---:|"]
    for man in inputs.manoeuvres():
        nm = man["name"]
        if not os.path.exists(os.path.join(PYDIR, f"{nm}_python.csv")):
            continue
        p = to_result(dl, read_csv(os.path.join(PYDIR, f"{nm}_python.csv")), False)
        o = to_result(dl, read_csv(os.path.join(OMDIR, f"DrivelineTorsion.Examples.{nm}_res.csv")), True)
        for el in SHOW:
            e = dl.el_index(el)
            yo = np.interp(p["t"], o["t"], o["tq"][:, e])
            yp = p["tq"][:, e]
            win = p["t"] > 0.5
            dif = yp[win] - yo[win]
            L.append(f"| {nm} | {el} | {np.abs(yp).max():.1f} | {np.abs(o['tq'][:, e]).max():.1f} | "
                     f"{np.abs(dif).max():.2f} | {np.sqrt(np.mean(dif**2))/np.sqrt(np.mean(yp[win]**2)):.1e} |")
        p["label"], o["label"] = "Python (Radau)", "OpenModelica (DASSL)"
        plots.transient([p, o], dl, SHOW, os.path.join(OUT, f"py_vs_om_{nm}.png"),
                        f"{nm}: Python vs OpenModelica",
                        t_window=(0.95, 1.6) if nm != "RunUp" else (0.0, man["t_end"]))

    L += ["", "## Run time", "",
          "| manoeuvre | Python Radau CPU [s] | OM simulation [s] | OM total incl. translate + compile [s] |",
          "|---|---:|---:|---:|"]
    for man in inputs.manoeuvres():
        nm = man["name"]
        s, t = tim.get(nm, (np.nan, np.nan))
        L.append(f"| {nm} | {pyt.get(nm, np.nan):.2f} | {s:.2f} | {t:.2f} |".replace("| nan |", "| (not run) |"))

    # linear transient vs modal: shuffle frequency after the tip-in
    p = to_result(dl, read_csv(os.path.join(PYDIR, "TipInLinear_python.csv")), False)
    o = to_result(dl, read_csv(os.path.join(OMDIR, "DrivelineTorsion.Examples.TipInLinear_res.csv")), True)
    e = dl.el_index("RWD1")
    fp = shuffle_frequency(p["t"], p["tq"][:, e], 1.10, 1.6)
    fo = shuffle_frequency(o["t"], o["tq"][:, e], 1.10, 1.6)
    L += ["", "## Linear transient vs. modal analysis", "",
          f"Ringing frequency of the RWD1 torque after the linear tip-in (zero crossings 1.1 to 1.6 s): "
          f"Python {fp:.2f} Hz, OpenModelica {fo:.2f} Hz. Modal analysis, mode 2: undamped {f[2]:.2f} Hz, "
          f"zeta {z[2]:.3f}, damped {f[2]*np.sqrt(1 - z[2]**2):.2f} Hz."]
    with open(os.path.join(OUT, "comparison.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
