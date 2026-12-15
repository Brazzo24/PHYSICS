"""
run_transient.py - Python time-domain simulation of the manoeuvres in inputs.manoeuvres().
    python run_transient.py            -> results/transient/  (<name>_python.csv, figures, timing)
"""
import os
import csv
import numpy as np
import inputs
from drivetorsion import model, transient, plots

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "transient")
SHOW = ["RotSD2", "Primary_Damper", "Chain", "RWD1", "Tyre_to_Ground"]


def save_csv(path, dl, r):
    head = ["time", "Teng", "Tf_PD"] + [f"tau_{n}" for n in dl.el_names] + [f"delta_{n}" for n in dl.el_names] \
        + [f"w_{n}" for n in dl.node_names]
    data = np.column_stack([r["t"], r["Teng"], r["Tf"], r["tq"], r["delta"], r["w"]])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(np.round(data, 9))


def main():
    os.makedirs(OUT, exist_ok=True)
    dl = model.build_transient(inputs)
    res, lines = {}, ["| manoeuvre | solver | CPU [s] | RHS evals | " + " | ".join(f"max {n} [Nm]" for n in SHOW) + " |",
                      "|---|---|---:|---:|" + "---:|" * len(SHOW)]
    import sys
    only = sys.argv[1:]                       # optional: names of manoeuvres to run
    for man in inputs.manoeuvres():
        if only and man["name"] not in only:
            continue
        sim = transient.Simulator(dl, man, inputs)
        r = sim.run()
        res[man["name"]] = r
        save_csv(os.path.join(OUT, f"{man['name']}_python.csv"), dl, r)
        peaks = [np.max(np.abs(r["tq"][:, dl.el_index(n)])) for n in SHOW]
        lines.append(f"| {man['name']} | Radau | {r['cpu']:.2f} | {r['nfev']} | " + " | ".join(f"{p:.1f}" for p in peaks) + " |")
        print(lines[-1])
        win = (0.9, 1.9) if man["name"] != "RunUp" else (0.0, man["t_end"])
        plots.transient([r], dl, SHOW, os.path.join(OUT, f"py_{man['name']}.png"),
                        f"{man['name']} ({'nonlinear' if man['nonlinear'] else 'linear'}), engine torque "
                        f"{inputs.ENGINE['T_max']:.0f} Nm", t_window=win)
    # nonlinear vs linear tip-in
    if "TipIn" not in res or "TipInLinear" not in res:
        write_timing(lines)
        return
    a, b = res["TipIn"], res["TipInLinear"]
    a["label"], b["label"] = "nonlinear (lash + stops)", "linear k"
    plots.transient([a, b], dl, SHOW, os.path.join(OUT, "py_TipIn_nonlinear_vs_linear.png"),
                    "Tip-in: nonlinear soft elements vs. linear stiffness", t_window=(0.9, 1.9))
    sim = transient.Simulator(dl, inputs.manoeuvres()[0], inputs)
    plots.characteristic(dl, sim, os.path.join(OUT, "nonlinear_characteristics.png"))
    write_timing(lines)


def write_timing(lines):
    """Merge the new rows into timing_python.md (rows of manoeuvres not run now are kept)."""
    p = os.path.join(OUT, "timing_python.md")
    rows = {}
    if os.path.exists(p):
        for ln in open(p).read().splitlines()[2:]:
            rows[ln.split("|")[1].strip()] = ln
    for ln in lines[2:]:
        rows[ln.split("|")[1].strip()] = ln
    with open(p, "w") as fh:
        fh.write("\n".join(lines[:2] + list(rows.values())) + "\n")


if __name__ == "__main__":
    main()
