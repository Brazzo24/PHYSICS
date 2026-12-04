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
SHOW = ["Segment5", "Primary_Damper", "Chain", "RWD1", "Tyre_to_Ground"]


def save_csv(path, dl, r):
    head = ["time", "Teng"] + [f"tau_{n}" for n in dl.el_names] + [f"delta_{n}" for n in dl.el_names] \
        + [f"w_{n}" for n in dl.node_names]
    data = np.column_stack([r["t"], r["Teng"], r["tq"], r["delta"], r["w"]])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(np.round(data, 9))


def main():
    os.makedirs(OUT, exist_ok=True)
    dl = model.build(inputs)
    res, lines = {}, ["| manoeuvre | solver | CPU [s] | RHS evals | " + " | ".join(f"max {n} [Nm]" for n in SHOW) + " |",
                      "|---|---|---:|---:|" + "---:|" * len(SHOW)]
    for man in inputs.manoeuvres():
        sim = transient.Simulator(dl, man, inputs.EXC_NODES, inputs.CRANK_NODE)
        r = sim.run()
        res[man["name"]] = r
        save_csv(os.path.join(OUT, f"{man['name']}_python.csv"), dl, r)
        peaks = [np.max(np.abs(r["tq"][:, dl.el_index(n)])) for n in SHOW]
        lines.append(f"| {man['name']} | Radau | {r['cpu']:.2f} | {r['nfev']} | " + " | ".join(f"{p:.1f}" for p in peaks) + " |")
        print(lines[-1])
        win = (man["t_step"] - 0.1, man["t_step"] + 0.9)
        plots.transient([r], dl, SHOW, os.path.join(OUT, f"py_{man['name']}.png"),
                        f"{man['name']}: T {man['T0']:+.0f} -> {man['T1']:+.0f} Nm at {man['rpm0']:.0f} rpm "
                        f"({'lash + stops' if man['nonlinear'] else 'linear'})", t_window=win)
    # nonlinear vs linear tip-in
    a, b = res["TipIn"], res["TipInLinear"]
    a["label"], b["label"] = "nonlinear (lash + stops)", "linear k"
    plots.transient([a, b], dl, SHOW, os.path.join(OUT, "py_TipIn_nonlinear_vs_linear.png"),
                    "Tip-in: nonlinear soft elements vs. linear stiffness", t_window=(0.9, 1.9))
    sim = transient.Simulator(dl, inputs.manoeuvres()[0], inputs.EXC_NODES, inputs.CRANK_NODE)
    plots.characteristic(dl, sim.el_torque, [dl.el_names[e] for e in sorted(dl.nl)],
                         os.path.join(OUT, "nonlinear_characteristics.png"))
    with open(os.path.join(OUT, "timing_python.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
