"""
run_upshift_study.py - upshift 4th -> 5th with clutch slip and dog engagement (OpenModelica, full chain).

Sensitivity of the primary damper load to the parameters that track data cannot give us directly:
    A  clutch slip torque TCap x dog free play          (16000 rpm, 40 ms cut)
    B  ignition-cut duration (33 .. 71 ms, measured) x dog free play   (TCap baseline)
    C  shift speed 12000 .. 20000 rpm                    (baseline parameters)
Every run is compared with the measured envelope: output-shaft torque up to 700 Nm, slip up to 3000 rpm.

    python run_upshift_study.py            -> results/upshift/ (study.csv, summary.md, figures)
    python run_upshift_study.py --plot-only
"""
import os
import sys
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import inputs
from export_modelica import ident

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "upshift")
BUILD = os.path.join(OUT, "build")
NAME = "Upshift45"
PD, CL, GB = ident(inputs.PRIMARY_DAMPER["element"]), ident(inputs.CLUTCH["element"]), ident(inputs.GEARBOX["element"])
CRANK, INPUT = "CrankPin1", "PrimaryShaft"
R_OUT = inputs.PRIMARY_RATIO * inputs.GEARBOX["ratios"][inputs.GEARBOX["ref_gear"]]   # crank -> output shaft speed
GAP_REF = inputs.PRIMARY_RATIO * inputs.GEARBOX["ratios"][inputs.GEARBOX["ref_gear"]]  # output angle = referred x this
N_PD = inputs.PRIMARY_DAMPER.get("ratio", 1.0)          # damper speed / crank speed
STOP = np.degrees(inputs.PRIMARY_DAMPER["phi_stop"]) * N_PD   # bump stop AT THE DAMPER (5 deg)
MEAS_T, MEAS_SLIP = 700.0, 3000.0

TCAP = [120.0, 150.0, 177.6, 220.0, 260.0, 1e4]         # 1e4 = clutch never slips; 177.6 = 370 Nm at the clutch
GAPS = [0.0, 5.0, 10.0, 15.0]                            # dog free play to each flank, deg at the output shaft
CUTS = [0.033, 0.040, 0.050, 0.060, 0.071]               # ignition-cut duration (measured range)
RPMS = [12000.0, 14000.0, 16000.0, 18000.0, 20000.0]
SKS = [0.75, 1.0, 1.25, 1.5, 2.0]                       # damper rate scale (set D)
FIELDS = ["set", "TCap", "gap", "cut", "rpm", "sK", "dmax", "dmin", "Tpd", "Tout", "Tout_f", "slip", "slip_neg",
          "t_dmax", "contacts"]


def cases():
    sh = inputs.SHIFT
    base = dict(TCap=inputs.CLUTCH["T_cap"], gap=10.0, cut=sh["t_cut"], rpm=16000.0, sK=1.0)
    out = []
    for T in TCAP:
        for g in GAPS:
            out.append(dict(base, set="A", TCap=T, gap=g))
    for c in CUTS:
        for g in GAPS:
            out.append(dict(base, set="B", cut=c, gap=g))
    for r in RPMS:
        out.append(dict(base, set="C", rpm=r))
    for sk in SKS:
        for g in (0.0, 10.0):
            out.append(dict(base, set="D", sK=sk, gap=g))
    return out


def build():
    os.makedirs(BUILD, exist_ok=True)
    flt = (f"time|{CRANK}\\\\.w|{INPUT}\\\\.w|{PD}\\\\.delta|{PD}\\\\.tau|{CL}\\\\.tau|{GB}\\\\.tau|engine\\\\.Teng")
    mos = ['loadModel(Modelica, {"4.0.0"}); getErrorString();',
           'loadFile("../../../modelica/DrivelineTorsion/package.mo"); getErrorString();',
           f'buildModel(DrivelineTorsion.Examples.{NAME}, outputFormat="csv", variableFilter="{flt}"); getErrorString();']
    with open(os.path.join(BUILD, "build.mos"), "w") as fh:
        fh.write("\n".join(mos) + "\n")
    subprocess.run(["omc", "build.mos"], cwd=BUILD, capture_output=True, text=True)
    if not os.path.exists(os.path.join(BUILD, f"DrivelineTorsion.Examples.{NAME}")):
        raise RuntimeError("omc build failed")


def overrides(c):
    sh = inputs.SHIFT
    t0 = sh["t0"]
    tcc = c.get("TCc", inputs.CLUTCH["T_cap_coast"] if c["TCap"] < 1e3 else 1e4)
    o = [f"{CL}.TCap={c['TCap']}", f"{CL}.TCapCoast={tcc}", f"{GB}.gap={np.radians(c['gap']) / GAP_REF}",
         f"man.tT[5]={t0 + c['cut']}", f"man.tT[6]={t0 + c['cut'] + sh['dt_on']}",
         f"man.vW[1]={c['rpm']}", f"man.vW[2]={c['rpm']}", f"w0={c['rpm'] * np.pi / 30}",
         f"{PD}.damper.sK={c.get('sK', 1.0)}"]
    if not c.get("stop", False):                      # sweep: no bump stop -> twist = travel the damper needs
        o.append(f"{PD}.damper.kStop=0")
    return ",".join(o)


def key(c):
    return f"{c['set']}_{c['TCap']:g}_{c['gap']:g}_{c['cut'] * 1000:g}_{c['rpm']:g}_{c.get('sK', 1.0):g}"


def smooth(x, t, win):
    n = max(1, int(round(win / np.median(np.diff(t)))))
    return np.convolve(x, np.ones(n) / n, mode="same")


def run_case(c, keep=False):
    res = os.path.join(BUILD, f"res_{key(c)}.csv")
    exe = os.path.join(BUILD, f"DrivelineTorsion.Examples.{NAME}")
    subprocess.run([exe, f"-override={overrides(c)}", f"-r={res}", "-lv=-LOG_SUCCESS,-LOG_STDOUT"],
                   cwd=BUILD, capture_output=True, text=True, check=True)
    with open(res) as fh:
        head = [h.strip('"') for h in fh.readline().strip().split(",")]
    d = np.loadtxt(res, delimiter=",", skiprows=1)
    if not keep:
        os.remove(res)
    _, idx = np.unique(d[:, 0], return_index=True)
    d = d[idx]
    col = lambda k: d[:, head.index(k)]
    t = col("time")
    tg = np.arange(t[0], t[-1], 1e-4)
    g = lambda k: np.interp(tg, t, col(k))
    t0 = inputs.SHIFT["t0"]
    m = (tg >= t0 - 0.05) & (tg <= t0 + 0.25)
    # damper twist and torque AT THE DAMPER (physical): angle x n, torque / n
    dl, tpd, tout = np.degrees(g(f"{PD}.delta")) * N_PD, g(f"{PD}.tau") / N_PD, g(f"{GB}.tau") / R_OUT
    slip = smooth((g(f"{CRANK}.w") - g(f"{INPUT}.w")) * 30 / np.pi, tg, 2e-3)     # 2 ms mean removes the ripple
    tout_f = smooth(tout, tg, 2e-3)                                               # ~250 Hz sensor bandwidth
    cont = np.abs(tout) > 1.0
    after = cont & (tg > t0 + inputs.SHIFT["t_eng"])
    n_cont = int(np.sum(np.diff(after.astype(int)) == 1))
    r = dict(c, dmax=dl[m].max(), dmin=dl[m].min(), Tpd=np.abs(tpd[m]).max(), Tout=tout[m].max(),
             Tout_f=tout_f[m].max(), slip=slip[m].max(), slip_neg=slip[m].min(),
             t_dmax=(tg[m][np.argmax(dl[m])] - t0) * 1000, contacts=n_cont)
    if keep:
        return r, dict(t=(tg - t0) * 1000, rpm_c=g(f"{CRANK}.w") * 30 / np.pi, rpm_i=g(f"{INPUT}.w") * 30 / np.pi,
                       dl=dl, tpd=tpd, tcl=g(f"{CL}.tau"), tout=tout, Teng=g("engine.Teng"))
    return r


def load():
    p = os.path.join(OUT, "study.csv")
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        r = {k: (v if k == "set" else float(v)) for k, v in r.items()}
        out[key(r)] = r
    return out


def save(done):
    with open(os.path.join(OUT, "study.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in done.values():
            w.writerow(r)


# ------------------------------------------------------------------------------------------- figures
def fig_timeseries(path):
    base = dict(set="X", TCap=inputs.CLUTCH["T_cap"], gap=10.0, cut=inputs.SHIFT["t_cut"], rpm=16000.0, sK=1.0)
    base = dict(base, stop=True)                      # time series with the bump stop active
    runs = [(f"anti-hopping clutch {base['TCap']:.0f} / {inputs.CLUTCH['T_cap_coast']:.1f} Nm", base),
            (f"no anti-hopping ({base['TCap']:.0f} Nm both ways)", dict(base, TCc=base["TCap"])),
            ("clutch never slips", dict(base, TCap=1e4))]
    data = [(lab, run_case(c, keep=True)[1]) for lab, c in runs]
    fig, ax = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    cols = ["#1f77b4", "#d62728", "#2ca02c"]
    for (lab, d), col in zip(data, cols):
        m = (d["t"] > -10) & (d["t"] < 150)
        ax[0].plot(d["t"][m], d["rpm_c"][m] - d["rpm_i"][m], color=col, lw=0.8, label=lab)
        ax[1].plot(d["t"][m], d["tcl"][m], color=col, lw=0.8, label=lab)
        ax[2].plot(d["t"][m], d["dl"][m], color=col, lw=0.9, label=lab)
        ax[3].plot(d["t"][m], d["tout"][m], color=col, lw=0.7, label=lab)
    ax[0].set_ylabel("crank - input shaft [rpm]")
    ax[1].set_ylabel("clutch torque [Nm at crank]")
    ax[2].set_ylabel("primary damper twist\nat the damper [deg]")
    for s in (STOP, -STOP):
        ax[2].axhline(s, color="k", ls="--", lw=0.8)
    ax[3].axhline(MEAS_T, color="k", ls=":", lw=0.8)
    ax[3].text(145, MEAS_T + 30, "measured max 700 Nm", ha="right", fontsize=8)
    ax[3].set_ylabel("output-shaft torque [Nm]")
    ax[3].set_xlabel("time after ignition cut [ms]")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper right")
    d0 = data[0][1]
    m = (d0["t"] > -10) & (d0["t"] < 150)
    ax2 = ax[0].twinx()
    ax2.plot(d0["t"][m], d0["rpm_c"][m], color="0.6", lw=0.6)
    ax2.set_ylabel("crank speed [rpm] (grey, anti-hopping case)", color="0.5", fontsize=8)
    fig.suptitle("Upshift 4th -> 5th at 16000 rpm, 40 ms ignition cut, dog free play +-10 deg", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def fig_maps(done, path):
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
    A = [r for r in done.values() if r["set"] == "A"]
    for g, col in zip(GAPS, ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]):
        rs = sorted([r for r in A if r["gap"] == g], key=lambda r: r["TCap"])
        x = [r["TCap"] if r["TCap"] < 1e3 else 600 for r in rs]
        ax[0].plot(x, [r["dmax"] for r in rs], "o-", color=col, label=f"dog free play +-{g:g} deg")
    ax[0].axhline(STOP, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("clutch slip torque TCap [Nm at crank]   (600 = never slips)")
    ax[0].set_ylabel("max damper twist at the damper [deg]")
    ax[0].set_title("A: clutch slip torque (16000 rpm, 40 ms cut)")
    B = [r for r in done.values() if r["set"] == "B"]
    for g, col in zip(GAPS, ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]):
        rs = sorted([r for r in B if r["gap"] == g], key=lambda r: r["cut"])
        ax[1].plot([r["cut"] * 1000 for r in rs], [r["dmax"] for r in rs], "o-", color=col, label=f"+-{g:g} deg")
    ax[1].axhline(STOP, color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("ignition-cut duration [ms]")
    ax[1].set_title(f"B: cut duration (TCap {inputs.CLUTCH['T_cap']:g} Nm, 16000 rpm)")
    C = sorted([r for r in done.values() if r["set"] == "C"], key=lambda r: r["rpm"])
    ax[2].plot([r["rpm"] for r in C], [r["dmax"] for r in C], "o-", color="k", label="damper twist")
    ax[2].axhline(STOP, color="k", ls="--", lw=0.8)
    ax[2].set_xlabel("shift speed [rpm]")
    ax[2].set_title("C: shift speed (baseline parameters)")
    a2 = ax[2].twinx()
    a2.plot([r["rpm"] for r in C], [r["slip"] for r in C], "s--", color="#9467bd", label="max slip")
    a2.set_ylabel("max slip crank - input [rpm]", color="#9467bd")
    D = [r for r in done.values() if r["set"] == "D"]
    k0 = inputs.PRIMARY_DAMPER_PHYS["k_drive"] * np.pi / 180
    for g, col in zip((0.0, 10.0), ["#2ca02c", "#ff7f0e"]):
        rs = sorted([r for r in D if r["gap"] == g], key=lambda r: r["sK"])
        ax[3].plot([k0 * r["sK"] for r in rs], [r["dmax"] for r in rs], "o-", color=col, label=f"drive side, play +-{g:g} deg")
        ax[3].plot([k0 * r["sK"] for r in rs], [-r["dmin"] for r in rs], "s:", color=col, label=f"coast side (abs), play +-{g:g} deg")
    ax[3].axhline(STOP, color="k", ls="--", lw=0.8)
    ax[3].set_xlabel("damper rate, drive side [Nm/deg at the damper] (coast side scaled alike)")
    ax[3].set_title(f"D: damper rate (TCap {inputs.CLUTCH['T_cap']:g} Nm, 16000 rpm, 40 ms)")
    ax[3].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8, title="dog free play")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def summary(done):
    rows = sorted(done.values(), key=lambda r: (r["set"], r["TCap"], r.get("sK", 1.0), r["gap"], r["cut"], r["rpm"]))
    L = ["# Upshift 4th -> 5th: sensitivity of the primary damper load", "",
         f"Full chain, OpenModelica. Damper 77 / 37 Nm/deg, friction {inputs.PRIMARY_DAMPER_PHYS['T_fric']:g} Nm, "
         f"bump stop +-{STOP:g} deg - all AT THE DAMPER (basket speed); twist and damper torque below are at the damper "
         f"(model is crank-referred: twist x {N_PD:g}, torque / {N_PD:g}). **Sweep runs without the bump stop: the twist is "
         f"the travel the damper would need** (> {STOP:g} deg = stop contact). "
         f"Output-shaft torque is physical (referred torque / {R_OUT:.3f}); `Tout_f` is its 2 ms moving mean "
         f"(~250 Hz sensor bandwidth). Slip = crank - input shaft speed (normalised), 2 ms mean.", "",
         "| set | TCap [Nm crank] | dog play [deg] | cut [ms] | rpm | damper rate x | damper max [deg] | damper min [deg] | "
         "damper torque [Nm] | output shaft max [Nm] | (2 ms mean) | slip max [rpm] | slip min [rpm] | dog contacts |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        tcap = "no slip" if r["TCap"] > 1e3 else f"{r['TCap']:.0f}"
        L.append(f"| {r['set']} | {tcap} | "
                 f"{r['gap']:g} | {r['cut'] * 1000:.0f} | {r['rpm']:.0f} | {r.get('sK', 1.0):g} | {r['dmax']:.2f} | {r['dmin']:.2f} | {r['Tpd']:.0f} | "
                 f"{r['Tout']:.0f} | {r['Tout_f']:.0f} | {r['slip']:.0f} | {r['slip_neg']:.0f} | {r['contacts']:.0f} |")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    done = load()
    if "--plot-only" not in sys.argv:
        build()
        todo = [c for c in cases() if key(c) not in done]
        print(f"{len(todo)} cases to run")
        with ThreadPoolExecutor(max_workers=2) as ex:
            for i, r in enumerate(ex.map(run_case, todo)):
                done[key(r)] = r
                print(i + 1, key(r), f"damper {r['dmax']:.2f} deg, out {r['Tout']:.0f} Nm, slip {r['slip']:.0f} rpm",
                      flush=True)
                if (i + 1) % 5 == 0:
                    save(done)
        save(done)
        fig_timeseries(os.path.join(OUT, "01_upshift_timeseries.png"))
    fig_maps(done, os.path.join(OUT, "02_upshift_sensitivity.png"))
    summary(done)


if __name__ == "__main__":
    main()
