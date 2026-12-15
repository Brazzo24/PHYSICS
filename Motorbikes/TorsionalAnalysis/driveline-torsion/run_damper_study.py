"""
run_damper_study.py - Primary damper design study: spring scale sK x friction-disc torque T_fric,
for the baseline engine (ef = 1.0) and the -10 % engine (ef = 0.9), over all nonlinear manoeuvres.

    python run_damper_study.py                 # OpenModelica backend (needs omc on PATH), ~20 min on 2 cores
    python run_damper_study.py --backend python   # same study with the Python model (much slower)
    python run_damper_study.py --plot-only     # re-plot from results/damper_study/study.csv

The study runs WITHOUT the bump stop (k_stop = 0): the peak twist is then the travel the damper would
need. Criterion: required travel over all manoeuvres <= phi_stop (no bump-stop contact), optionally
with a margin (MARGIN). Because the stop is not in the runs, the results hold for any stop angle:
change PRIMARY_DAMPER["phi_stop"] and re-plot with --plot-only.
Goal: the lowest sK that fulfils the criterion, for each T_fric.
"""
import os
import sys
import csv
import argparse
import subprocess
import itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import inputs
from drivetorsion import model, transient, modal

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "damper_study")
BUILD = os.path.join(OUT, "build")

SK = [0.4, 0.5, 0.6, 0.75, 1.0, 1.25]        # x PRIMARY_DAMPER table (77 Nm/deg = 4412 Nm/rad at 1.0)
TFRIC = [0.0, 15.0, 30.0, 45.0, 60.0]
EF = [1.0]
RUNUP_SK = [0.5, 1.0]   # run-up (long) only at these spring scales
MARGIN = 0.9            # design margin on the stop angle (shown as a second limit line)
T_EVAL = 0.25           # s, evaluate after the ramp-in
RUNUP_WIN = (0.6, 4.4)  # s, run-up window for the isolation metric
DESIGN = dict(sK=1.0, T_fric=30.0, ef=1.0)      # design point = current baseline (77 Nm/deg, 30 Nm)


def nonlinear_manoeuvres(ef):
    return [m for m in inputs.manoeuvres(ef) if m["nonlinear"]]


# ------------------------------------------------------------------------------------- metrics
def moving_average(x, n):
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


RPM_SPLIT = (7000.0, 8000.0)   # run-up: damper-mode crossings below / isolation band above


def envelope(x, dt, t_hp=0.1, t_env=0.05):
    """Amplitude envelope of the > 1/t_hp content: sqrt(2 * moving RMS over t_env)."""
    hp = x - moving_average(x, int(round(t_hp / dt)))
    return np.sqrt(2 * moving_average(hp ** 2, int(round(t_env / dt))))


def runup_rpm(t):
    m = [m for m in inputs.manoeuvres() if m["name"] == "RunUp"][0]
    return np.interp(t, [p[0] for p in m["rpm_pts"]], [p[1] for p in m["rpm_pts"]])


def metrics(name, t, dlt, tq_pd, tq_chain, dt):
    """Peak twist (both sides), peak torques; run-up: dynamic Chain torque (> 10 Hz) in two rpm bands."""
    m = t >= T_EVAL
    out = dict(dmax=np.rad2deg(dlt[m].max()), dmin=np.rad2deg(dlt[m].min()), Tpd=np.abs(tq_pd[m]).max(),
               Tchain=np.abs(tq_chain[m]).max(), chain_lo=np.nan, chain_hi=np.nan)
    if name == "RunUp":
        rpm = runup_rpm(t)
        env = envelope(tq_chain, dt)
        w = t >= RUNUP_WIN[0]
        out["chain_lo"] = env[w & (rpm <= RPM_SPLIT[0])].max()
        out["chain_hi"] = env[w & (rpm >= RPM_SPLIT[1])].mean()
    return out


# ------------------------------------------------------------------------------------- backends
def om_build(dl):
    """Compile one executable per manoeuvre (parameters are overridden at run time)."""
    os.makedirs(BUILD, exist_ok=True)
    from export_modelica import ident                          # Modelica block names of the diagram
    ipd, ich, n1 = ident(inputs.PRIMARY_DAMPER["element"]), ident("Chain"), ident(dl.node_names[0])
    flt = (f"time|engine\\\\.Teng|{n1}\\\\.w|{ipd}\\\\.delta|{ipd}\\\\.tau|{ipd}\\\\.Tf|{ich}\\\\.tau")
    lines = ['loadModel(Modelica, {"4.0.0"}); getErrorString();',
             'loadFile("../../../modelica/DrivelineTorsion/package.mo"); getErrorString();']
    for m in nonlinear_manoeuvres(1.0):
        lines.append(f'buildModel(DrivelineTorsion.Examples.{m["name"]}, outputFormat="csv", variableFilter="{flt}"); getErrorString();')
    with open(os.path.join(BUILD, "build.mos"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    r = subprocess.run(["omc", "build.mos"], cwd=BUILD, capture_output=True, text=True)
    if "Error:" in r.stdout.replace("Error: Curl", "").replace("Error: Failed to download", ""):
        print(r.stdout)
        raise RuntimeError("omc build failed")
    return ipd, ich


def om_case(args):
    name, sK, Tf, ef, ipd, ich, dt = args
    res = os.path.join(BUILD, f"res_{name}_{sK:g}_{Tf:g}_{ef:g}.csv")
    exe = os.path.join(BUILD, f"DrivelineTorsion.Examples.{name}")
    subprocess.run([exe, f"-override=Primary_Damper.damper.sK={sK},Primary_Damper.damper.Tfric={Tf},engine.ef={ef},Primary_Damper.damper.kStop=0", f"-r={res}", "-lv=-LOG_SUCCESS,-LOG_STDOUT"],
                   cwd=BUILD, capture_output=True, text=True, check=True)
    with open(res) as fh:
        head = [h.strip('"') for h in fh.readline().strip().split(",")]
    d = np.loadtxt(res, delimiter=",", skiprows=1)
    os.remove(res)
    _, idx = np.unique(d[:, 0], return_index=True)
    d = d[idx]
    col = lambda k: d[:, head.index(k)]
    t = col("time")
    tg = np.arange(t[0], t[-1], dt)                                            # equidistant for the filter
    g = lambda k: np.interp(tg, t, col(k))
    return (name, sK, Tf, ef), metrics(name, tg, g(f"{ipd}.delta"), g(f"{ipd}.tau"), g(f"{ich}.tau"), dt)


def om_series(name, override, keep=None):
    """Run one OM case and return all filtered columns (dict)."""
    res = os.path.join(BUILD, f"series_{name}_{abs(hash(override))}.csv")
    exe = os.path.join(BUILD, f"DrivelineTorsion.Examples.{name}")
    subprocess.run([exe, f"-override={override}", f"-r={res}", "-lv=-LOG_SUCCESS,-LOG_STDOUT"],
                   cwd=BUILD, capture_output=True, text=True, check=True)
    with open(res) as fh:
        head = [h.strip('"') for h in fh.readline().strip().split(",")]
    d = np.loadtxt(res, delimiter=",", skiprows=1)
    os.remove(res)
    _, idx = np.unique(d[:, 0], return_index=True)
    return {k: d[idx, i] for i, k in enumerate(head)}


def py_case(args):
    name, sK, Tf, ef, _, _, dt = args
    dl = model.build_transient(inputs)
    man = [m for m in nonlinear_manoeuvres(ef) if m["name"] == name][0]
    pd = dict(inputs.PRIMARY_DAMPER, sK=sK, T_fric=Tf, k_stop=0.0)
    r = transient.Simulator(dl, man, inputs, pd).run()
    ipd, ich = dl.el_index(pd["element"]), dl.el_index("Chain")
    return (name, sK, Tf, ef), metrics(name, r["t"], r["delta"][:, ipd], r["tq"][:, ipd], r["tq"][:, ich], dt)


def run_study(backend):
    dl = model.build_transient(inputs)
    names = [m["name"] for m in nonlinear_manoeuvres(1.0)]
    dt = inputs.manoeuvres()[0]["dt_out"]
    ipd = ich = None
    if backend == "om":
        ipd, ich = om_build(dl)
    rows = load() if os.path.exists(os.path.join(OUT, "study.csv")) else []
    rows = [r for r in rows if r["manoeuvre"] != "RunUp" or np.isfinite(r.get("chain_lo", np.nan))]
    done = {(r["manoeuvre"], r["sK"], r["T_fric"], r["ef"]) for r in rows}
    jobs = [(n, sK, Tf, ef, ipd, ich, dt) for ef, Tf, sK, n in itertools.product(EF, TFRIC, SK, names)
            if (n, sK, Tf, ef) not in done and (n != "RunUp" or sK in RUNUP_SK)]
    print(f"{len(done)} cases cached, {len(jobs)} to run")
    fn = om_case if backend == "om" else py_case
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        for i, (key, met) in enumerate(ex.map(fn, jobs)):
            rows.append(dict(zip(["manoeuvre", "sK", "T_fric", "ef"], key), **met))
            if i % 20 == 0:
                save(rows)                                     # checkpoint
                print(f"{i + 1}/{len(jobs)}", key, f"dmax {met['dmax']:.2f} dmin {met['dmin']:.2f}", flush=True)
    save(rows)


FIELDS = ["manoeuvre", "sK", "T_fric", "ef", "dmax", "dmin", "Tpd", "Tchain", "chain_lo", "chain_hi"]


def save(rows):
    rows = sorted(rows, key=lambda r: (-r["ef"], r["T_fric"], r["sK"], r["manoeuvre"]))
    with open(os.path.join(OUT, "study.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: r.get(k, np.nan) for k in FIELDS} for r in rows])


# ------------------------------------------------------------------------------------- analysis
def load():
    with open(os.path.join(OUT, "study.csv")) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in r:
            if k != "manoeuvre":
                r[k] = float(r[k])
    return rows


def grid(rows, ef, key, man=None, agg=np.max):
    """Array [T_fric x sK] of key (aggregated over manoeuvres) and the governing manoeuvre."""
    A = np.full((len(TFRIC), len(SK)), np.nan)
    G = np.empty((len(TFRIC), len(SK)), object)
    for i, Tf in enumerate(TFRIC):
        for j, sK in enumerate(SK):
            sel = [r for r in rows if r["ef"] == ef and r["T_fric"] == Tf and r["sK"] == sK
                   and (man is None or r["manoeuvre"] == man) and not np.isnan(r[key])]
            if sel:
                v = [r[key] for r in sel]
                A[i, j] = agg(v)
                G[i, j] = sel[int(np.argmax(v))]["manoeuvre"]
    return A, G


def min_sk(util, limit):
    """Smallest sK with utilisation <= limit (linear interpolation between grid points), per T_fric row."""
    out = []
    for row in util:
        ok = row <= limit
        if not ok.any():
            out.append(np.nan)
            continue
        j = int(np.argmax(ok))
        if j == 0 or not np.all(ok[j:]):
            out.append(SK[j] if j == 0 else np.nan)
            continue
        x0, x1, y0, y1 = SK[j - 1], SK[j], row[j - 1], row[j]
        out.append(x0 + (limit - y0) * (x1 - x0) / (y1 - y0))
    return np.array(out)


def damper_mode(sK, Tf):
    """Linear frequency of the mode governed by the primary damper (damper rate, friction sliding / locked)."""
    dl = model.build(inputs)
    e = dl.el_index(inputs.PRIMARY_DAMPER["element"])
    res = []
    for k_add in (0.0, Tf / inputs.PRIMARY_DAMPER["phi_presl"] if Tf > 0 else 0.0):
        dl.k[e] = inputs.PRIMARY_DAMPER["T_pts"][3] / inputs.PRIMARY_DAMPER["phi_pts"][3] * sK + k_add
        f, Phi = modal.normal_modes(dl)
        _, se, _ = modal.energy_distribution(dl, Phi)
        res.append(f[1 + int(np.nanargmax(se[e, 1:]))])
    return res


def analyse():
    from drivetorsion import plots
    import matplotlib.pyplot as plt
    rows = load()
    S = np.rad2deg(inputs.PRIMARY_DAMPER["phi_stop"])
    k1 = inputs.PRIMARY_DAMPER["T_pts"][3] / inputs.PRIMARY_DAMPER["phi_pts"][3]
    for r in rows:
        r["util"] = max(r["dmax"], -r["dmin"]) / S
    L = ["# Primary damper study", "",
         f"Bump stop at +-{S:.1f} deg. Spring: inputs.PRIMARY_DAMPER table x sK; rate at small twist "
         f"{k1:.0f} Nm/rad at sK = 1 ({k1 * np.pi / 180:.0f} Nm/deg). "
         f"Friction disc T_fric (Dahl, pre-sliding {np.rad2deg(inputs.PRIMARY_DAMPER['phi_presl']):.2f} deg). "
         f"Engine T_max = {inputs.ENGINE['T_max']:.0f} Nm x ef, coast {inputs.ENGINE['T_coast']:.0f} Nm.", "",
         "Runs without bump stop. Utilisation u = required travel (max |twist| over TipIn, TipOut, Quickshift, RunUp) / phi_stop; u > 1 means bump-stop contact.", ""]
    fig, axs = plt.subplots(1, len(EF), figsize=(7.5 * len(EF) + 1, 5.2), sharey=True, squeeze=False)
    axs = axs[0]
    msk = {}
    for ax, ef in zip(axs, EF):
        U, G = grid(rows, ef, "util")
        im = ax.imshow(U, cmap=plots.SEQ, vmin=0.5, vmax=1.3, aspect="auto", origin="lower")
        for (i, j), v in np.ndenumerate(U):
            ax.text(j, i, f"{v:.2f}\n{G[i, j][:5]}", ha="center", va="center", fontsize=7,
                    color="white" if v > 1.0 else plots.INK, fontweight="bold" if v > 1 else "normal")
        cs = ax.contour(U, levels=[MARGIN, 1.0], colors=[plots.SERIES[1], "#ec4647"], linewidths=[1.2, 2.0],
                        linestyles=["--", "-"])
        ax.clabel(cs, fmt={MARGIN: f"u = {MARGIN}", 1.0: "u = 1 (stop)"}, fontsize=7.5)
        ax.set_xticks(range(len(SK)))
        ax.set_xticklabels([f"{s:g}\n{s * k1:.0f}" for s in SK], fontsize=7.5)
        ax.set_yticks(range(len(TFRIC)))
        ax.set_yticklabels([f"{t:g}" for t in TFRIC])
        ax.set_xlabel("sK  /  damper rate [Nm/rad]")
        ax.grid(False)
        ax.set_title(f"Engine {ef * 100:.0f} % ({inputs.ENGINE['T_max'] * ef:.0f} Nm): utilisation and governing manoeuvre",
                     loc="left")
        msk[ef] = (min_sk(U, 1.0), min_sk(U, MARGIN))
    axs[0].set_ylabel("friction disc torque T_fric [Nm]")
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01).set_label("max |twist| / phi_stop")
    fig.savefig(os.path.join(OUT, "01_utilisation_map.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)

    # minimum stiffness vs friction
    fig, ax = plt.subplots(figsize=(9, 5))
    for c, ef in enumerate(EF):
        ax.plot(TFRIC, msk[ef][0] * k1, color=plots.SERIES[c], marker="o", ms=6, label=f"{ef * 100:.0f} % torque, u = 1")
        ax.plot(TFRIC, msk[ef][1] * k1, color=plots.SERIES[c], marker="o", ms=5, ls="--", mfc="white",
                label=f"{ef * 100:.0f} % torque, u = {MARGIN}")
    ax.axhline(k1, color=plots.INK2, lw=0.8, ls=":")
    ax.text(TFRIC[-1], k1, " sheet value", va="bottom", ha="right", fontsize=8, color=plots.INK2)
    ax.set_xlabel("friction disc torque T_fric [Nm]")
    ax.set_ylabel("minimum damper rate [Nm/rad]")
    ax.set_title("Lowest primary-damper stiffness without bump-stop contact", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "02_min_stiffness.png"), dpi=110)
    plt.close(fig)

    # per manoeuvre, one friction level
    Tsel = DESIGN["T_fric"]
    fig, axs = plt.subplots(1, len(EF), figsize=(7.5 * len(EF), 4.8), sharey=True, squeeze=False)
    axs = axs[0]
    names = ["TipIn", "TipOut", "Quickshift", "RunUp"]
    for ax, ef in zip(axs, EF):
        for c, n in enumerate(names):
            sel = sorted([r for r in rows if r["ef"] == ef and r["T_fric"] == Tsel and r["manoeuvre"] == n],
                         key=lambda r: r["sK"])
            x = [r["sK"] * k1 for r in sel]
            ax.plot(x, [r["dmax"] for r in sel], color=plots.SERIES[c], marker="o", ms=4, label=f"{n} (drive side)")
            ax.plot(x, [r["dmin"] for r in sel], color=plots.SERIES[c], marker="o", ms=4, ls="--", mfc="white",
                    label=f"{n} (coast side)")
        for s in (S, -S):
            ax.axhline(s, color="#ec4647", lw=1.5)
        ax.text(SK[-1] * k1, S, "bump stop ", color="#ec4647", ha="right", va="bottom", fontsize=8)
        ax.set_xlabel("damper rate [Nm/rad]")
        ax.set_title(f"Engine {ef * 100:.0f} %, T_fric = {Tsel:g} Nm: peak twist per manoeuvre", loc="left")
    axs[0].set_ylabel("primary damper twist [deg]")
    axs[-1].legend(fontsize=7.5, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "03_twist_per_manoeuvre.png"), dpi=110)
    plt.close(fig)

    # isolation (run-up): resonance band and isolation band
    fig, axs = plt.subplots(2, len(EF), figsize=(7.5 * len(EF) + 1, 8), sharex=True, squeeze=False)
    for col, ef in enumerate(EF):
        for row, (key, lab) in enumerate([("chain_lo", f"max below {RPM_SPLIT[0]:.0f} rpm (damper resonance)"),
                                          ("chain_hi", f"mean above {RPM_SPLIT[1]:.0f} rpm (isolation)")]):
            D, _ = grid(rows, ef, key, man="RunUp")
            ax = axs[row, col]
            for c, Tf in enumerate(TFRIC):
                ok = np.isfinite(D[c])
                ax.plot(np.array(SK)[ok] * k1, D[c][ok], color=plots.SERIES[c], marker="o", ms=4, label=f"T_fric {Tf:g} Nm")
            ax.set_title(f"Engine {ef * 100:.0f} %: Chain dynamic torque, {lab}", loc="left")
            ax.set_ylabel("amplitude [Nm]")
        axs[1, col].set_xlabel("damper rate [Nm/rad]")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(TFRIC), fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "04_isolation_runup.png"), dpi=110)
    plt.close(fig)

    # tables
    for ef in EF:
        U, G = grid(rows, ef, "util")
        L += [f"## Engine {ef * 100:.0f} % ({inputs.ENGINE['T_max'] * ef:.0f} Nm)", "",
              "| T_fric [Nm] | min rate, u = 1 [Nm/rad] | min rate, u = %.1f [Nm/rad] | "
              "damper mode at that rate: sliding / friction locked [Hz] | governing manoeuvre |" % MARGIN,
              "|---:|---:|---:|---|---|"]
        for i, Tf in enumerate(TFRIC):
            s1, s9 = msk[ef][0][i], msk[ef][1][i]
            fm = damper_mode(s1, Tf) if np.isfinite(s1) else [np.nan, np.nan]
            j = int(np.nanargmin(np.abs(np.array(SK) - (s1 if np.isfinite(s1) else SK[-1]))))
            L.append(f"| {Tf:g} | {s1 * k1:.0f} | {s9 * k1:.0f} | {fm[0]:.0f} / {fm[1]:.0f} | {G[i, j]} |")
        L.append("")
    L += ["## Minimum damper rate per manoeuvre (u = 1) [Nm/rad]", "",
          "Shows how much the governing manoeuvre costs; nan = not reached within the swept range, <= = already fulfilled at the lowest swept rate.", "",
          "| engine | T_fric [Nm] | " + " | ".join(names) + " |", "|---|---:|" + "---:|" * len(names)]
    for ef in EF:
        per = {n: min_sk(grid(rows, ef, "util", man=n)[0], 1.0) for n in names}
        for i, Tf in enumerate(TFRIC):
            L.append(f"| {ef * 100:.0f} % | {Tf:g} | " + " | ".join(
                ((f"<= {SK[0] * k1:.0f}" if per[n][i] == SK[0] else f"{per[n][i] * k1:.0f}")
                 if np.isfinite(per[n][i]) else "nan") for n in names) + " |")
    L.append("")
    if 0.9 in msk and 1.0 in msk:
        s1_100, s1_90 = msk[1.0][0], msk[0.9][0]
        L += ["## Effect of the -10 % engine", "",
              "| T_fric [Nm] | min rate 100 % [Nm/rad] | min rate 90 % [Nm/rad] | change |", "|---:|---:|---:|---:|"]
        for i, Tf in enumerate(TFRIC):
            L.append(f"| {Tf:g} | {s1_100[i] * k1:.0f} | {s1_90[i] * k1:.0f} | {(s1_90[i] / s1_100[i] - 1) * 100:+.1f} % |")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------- extra studies (OM)
QS_CUTS = list(np.round(np.arange(0.010, 0.0801, 0.010), 3))   # s, ignition-cut duration
QS_SK = [0.5, 1.0]
QS_ROBUST = (0.02, 0.08)       # s, realistic cut-duration range used for the robust minimum rate


def extras(design):
    """design: dict(sK, T_fric, ef) shown in the time-series figures."""
    from drivetorsion import plots
    import matplotlib.pyplot as plt
    dl = model.build_transient(inputs)
    ipd, ich = dl.el_index(inputs.PRIMARY_DAMPER["element"]) + 1, dl.el_index("Chain") + 1
    S = np.rad2deg(inputs.PRIMARY_DAMPER["phi_stop"])
    k1 = inputs.PRIMARY_DAMPER["T_pts"][3] / inputs.PRIMARY_DAMPER["phi_pts"][3]
    ef, Tf0 = design["ef"], design["T_fric"]

    # 1) quickshift: required travel vs ignition-cut duration
    qs = [m for m in inputs.manoeuvres() if m["name"] == "Quickshift"][0]
    t_cut0 = qs["T_pts"][3][0]
    rows = []
    qcsv = os.path.join(OUT, "quickshift_cut.csv")
    if os.path.exists(qcsv):                                   # cache
        with open(qcsv) as fh:
            rows = [(float(r["sK"]), float(r["cut_s"]), float(r["travel_deg"])) for r in csv.DictReader(fh)
                    if float(r["ef"]) == ef and float(r["T_fric"]) == Tf0]
    todo = [(a, b) for a, b in itertools.product(QS_SK, QS_CUTS)
            if not any(abs(r[0] - a) < 1e-9 and abs(r[1] - b) < 1e-9 for r in rows)]
    for sK, cut in todo:
        o = (f"Primary_Damper.damper.sK={sK},Primary_Damper.damper.Tfric={Tf0},engine.ef={ef},Primary_Damper.damper.kStop=0,man.tT[5]={t_cut0 + cut},man.tT[6]={t_cut0 + cut + 0.015}")
        d = om_series("Quickshift", o)
        m = d["time"] > T_EVAL
        rows.append((sK, cut, np.rad2deg(d[f"{ipd}.delta"][m].max())))
    rows = [r for r in rows if r[0] in QS_SK and any(abs(r[1] - c) < 1e-9 for c in QS_CUTS)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for c, sK in enumerate(QS_SK):
        r = [x for x in rows if x[0] == sK]
        ax.plot([x[1] * 1e3 for x in r], [x[2] for x in r], color=plots.SERIES[c], marker="o", ms=5,
                label=f"damper rate {sK * k1:.0f} Nm/rad")
    ax.axhline(S, color="#ec4647", lw=1.5)
    ax.text(QS_CUTS[-1] * 1e3, S, "bump stop ", color="#ec4647", ha="right", va="bottom", fontsize=8)
    ax.axvspan(QS_CUTS[0] * 1e3, QS_ROBUST[0] * 1e3, color="#e6e6e6", lw=0, zorder=0)
    ax.text(QS_CUTS[0] * 1e3 + 0.5, ax.get_ylim()[0], " outside the\n robust range", fontsize=7.5, va="bottom",
            color=plots.INK2)
    ax.set_xlabel("ignition-cut duration [ms]")
    ax.set_ylabel("required damper travel [deg]")
    ax.set_title(f"Quickshift: required travel vs. cut duration (engine {ef * 100:.0f} %, T_fric {Tf0:g} Nm)", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "05_quickshift_cut_duration.png"), dpi=110)
    plt.close(fig)
    with open(qcsv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ef", "T_fric", "sK", "stage1_rate_Nm_rad", "cut_s", "travel_deg"])
        w.writerows([(ef, Tf0, a, a * k1, b, c) for a, b, c in sorted(rows)])

    rob = [r for r in rows if QS_ROBUST[0] - 1e-9 <= r[1] <= QS_ROBUST[1] + 1e-9]
    worst = {sK: max(r[2] for r in rob if r[0] == sK) for sK in QS_SK}
    nom = {sK: [r[2] for r in rows if r[0] == sK and abs(r[1] - 0.04) < 1e-9][0] for sK in QS_SK}
    best = {sK: min(r[2] for r in rob if r[0] == sK) for sK in QS_SK}
    xs = np.array(QS_SK)
    ws = np.array([worst[x] for x in QS_SK])
    # travel ~ 1/k: interpolate 1/sK linearly in travel
    sk_rob = 1.0 / np.interp(S, ws[::-1], 1.0 / xs[::-1], left=np.nan, right=np.nan) if ws.min() <= S <= ws.max() else np.nan
    L = ["", f"## Quickshift: ignition-cut duration {QS_CUTS[0] * 1e3:.0f} to {QS_CUTS[-1] * 1e3:.0f} ms "
            f"(engine {ef * 100:.0f} %, T_fric {Tf0:g} Nm)", "",
         f"Best/worst over the realistic range {QS_ROBUST[0] * 1e3:.0f} to {QS_ROBUST[1] * 1e3:.0f} ms.", "",
         "| damper rate [Nm/rad] | travel at 40 ms [deg] | best cut [deg] | worst cut [deg] | worst cut duration [ms] |",
         "|---:|---:|---:|---:|---:|"]
    for sK in QS_SK:
        wc = [r for r in rob if r[0] == sK and r[2] == worst[sK]][0][1]
        L.append(f"| {sK * k1:.0f} | {nom[sK]:.2f} | {best[sK]:.2f} | {worst[sK]:.2f} | {wc * 1e3:.0f} |")
    L += ["", f"Minimum damper rate for the worst cut duration (no stop contact): {sk_rob * k1:.0f} Nm/rad"
          if np.isfinite(sk_rob) else "Minimum damper rate for the worst cut duration: outside the swept range."]
    with open(os.path.join(OUT, "summary.md"), "a") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))

    # 2) design point: time series with the bump stop active
    names = ["TipIn", "TipOut", "Quickshift", "RunUp"]
    fig, axs = plt.subplots(3, 4, figsize=(17, 8.5), sharex="col")
    for j, n in enumerate(names):
        d = om_series(n, f"Primary_Damper.damper.sK={design['sK']},Primary_Damper.damper.Tfric={Tf0},engine.ef={ef}")
        t = d["time"]
        win = (0.95, 1.35) if n != "RunUp" else (0.3, 4.4)
        x = t if n != "RunUp" else runup_rpm(t)
        m = (t >= win[0]) & (t <= win[1])
        axs[0, j].plot(x[m], np.rad2deg(d[f"{ipd}.delta"][m]), color=plots.SERIES[0], lw=1.2)
        for sgn in (1, -1):
            axs[0, j].axhline(sgn * S, color="#ec4647", lw=1.2)
        axs[1, j].plot(x[m], d[f"{ipd}.tau"][m], color=plots.SERIES[0], lw=1.0, label="damper torque")
        axs[1, j].plot(x[m], d["Teng"][m], color=plots.INK2, lw=0.8, label="engine torque")
        axs[2, j].plot(x[m], d[f"{ipd}.Tf"][m], color=plots.SERIES[1], lw=1.0)
        axs[0, j].set_title(n, loc="left")
        axs[2, j].set_xlabel("time [s]" if n != "RunUp" else "engine speed [rpm]")
    axs[0, 0].set_ylabel("damper twist [deg]")
    axs[1, 0].set_ylabel("torque [Nm]")
    axs[2, 0].set_ylabel("friction torque T_f [Nm]")
    axs[1, 0].legend(fontsize=8)
    fig.suptitle(f"Design point: damper rate {design['sK'] * k1:.0f} Nm/rad, T_fric {Tf0:g} Nm, engine {ef * 100:.0f} %, "
                 f"bump stop at +-{S:g} deg (active)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "06_design_point_timeseries.png"), dpi=110)
    plt.close(fig)

    # 3) run-up: dynamic chain torque vs rpm for several friction levels
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for c, Tf in enumerate([0.0, 30.0, 60.0]):
        d = om_series("RunUp", f"Primary_Damper.damper.sK={design['sK']},Primary_Damper.damper.Tfric={Tf},engine.ef={ef},Primary_Damper.damper.kStop=0")
        t = d["time"]
        tg = np.arange(t[0], t[-1], 2e-4)
        g = lambda k: np.interp(tg, t, d[k])
        rpm = runup_rpm(tg)
        m = (tg > RUNUP_WIN[0]) & (tg < RUNUP_WIN[1])
        axs[0].plot(rpm[m], envelope(g(f"{ich}.tau"), 2e-4)[m], color=plots.SERIES[c], lw=1.2,
                    label=f"T_fric {Tf:g} Nm")
        axs[1].plot(rpm[m], envelope(np.rad2deg(g(f"{ipd}.delta")), 2e-4)[m], color=plots.SERIES[c], lw=1.2)
    for ax in axs:
        ax.axvspan(RPM_SPLIT[0], RPM_SPLIT[1], color="#e6e6e6", lw=0, zorder=0)
    axs[0].set_ylabel("Chain dynamic torque\namplitude (> 10 Hz) [Nm]")
    axs[1].set_ylabel("damper twist oscillation\namplitude (> 10 Hz) [deg]")
    axs[1].set_xlabel("engine speed [rpm]")
    axs[0].legend(ncol=4, fontsize=8)
    axs[0].set_title(f"Run-up at full load: damper rate {design['sK'] * k1:.0f} Nm/rad, engine {ef * 100:.0f} %",
                     loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "07_runup_vs_rpm.png"), dpi=110)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["om", "python"], default="om")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.plot_only:
        run_study(a.backend)
    analyse()
    if a.backend == "om" and os.path.exists(os.path.join(BUILD, "DrivelineTorsion.Examples.RunUp")):
        extras(DESIGN)
