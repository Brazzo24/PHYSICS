"""
export_modelica.py - writes modelica/DrivelineTorsion.mo and modelica/run_all.mos from inputs.py,
so Python and Modelica always run on the same data (inputs.py is the master).
    python export_modelica.py
The component library part of the package is fixed text below; only the data/examples are generated.
"""
import os
import numpy as np
import inputs
from drivetorsion import model

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "modelica")
N_ORD = 6          # fixed length of the ripple arrays (unused entries = 0)
N_T = 8            # fixed length of the torque table
N_W = 4            # fixed length of the speed table
PI = "3.14159265358979323846"


def vec(x, fmt="{:.10g}"):
    return "{" + ", ".join(fmt.format(float(v)) for v in x) + "}"


def svec(x):
    return "{" + ", ".join(f'"{s}"' for s in x) + "}"


def pad(pts, n):
    """Pad a (t, y) table to n points with flat segments after the end."""
    pts = [tuple(map(float, p)) for p in pts]
    if len(pts) > n:
        raise ValueError(f"table longer than {n}")
    while len(pts) < n:
        pts.append((pts[-1][0] + 100.0, pts[-1][1]))
    return [p[0] for p in pts], [p[1] for p in pts]


LIB = r'''
  connector Flange "Rotational flange: absolute angle (crank reference) and cut torque"
    Real phi(unit="rad");
    flow Real tau(unit="N.m");
  end Flange;

  function interp "Piecewise linear interpolation with linear extrapolation (= drivetorsion.transient.interp)"
    input Real x;
    input Real xs[:];
    input Real ys[size(xs, 1)];
    output Real y;
  protected
    Integer i = 1;
  algorithm
    for j in 2:size(xs, 1) - 1 loop
      if x >= xs[j] then
        i := j;
      end if;
    end for;
    y := ys[i] + (ys[i + 1] - ys[i])/(xs[i + 1] - xs[i])*(x - xs[i]);
  end interp;

  function slope "Slope of the active segment of interp"
    input Real x;
    input Real xs[:];
    input Real ys[size(xs, 1)];
    output Real s;
  protected
    Integer i = 1;
  algorithm
    for j in 2:size(xs, 1) - 1 loop
      if x >= xs[j] then
        i := j;
      end if;
    end for;
    s := (ys[i + 1] - ys[i])/(xs[i + 1] - xs[i]);
  end slope;

  model Inertia "Lumped inertia with optional absolute damping to ground"
    parameter Real J(unit="kg.m2") = 1;
    parameter Real dAbs(unit="N.m.s/rad") = 0;
    parameter Real w0(unit="rad/s") = 0 "Initial speed";
    Flange flange_a;
    Flange flange_b;
    Real phi(unit="rad", start=0, fixed=true);
    Real w(unit="rad/s", start=w0, fixed=true);
    Real a(unit="rad/s2");
  equation
    phi = flange_a.phi;
    phi = flange_b.phi;
    w = der(phi);
    a = der(w);
    J*a = flange_a.tau + flange_b.tau - dAbs*w;
  end Inertia;

  model TorsionElement "Linear spring-damper, lash element, or primary damper (same laws as drivetorsion/transient.py)"
    parameter Real c(unit="N.m/rad") = 1e5 "Stiffness (linear / lash element)";
    parameter Real d(unit="N.m.s/rad") = 0 "Viscous damping";
    parameter Boolean nonlinear = false "lash element: free play +-lash, end stop beyond +-phiStop";
    parameter Boolean isDamper = false "primary damper: table spring + bump stop + viscous + friction disc";
    parameter Real lash(unit="rad") = 0 "Half free play (lash element)";
    parameter Real phiStop(unit="rad") = 1e3 "Twist where the end stop / bump stop starts";
    parameter Real cStop(unit="N.m/rad") = 0 "Stiffness of the end stop / bump stop";
    parameter Integer nP = 5 "number of spring table points";
    parameter Real phiPts[nP](each unit="rad") = linspace(-1, 1, nP) "damper spring table: twist";
    parameter Real TPts[nP](each unit="N.m") = zeros(nP) "damper spring table: torque (sK = 1)";
    parameter Real sK = 1 "scale of the damper spring characteristic";
    parameter Real Tfric(unit="N.m") = 0 "friction disc torque";
    parameter Real phiPresl(unit="rad") = 1e-3 "pre-sliding twist of the friction disc";
    parameter Real wEps(unit="rad/s") = 0.01 "regularisation of |ddelta| in the friction law";
    Flange flange_a "input side";
    Flange flange_b "output side";
    Real delta(unit="rad") "Twist phi_a - phi_b";
    Real ddelta(unit="rad/s");
    Real tau(unit="N.m") "Transmitted torque (positive = drive)";
    Real Tf(unit="N.m", start=0, fixed=isDamper) "friction disc torque (damper only)";
  equation
    delta = flange_a.phi - flange_b.phi;
    ddelta = der(delta);
    if isDamper then
      der(Tf) = (Tfric*ddelta - sqrt(ddelta^2 + wEps^2)*Tf)/phiPresl;
      tau = sK*interp(delta, phiPts, TPts) + cStop*(max(0, delta - phiStop) + min(0, delta + phiStop))
            + d*ddelta + Tf;
    elseif nonlinear then
      Tf = 0;
      tau = if delta > lash then max(0, c*(delta - lash) + cStop*max(0, delta - phiStop) + d*ddelta)
            elseif delta < -lash then min(0, c*(delta + lash) + cStop*min(0, delta + phiStop) + d*ddelta)
            else 0;
    else
      Tf = 0;
      tau = c*delta + d*ddelta;
    end if;
    flange_a.tau = tau;
    flange_b.tau = -tau;
  end TorsionElement;

  model TorqueSource "Applies torque tau to the connected inertia"
    Flange flange;
    Real tau(unit="N.m");
  equation
    flange.tau = -tau;
  end TorqueSource;
'''


def driveline(dl, pd=None):
    pd = inputs.PRIMARY_DAMPER if pd is None else pd
    ipd = dl.el_index(pd["element"]) + 1
    nl = np.zeros(dl.m, bool)
    lash = np.zeros(dl.m)
    pst = np.full(dl.m, 1e3)
    kst = np.zeros(dl.m)
    for e, p in dl.nl.items():
        nl[e], lash[e], pst[e], kst[e] = True, p["lash"], p["phi_stop"], p["k_stop"]
    exc = ", ".join(str(dl.locate(inputs.NODES[i - 1][0]) + 1) for i in inputs.EXC_NODES)
    icr = dl.locate(inputs.NODES[inputs.CRANK_NODE - 1][0]) + 1
    tT, vT = pad([(0, 0), (1, 0)], N_T)
    tW, vW = pad([(0, 5000), (1, 5000)], N_W)
    return f'''
  model Driveline "1D torsional driveline, {dl.n} inertias / {dl.m} elements, referred to the crank (generated from inputs.py)"
    parameter Integer nN = {dl.n};
    parameter Integer nE = {dl.m};
    parameter String nodeNames[nN] = {svec(dl.node_names)};
    parameter String elementNames[nE] = {svec(dl.el_names)};
    parameter Real Jn[nN](each unit="kg.m2") = {vec(dl.J)};
    parameter Real dNode[nN](each unit="N.m.s/rad") = {vec(dl.c_node)};
    parameter Real k[nE](each unit="N.m/rad") = {vec(dl.k)};
    parameter Real d[nE](each unit="N.m.s/rad") = {vec(dl.c)};
    parameter Boolean isNL[nE] = {{{", ".join("true" if v else "false" for v in nl)}}};
    parameter Boolean useNonlinear = true "false: all elements linear (modal assumption)";
    parameter Real lash[nE](each unit="rad") = {vec(lash)};
    parameter Real phiStopNL[nE](each unit="rad") = {vec(pst)};
    parameter Real cStopNL[nE](each unit="N.m/rad") = {vec(kst)};
    // primary damper (element iPD)
    parameter Integer iPD = {ipd} "{pd['element']}";
    parameter Real pdPhi[{len(pd['phi_pts'])}](each unit="rad") = {vec(pd['phi_pts'])};
    parameter Real pdT[{len(pd['T_pts'])}](each unit="N.m") = {vec(pd['T_pts'])};
    parameter Real sK = {pd['sK']:g} "scale of the damper spring characteristic";
    parameter Real pdStop(unit="rad") = {pd['phi_stop']:.10g} "bump stop twist";
    parameter Real pdKStop(unit="N.m/rad") = {pd['k_stop']:.10g} "bump stop stiffness";
    parameter Real Tfric(unit="N.m") = {pd['T_fric']:g} "friction disc torque";
    parameter Real phiPresl(unit="rad") = {pd['phi_presl']:.10g} "friction disc pre-sliding twist";
    // excitation and manoeuvre
    parameter Integer excNodes[:] = {{{exc}}} "crank pins, torque shared equally";
    parameter Integer crankNode = {icr} "angle for the order excitation";
    parameter Real Tref(unit="N.m") = {inputs.ENGINE['T_max']:g} "torque at which the ripple amplitudes apply";
    parameter Real ef = 1 "engine torque factor (drive side)";
    parameter Real tT[{N_T}](each unit="s") = {vec(tT)} "engine torque table: time";
    parameter Real vT[{N_T}](each unit="N.m") = {vec(vT)} "engine torque table: baseline torque";
    parameter Real tW[{N_W}](each unit="s") = {vec(tW)} "speed table: time";
    parameter Real vW[{N_W}] = {vec(vW)} "speed table: rpm";
    parameter Real kp(unit="N.m.s/rad") = 100 "dyno speed control on the last node";
    parameter Real ord[{N_ORD}] = fill(0, {N_ORD}) "ripple orders";
    parameter Real amp[{N_ORD}](each unit="N.m") = fill(0, {N_ORD}) "ripple amplitudes at Tref (total, in phase)";
    final parameter Real Jsum = sum(Jn);

    Inertia node[nN](J=Jn, dAbs=dNode, each w0=vW[1]*{PI}/30);
    TorsionElement el[nE](c=k, d=d,
      nonlinear={{isNL[i] and useNonlinear for i in 1:nE}},
      isDamper={{i == iPD and useNonlinear for i in 1:nE}},
      lash=lash,
      phiStop={{if i == iPD then pdStop else phiStopNL[i] for i in 1:nE}},
      cStop={{if i == iPD then pdKStop else cStopNL[i] for i in 1:nE}},
      each nP={len(pd['phi_pts'])}, each phiPts=pdPhi, each TPts=pdT, each sK=sK,
      Tfric={{if i == iPD then Tfric else 0 for i in 1:nE}}, each phiPresl=phiPresl, each wEps={pd['w_eps']:g});
    TorqueSource pin[size(excNodes, 1)];
    TorqueSource load;
    Real Tbase(unit="N.m");
    Real Tprog(unit="N.m") "engine mean torque programme";
    Real Teng(unit="N.m") "engine torque incl. ripple (sum of all pins)";
    Real wRef(unit="rad/s");
  equation
    for i in 1:nE loop
      connect(node[i].flange_b, el[i].flange_a);
      connect(el[i].flange_b, node[i + 1].flange_a);
    end for;
    for j in 1:size(excNodes, 1) loop
      connect(pin[j].flange, node[excNodes[j]].flange_a);
      pin[j].tau = Teng/size(excNodes, 1);
    end for;
    connect(load.flange, node[nN].flange_b);
    Tbase = interp(time, tT, vT);
    Tprog = if Tbase > 0 then ef*Tbase else Tbase;
    Teng = Tprog + max(0, Tprog)/Tref*sum(amp[i]*sin(ord[i]*node[crankNode].phi) for i in 1:{N_ORD});
    wRef = interp(time, tW, vW)*{PI}/30;
    load.tau = Jsum*slope(time, tW, vW)*{PI}/30 - Tprog - kp*(node[nN].w - wRef);
  end Driveline;
'''


def example(man, extra=""):
    rip = sorted(man["ripple"].items())
    ords = [k for k, _ in rip] + [0.0] * (N_ORD - len(rip))
    amps = [a for _, a in rip] + [0.0] * (N_ORD - len(rip))
    tT, vT = pad(man["T_pts"], N_T)
    tW, vW = pad(man["rpm_pts"], N_W)
    mods = [f"ef={man['ef']:g}", f"tT={vec(tT)}", f"vT={vec(vT)}", f"tW={vec(tW)}", f"vW={vec(vW)}",
            f"kp={man['kp']:g}", f"useNonlinear={'true' if man['nonlinear'] else 'false'}",
            f"ord={vec(ords)}", f"amp={vec(amps)}"]
    n_int = int(round(man["t_end"] / man["dt_out"]))
    return f'''    model {man["name"]}{extra}
      extends Driveline({", ".join(mods)});
      annotation(experiment(StartTime=0, StopTime={man["t_end"]:g}, NumberOfIntervals={n_int}, Tolerance=1e-7, __OpenModelica_simulationFlags(s="dassl")));
    end {man["name"]}{extra};
'''


def main(dl=None, pd=None, pkg="DrivelineTorsion", note=""):
    """Write modelica/<pkg>.mo and modelica/run_<...>.mos. Default: the transient chain of inputs.py.
    dl/pd: a reduced model (drivetorsion.reduce) and its transformed damper law."""
    os.makedirs(OUT, exist_ok=True)
    dl = model.build_transient(inputs) if dl is None else dl
    mans = inputs.manoeuvres()
    txt = (f'// GENERATED by export_modelica.py from inputs.py - edit inputs.py, not this file.{(" " + note) if note else ""}\n'
           f'package {pkg} "1D torsional driveline: inertia chain with linear, lash and primary-damper elements"\n'
           + LIB + driveline(dl, pd)
           + '\n  package Examples "manoeuvres of inputs.manoeuvres(), baseline engine (ef = 1)"\n'
           + "".join(example(m) for m in mans) + '  end Examples;\n'
           + f'end {pkg};\n')
    with open(os.path.join(OUT, f"{pkg}.mo"), "w") as fh:
        fh.write(txt)
    ipd = dl.el_index(inputs.PRIMARY_DAMPER["element"]) + 1
    flt = r'time|Teng|el\\[[0-9]+\\]\\.tau|el\\[[0-9]+\\]\\.delta|el\\[IPD\\]\\.Tf|node\\[[0-9]+\\]\\.w'.replace("IPD", str(ipd))
    mos_name = "run_all.mos" if pkg == "DrivelineTorsion" else f"run_{pkg}.mos"
    mos = [f'// Run with:  omc {mos_name} > omc_log.txt   (the log holds the timings; or open {pkg}.mo in OMEdit)',
           f'loadFile("{pkg}.mo"); getErrorString();']
    for m in mans:
        mos.append(f'simulate({pkg}.Examples.{m["name"]}, outputFormat="csv", variableFilter="{flt}"); getErrorString();')
    with open(os.path.join(OUT, mos_name), "w") as fh:
        fh.write("\n".join(mos) + "\n")
    print(f"wrote modelica/{pkg}.mo, modelica/{mos_name}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:                     # python export_modelica.py <config> <method>, e.g. 5-mass centroid
        from drivetorsion import reduce as rd
        import run_reduction as rr
        cfg, meth = sys.argv[1], sys.argv[2]
        full = model.build(inputs)
        cuts = rr.CONFIGS[cfg] or [x[0] for x in rd.suggest_cuts(full, rr.F_SUGGEST)]
        tm = rd.dominant_modes(full, [inputs.PRIMARY_DAMPER["element"]])[0] if meth == "modal" else None
        dr, info = rd.reduce(full, cuts, meth, target_mode=tm, pd=inputs.PRIMARY_DAMPER)
        if not info["transient_ok"]:
            raise SystemExit(info["transient_note"])
        pkg = f"DrivelineTorsion_{cfg.replace('-', '')}_{meth}"
        main(dr, info["pd"], pkg, note=f"Reduced model {cfg} / {meth}, cuts: {', '.join(cuts)}.")
    else:
        main()
