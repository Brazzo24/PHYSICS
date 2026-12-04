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


def vec(x, fmt="{:.10g}"):
    return "{" + ", ".join(fmt.format(float(v)) for v in x) + "}"


def svec(x):
    return "{" + ", ".join(f'"{s}"' for s in x) + "}"


LIB = r'''
  connector Flange "Rotational flange: absolute angle (crank reference) and cut torque"
    Real phi(unit="rad");
    flow Real tau(unit="N.m");
  end Flange;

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

  model TorsionElement "Spring-damper; optional lash + end stop (same law as drivetorsion/transient.py)"
    parameter Real c(unit="N.m/rad") = 1e5 "Stiffness";
    parameter Real d(unit="N.m.s/rad") = 0 "Damping";
    parameter Boolean nonlinear = false "true: free play +-lash, end stop beyond +-phiStop";
    parameter Real lash(unit="rad") = 0 "Half free play";
    parameter Real phiStop(unit="rad") = 1e3 "Twist where the end stop starts";
    parameter Real cStop(unit="N.m/rad") = 0 "Additional stiffness of the end stop";
    Flange flange_a "input side";
    Flange flange_b "output side";
    Real delta(unit="rad") "Twist phi_a - phi_b";
    Real ddelta(unit="rad/s");
    Real tau(unit="N.m") "Transmitted torque (positive = drive)";
  equation
    delta = flange_a.phi - flange_b.phi;
    ddelta = der(delta);
    if nonlinear then
      tau = if delta > lash then max(0, c*(delta - lash) + cStop*max(0, delta - phiStop) + d*ddelta)
            elseif delta < -lash then min(0, c*(delta + lash) + cStop*min(0, delta + phiStop) + d*ddelta)
            else 0;
    else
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

  function smoothStep "0 -> 1 cosine ramp for x in [0,1]"
    input Real x;
    output Real y;
  algorithm
    y := if x <= 0 then 0 elseif x >= 1 then 1 else 0.5*(1 - cos(Modelica.Constants.pi*x));
  end smoothStep;
'''.replace("Modelica.Constants.pi", "3.14159265358979323846")


def driveline(dl):
    nl = np.zeros(dl.m, bool)
    lash = np.zeros(dl.m)
    pst = np.full(dl.m, 1e3)
    kst = np.zeros(dl.m)
    for e, p in dl.nl.items():
        nl[e], lash[e], pst[e], kst[e] = True, p["lash"], p["phi_stop"], p["k_stop"]
    exc = ", ".join(str(i) for i in inputs.EXC_NODES)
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
    parameter Real phiStop[nE](each unit="rad") = {vec(pst)};
    parameter Real cStop[nE](each unit="N.m/rad") = {vec(kst)};
    parameter Integer excNodes[:] = {{{exc}}} "crank pins, torque shared equally";
    parameter Integer crankNode = {inputs.CRANK_NODE} "angle for the order excitation";
    // manoeuvre
    parameter Real rpm0 = 5000 "initial speed of all nodes";
    parameter Real T0(unit="N.m") = -25 "torque before the step";
    parameter Real T1(unit="N.m") = 100 "torque after the step";
    parameter Real tInit(unit="s") = 0.2 "ramp-in time of T0 (from zero twist)";
    parameter Real tStep(unit="s") = 1.0;
    parameter Real tRamp(unit="s") = 0.02;
    parameter Real kp(unit="N.m.s/rad") = 100 "dyno speed control on the last node";
    parameter Real ord[{N_ORD}] = fill(0, {N_ORD}) "ripple orders";
    parameter Real amp[{N_ORD}](each unit="N.m") = fill(0, {N_ORD}) "ripple amplitudes (total, in phase on all pins)";
    final parameter Real w0(unit="rad/s") = rpm0*3.14159265358979323846/30;

    Inertia node[nN](J=Jn, dAbs=dNode, each w0=w0);
    TorsionElement el[nE](c=k, d=d, nonlinear={{isNL[i] and useNonlinear for i in 1:nE}}, lash=lash, phiStop=phiStop, cStop=cStop);
    TorqueSource pin[size(excNodes, 1)];
    TorqueSource load;
    Real Teng(unit="N.m") "engine torque (sum of all pins)";
    Real rampIn;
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
    rampIn = smoothStep(time/tInit);
    Teng = T0*rampIn + (T1 - T0)*smoothStep((time - tStep)/tRamp)
           + rampIn*sum(amp[i]*sin(ord[i]*node[crankNode].phi) for i in 1:{N_ORD});
    load.tau = -(T0*rampIn + kp*(node[nN].w - w0));
  end Driveline;
'''


def example(man):
    rip = sorted(man["ripple"].items())
    ords = [k for k, _ in rip] + [0.0] * (N_ORD - len(rip))
    amps = [a for _, a in rip] + [0.0] * (N_ORD - len(rip))
    mods = [f"rpm0={man['rpm0']:g}", f"T0={man['T0']:g}", f"T1={man['T1']:g}", f"tInit={man['t_init']:g}",
            f"tStep={man['t_step']:g}", f"tRamp={man['t_ramp']:g}", f"kp={man['kp']:g}",
            f"useNonlinear={'true' if man['nonlinear'] else 'false'}"]
    if rip:
        mods += [f"ord={vec(ords)}", f"amp={vec(amps)}"]
    n_int = int(round(man["t_end"] / man["dt_out"]))
    return f'''    model {man["name"]}
      extends Driveline({", ".join(mods)});
      annotation(experiment(StartTime=0, StopTime={man["t_end"]:g}, NumberOfIntervals={n_int}, Tolerance=1e-7, __OpenModelica_simulationFlags(s="dassl")));
    end {man["name"]};
'''


def main():
    os.makedirs(OUT, exist_ok=True)
    dl = model.build(inputs)
    mans = inputs.manoeuvres()
    txt = ('// GENERATED by export_modelica.py from inputs.py - edit inputs.py, not this file.\n'
           'package DrivelineTorsion "1D torsional driveline: inertia chain with linear and nonlinear (lash/stop) elements"\n'
           + LIB + driveline(dl)
           + '\n  package Examples\n' + "".join(example(m) for m in mans) + '  end Examples;\n'
           + 'end DrivelineTorsion;\n')
    with open(os.path.join(OUT, "DrivelineTorsion.mo"), "w") as fh:
        fh.write(txt)
    flt = r'time|Teng|el\\[[0-9]+\\]\\.tau|el\\[[0-9]+\\]\\.delta|node\\[[0-9]+\\]\\.w'
    mos = ['// Run with:  omc run_all.mos > omc_log.txt   (the log holds the timings; or open DrivelineTorsion.mo in OMEdit and simulate the Examples)',
           'loadFile("DrivelineTorsion.mo"); getErrorString();']
    for m in mans:
        mos.append(f'simulate(DrivelineTorsion.Examples.{m["name"]}, outputFormat="csv", variableFilter="{flt}"); getErrorString();')
    with open(os.path.join(OUT, "run_all.mos"), "w") as fh:
        fh.write("\n".join(mos) + "\n")
    print("wrote modelica/DrivelineTorsion.mo, modelica/run_all.mos")


if __name__ == "__main__":
    main()
