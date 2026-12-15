within DrivelineTorsion;
model Driveline "1D torsional driveline, crank to wheel; all data comes from the four records"
  import Modelica.Units.SI;
  import Modelica.Constants.pi;
  import DrivelineTorsion.Data.Law;

  // ---- data (pick from the dropdowns, or modify fields, e.g. damper(sK=0.5)) ----
  replaceable parameter Data.Chains.V4Baseline chain constrainedby Data.Chain
    "inertias and elements" annotation (choicesAllMatching=true, Dialog(group="Data"));
  replaceable parameter Data.Dampers.Baseline damper constrainedby Data.Damper
    "primary damper law" annotation (choicesAllMatching=true, Dialog(group="Data"));
  replaceable parameter Data.Engines.V4FiringA engine constrainedby Data.Engine
    "engine excitation" annotation (choicesAllMatching=true, Dialog(group="Data"));
  replaceable parameter Data.Manoeuvres.TipIn man constrainedby Data.Manoeuvre
    "torque and speed programme" annotation (choicesAllMatching=true, Dialog(group="Data"));

  // ---- switches and scalars ----
  parameter Real ef = 1 "engine torque factor (drive side)" annotation (Dialog(group="Engine"));
  parameter Boolean useNonlinear = true "false: all elements linear (modal assumption)"
    annotation (Dialog(group="Switches"));
  parameter Boolean useRipple = true "false: mean torque only" annotation (Dialog(group="Switches"));
  parameter SI.RotationalDampingConstant kp = 100 "dyno speed control on the last node"
    annotation (Dialog(group="Dyno"));

  final parameter Integer nN = chain.nN;
  final parameter Integer nE = nN - 1;
  final parameter Integer nC = engine.nCyl;
  final parameter SI.Inertia Jsum = sum(chain.nodes.J);

  Components.Inertia node[nN](
    J=chain.nodes.J,
    dAbs=chain.nodes.dAbs,
    each w0=man.vW[1]*pi/30);
  Components.TorsionElement el[nE](
    law={if useNonlinear then chain.elements[i].law else Law.Linear for i in 1:nE},
    c=chain.elements.k,
    d=chain.elements.d,
    lash=chain.elements.lash,
    phiStop={if chain.elements[i].law == Law.PrimaryDamper then damper.phiStop
             else chain.elements[i].phiStop for i in 1:nE},
    cStop={if chain.elements[i].law == Law.PrimaryDamper then damper.kStop
           else chain.elements[i].kStop for i in 1:nE},
    each phiPts=damper.phiPts,
    each TPts=damper.TPts,
    each sK=damper.sK,
    Tfric={if chain.elements[i].law == Law.PrimaryDamper then damper.Tfric else 0 for i in 1:nE},
    each phiPresl=damper.phiPresl,
    each wEps=damper.wEps);
  Components.TorqueSource cyl[nC];
  Components.TorqueSource load;
  Modelica.Blocks.Tables.CombiTable1Ds excTable(
    tableOnFile=true,
    tableName=engine.tableName,
    fileName=engine.fileName,
    columns=2:1 + 4*nC*size(engine.orders, 1),
    smoothness=Modelica.Blocks.Types.Smoothness.LinearSegments,
    extrapolation=Modelica.Blocks.Types.Extrapolation.HoldLastPoint)
    "per-cylinder order phasors, linear in rpm";

  SI.Torque cylT[nC] "torque per cylinder";
  Real rpmNow "crank speed [rpm]";
  Real lf "gas load factor";
  Real s0 "ramp-in of the mass phasors";
  SI.Torque Tbase "torque programme from the manoeuvre table";
  SI.Torque Tprog "mean engine torque (drive side scaled by ef)";
  SI.Torque Teng "engine torque incl. ripple (sum of all cylinders)";
  SI.AngularVelocity wRef "dyno speed reference";
equation
  assert(size(chain.cylNode, 1) == nC, "chain.cylNode must have one entry per cylinder of the engine record");
  for i in 1:nE loop
    connect(node[i].flange_b, el[i].flange_a);
    connect(el[i].flange_b, node[i + 1].flange_a);
  end for;
  for c in 1:nC loop
    connect(cyl[c].flange, node[chain.cylNode[c]].flange_a);
    cyl[c].tau = cylT[c];
  end for;
  connect(load.flange, node[nN].flange_b);

  // engine: mean torque shared by the cylinders, plus the order ripple
  excTable.u = rpmNow;
  rpmNow = node[chain.crankNode].w*30/pi;
  lf = max(0, Tprog)/engine.Tref;
  s0 = min(1, time/engine.tInit);
  cylT = fill(Tprog/nC, nC) + (if useRipple then Functions.cylTorques(
    node[chain.crankNode].phi, lf, s0, engine.orders, excTable.y, nC) else zeros(nC));
  Tbase = Functions.interp(time, man.tT, man.vT);
  Tprog = if Tbase > 0 then ef*Tbase else Tbase;
  Teng = sum(cylT);

  // dyno at the wheel end: speed programme with feed-forward of the run-up
  wRef = Functions.interp(time, man.tW, man.vW)*pi/30;
  load.tau = Jsum*Functions.slope(time, man.tW, man.vW)*pi/30 - Tprog - kp*(node[nN].w - wRef);
end Driveline;
