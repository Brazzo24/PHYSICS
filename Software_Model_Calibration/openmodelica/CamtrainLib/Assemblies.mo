within CamtrainLib;
package Assemblies "Physical sub-groups: crank gear, step shaft / idler, camshaft, gear mesh pair, complete bank"
  extends GearMeshBenchmark.Icons.Package;
  import C = GearMeshBenchmark.Components;

  model CrankGear "Crankshaft with crank gear: imposed crank motion (optional irregularity) through a drive spring, elastic main bearings"
    extends Interfaces.PartialShaftAssembly(final ratio=1);
    parameter Data.CrankData data;
    Sources.CrankDrive drive(orders=data.irrOrders, amps=data.irrAmps, phases=data.irrPhases) annotation (Placement(transformation(extent={{-90,40},{-70,60}})));
    C.TorsionSpringDamper driveSpring(k=data.kDrive, d=data.dDrive) annotation (Placement(transformation(extent={{-50,40},{-30,60}})));
    C.Body crank(m=data.m, J=data.J, w0=env.Omega) annotation (Placement(transformation(extent={{-10,40},{10,60}})));
    C.SpringDamper2D mainBearings(kx=data.kSupport, dx=data.dSupport) annotation (Placement(transformation(extent={{-50,-10},{-30,10}})));
    C.Fixed housing annotation (Placement(transformation(extent={{-90,-10},{-70,10}})));
  equation
    connect(drive.frame, driveSpring.frame_a) annotation (Line(points={{-70,50},{-50,50}}));
    connect(driveSpring.frame_b, crank.frame) annotation (Line(points={{-30,50},{0,50}}));
    connect(housing.frame, mainBearings.frame_a) annotation (Line(points={{-80,0},{-50,0}}));
    connect(mainBearings.frame_b, crank.frame) annotation (Line(points={{-30,0},{0,50}}));
    connect(crank.frame, gearFrame) annotation (Line(points={{0,50},{0,-100}}));
  end CrankGear;

  model IdlerShaft "Step shaft or idler: gear(s) on a bearing with clearance, fixed pin, pin ends in Block/Case tables (Stage 2 pattern)"
    extends Interfaces.PartialShaftAssembly;
    parameter Data.IdlerData data;
    final parameter Real A_pin(unit="m2") = pi/4*(data.pin.dAo^2 - data.pin.dAi^2);
    C.Body gear(m=data.m, J=data.J, w0=ratio*env.Omega) annotation (Placement(transformation(extent={{60,-50},{80,-30}})));
    C.RadialBearingClearance bearing(k=env.kBearingScale*data.bearing.k, c=data.bearing.c, clr=env.playScale*data.bearing.clr,
      mu=data.bearing.mu, dFric=data.bearing.dFric) annotation (Placement(transformation(extent={{20,-50},{40,-30}})));
    C.ShaftCondensed pin(dAo=data.pin.dAo, dAi=data.pin.dAi, L1=data.pin.L1, L2=data.pin.L2, E=data.pin.E, cBend=data.pin.cBend) annotation (Placement(transformation(extent={{-10,30},{10,50}})));
    C.PointMass pinBlock(m=data.pin.rho*A_pin*data.pin.L1/2) annotation (Placement(transformation(extent={{-60,30},{-40,50}})));
    C.PointMass pinMid(m=data.pin.rho*A_pin*(data.pin.L1 + data.pin.L2)/2) annotation (Placement(transformation(extent={{-10,-10},{10,10}})));
    C.PointMass pinCase(m=data.pin.rho*A_pin*data.pin.L2/2) annotation (Placement(transformation(extent={{40,30},{60,50}})));
    C.NonlinearSupport2D supBlock(tabX=data.support.tabBlock, tabY=data.support.tabBlock) annotation (Placement(transformation(extent={{-60,-10},{-40,10}})));
    C.NonlinearSupport2D supCase(tabX=data.support.tabCase, tabY=data.support.tabCase) annotation (Placement(transformation(extent={{40,-10},{60,10}})));
  equation
    connect(gear.frame, gearFrame) annotation (Line(points={{70,-40},{0,-100}}));
    connect(bearing.frame_b, gear.frame) annotation (Line(points={{40,-40},{70,-40}}));
    connect(bearing.frame_a, pinMid.frame) annotation (Line(points={{20,-40},{0,0}}));
    connect(pin.frame_m, pinMid.frame) annotation (Line(points={{0,30},{0,0}}));
    connect(pin.frame_a, pinBlock.frame) annotation (Line(points={{-10,40},{-50,40}}));
    connect(pin.frame_b, pinCase.frame) annotation (Line(points={{10,40},{50,40}}));
    connect(supBlock.frame, pinBlock.frame) annotation (Line(points={{-50,10},{-50,40}}));
    connect(supCase.frame, pinCase.frame) annotation (Line(points={{50,10},{50,40}}));
  end IdlerShaft;

  model Camshaft "Camshaft: gear-end and lobe-end inertia coupled by camshaft torsion, journal bearing with clearance at the gear plane, cam torque on the lobes"
    extends Interfaces.PartialShaftAssembly;
    parameter Data.CamshaftData data;
    C.Body gear(m=data.m, J=data.gearShare*data.J, w0=ratio*env.Omega) annotation (Placement(transformation(extent={{-10,-60},{10,-40}})));
    C.Body lobes(m=data.m, J=(1 - data.gearShare)*data.J, w0=ratio*env.Omega) annotation (Placement(transformation(extent={{65,-60},{85,-40}})));
    C.TorsionSpringDamper torsion(k=data.kTorsion, d=data.dTorsion) annotation (Placement(transformation(extent={{30,-60},{50,-40}})));
    C.RadialBearingClearance bearing(k=env.kBearingScale*data.bearing.k, c=data.bearing.c, clr=env.playScale*data.bearing.clr,
      mu=data.bearing.mu, dFric=data.bearing.dFric) annotation (Placement(transformation(extent={{-50,-60},{-30,-40}})));
    C.Fixed head annotation (Placement(transformation(extent={{-85,-60},{-65,-40}})));
    C.SpringDamper2D lobeBearings(kx=data.kLobeSupport, dx=data.dLobeSupport) annotation (Placement(transformation(extent={{30,0},{50,20}})));
    C.Fixed head2 annotation (Placement(transformation(extent={{-5,0},{15,20}})));
    Sources.CamTorque load(data=data.load, ratio=ratio) annotation (Placement(transformation(extent={{65,-20},{85,0}})));
  equation
    connect(gear.frame, gearFrame) annotation (Line(points={{0,-50},{0,-100}}));
    connect(head.frame, bearing.frame_a) annotation (Line(points={{-75,-50},{-50,-50}}));
    connect(bearing.frame_b, gear.frame) annotation (Line(points={{-30,-50},{0,-50}}));
    connect(gear.frame, torsion.frame_a) annotation (Line(points={{0,-50},{30,-50}}));
    connect(torsion.frame_b, lobes.frame) annotation (Line(points={{50,-50},{75,-50}}));
    connect(head2.frame, lobeBearings.frame_a) annotation (Line(points={{5,10},{30,10}}));
    connect(lobeBearings.frame_b, lobes.frame) annotation (Line(points={{50,10},{75,-50}}));
    connect(load.frame, lobes.frame) annotation (Line(points={{65,-10},{75,-50}}));
  end Camshaft;

  model MeshPair "Gear mesh between two shafts; geometry from the shaft positions, tooth counts and contact data from MeshData"
    outer Environment env;
    parameter Data.MeshData data;
    parameter Real pA[2](each unit="m") "centre of gear a {drawing Y, drawing Z}";
    parameter Real pB[2](each unit="m") "centre of gear b {drawing Y, drawing Z}";
    final parameter Real a(unit="m", displayUnit="mm") = sqrt((pB[1] - pA[1])^2 + (pB[2] - pA[2])^2) "operating centre distance";
    final parameter Real m_op(unit="m", displayUnit="mm") = 2*a/(data.z_a + data.z_b) "operating module (information)";
    final parameter Real i_ab = data.z_b/data.z_a "ratio n_a / n_b";
    GearMeshBenchmark.Frame frame_a "gear a" annotation (Placement(transformation(extent={{-110,-10},{-90,10}})));
    GearMeshBenchmark.Frame frame_b "gear b" annotation (Placement(transformation(extent={{90,-10},{110,10}})));
    C.GearMesh2D mesh(k=env.kMeshScale*data.k, c=env.cMeshScale*data.c, jn=env.playScale*data.jn + (1 - env.playScale)*env.jnClosed,
      gapSplit=data.gapSplit, alpha_deg=data.alpha_deg, z1=data.z_a, z2=data.z_b, a=a, xb=pB[1] - pA[1], yb=pB[2] - pA[2]) annotation (Placement(transformation(extent={{-10,-10},{10,10}})));
  equation
    connect(mesh.frame_a, frame_a) annotation (Line(points={{-10,0},{-100,0}}));
    connect(mesh.frame_b, frame_b) annotation (Line(points={{10,0},{100,0}}));
    annotation (Icon(graphics={Ellipse(extent={{-90,50},{10,-50}}, lineColor={0,0,0}, pattern=LinePattern.Dash),
          Ellipse(extent={{-10,40},{80,-40}}, lineColor={0,0,0}, pattern=LinePattern.Dash),
          Text(extent={{-150,100},{150,60}}, textString="%name"), Text(extent={{-100,-60},{100,-90}}, textString="mesh")}));
  end MeshPair;

  model Bank "One cylinder bank: step shaft, idler, two camshafts and four meshes. Connect crankFrame to the crank gear."
    outer Environment env;
    parameter Data.BankData data;
    parameter Real pCrank[2](each unit="m") = {0, 0} "crank centre {drawing Y, drawing Z}";
    parameter Boolean withCams = true "false = Level 1: camshafts replaced by an equivalent drag torque on the idler"
      annotation (Evaluate=true);
    final parameter Real r_step = -data.crankStep.z_a/data.crankStep.z_b "step shaft speed / crank speed";
    final parameter Real r_idler = -r_step*data.stepIdler.z_a/data.stepIdler.z_b "idler speed / crank speed";
    final parameter Real r_cam1 = -r_idler*data.idlerCam1.z_a/data.idlerCam1.z_b "cam1 speed / crank speed";
    final parameter Real r_cam2 = -r_cam1*data.cam1Cam2.z_a/data.cam1Cam2.z_b "cam2 speed / crank speed";
    GearMeshBenchmark.Frame crankFrame "connect to the crank gear" annotation (Placement(transformation(extent={{-10,-110},{10,-90}})));
    IdlerShaft step(data=data.step, ratio=r_step) annotation (Placement(transformation(extent={{-85,20},{-65,40}})));
    IdlerShaft idler(data=data.idler, ratio=r_idler) annotation (Placement(transformation(extent={{-35,20},{-15,40}})));
    Camshaft cam1(data=data.cam1, ratio=r_cam1) if withCams annotation (Placement(transformation(extent={{15,20},{35,40}})));
    Camshaft cam2(data=data.cam2, ratio=r_cam2) if withCams annotation (Placement(transformation(extent={{65,20},{85,40}})));
    MeshPair crankStep(data=data.crankStep, pA=pCrank, pB={data.step.y, data.step.z}) annotation (Placement(transformation(extent={{-85,-60},{-65,-40}})));
    MeshPair stepIdler(data=data.stepIdler, pA={data.step.y, data.step.z}, pB={data.idler.y, data.idler.z}) annotation (Placement(transformation(extent={{-60,-25},{-40,-5}})));
    MeshPair idlerCam1(data=data.idlerCam1, pA={data.idler.y, data.idler.z}, pB={data.cam1.y, data.cam1.z}) if withCams annotation (Placement(transformation(extent={{-10,-25},{10,-5}})));
    MeshPair cam1Cam2(data=data.cam1Cam2, pA={data.cam1.y, data.cam1.z}, pB={data.cam2.y, data.cam2.z}) if withCams annotation (Placement(transformation(extent={{40,-25},{60,-5}})));
    Sources.CamTorque idlerDrag(data=data.idlerDrag, ratio=r_idler) if not withCams annotation (Placement(transformation(extent={{-35,65},{-15,85}})));
  equation
    connect(crankFrame, crankStep.frame_a) annotation (Line(points={{0,-100},{-85,-50}}));
    connect(crankStep.frame_b, step.gearFrame) annotation (Line(points={{-65,-50},{-75,20}}));
    connect(stepIdler.frame_a, step.gearFrame) annotation (Line(points={{-60,-15},{-75,20}}));
    connect(stepIdler.frame_b, idler.gearFrame) annotation (Line(points={{-40,-15},{-25,20}}));
    connect(idlerCam1.frame_a, idler.gearFrame) annotation (Line(points={{-10,-15},{-25,20}}));
    connect(idlerCam1.frame_b, cam1.gearFrame) annotation (Line(points={{10,-15},{25,20}}));
    connect(cam1Cam2.frame_a, cam1.gearFrame) annotation (Line(points={{40,-15},{25,20}}));
    connect(cam1Cam2.frame_b, cam2.gearFrame) annotation (Line(points={{60,-15},{75,20}}));
    connect(idlerDrag.frame, idler.gearFrame) annotation (Line(points={{-35,75},{-25,20}}));
    // kinematic check against the speeds given in the drawing
    assert(data.step.nCheck <= 0 or abs(abs(r_step) - data.step.nCheck) < 1e-3*data.step.nCheck,
      "Bank: step shaft speed from the tooth counts does not match data.step.nCheck");
    assert(data.idler.nCheck <= 0 or abs(abs(r_idler) - data.idler.nCheck) < 1e-3*data.idler.nCheck,
      "Bank: idler speed from the tooth counts does not match data.idler.nCheck");
    assert(not withCams or data.cam1.nCheck <= 0 or abs(abs(r_cam1) - data.cam1.nCheck) < 1e-3*data.cam1.nCheck,
      "Bank: cam1 speed from the tooth counts does not match data.cam1.nCheck");
    assert(not withCams or data.cam2.nCheck <= 0 or abs(abs(r_cam2) - data.cam2.nCheck) < 1e-3*data.cam2.nCheck,
      "Bank: cam2 speed from the tooth counts does not match data.cam2.nCheck");
    annotation (Icon(graphics={Rectangle(extent={{-100,100},{100,-100}}, lineColor={0,0,0}, fillColor={250,250,250},
          fillPattern=FillPattern.Solid, radius=10), Ellipse(extent={{-20,-50},{20,-90}}, lineColor={0,0,0}),
          Ellipse(extent={{-55,-5},{5,-55}}, lineColor={0,0,0}), Ellipse(extent={{-40,55},{30,-15}}, lineColor={0,0,0}),
          Ellipse(extent={{-10,90},{40,40}}, lineColor={0,0,0}), Ellipse(extent={{40,70},{90,20}}, lineColor={0,0,0}),
          Text(extent={{-150,140},{150,105}}, textString="%name")}));
  end Bank;
end Assemblies;
