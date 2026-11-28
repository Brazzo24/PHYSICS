within CamtrainLib;
package Data "All inputs: record definitions and data sets (edit Camtrain_Nominal or extend it)"
  extends GearMeshBenchmark.Icons.Package;

  // ===================================================================== record definitions
  record MeshData "Gear mesh: tooth counts + contact parameters"
    parameter Integer z_a = 30 "teeth of gear a (driving side)";
    parameter Integer z_b = 30 "teeth of gear b";
    parameter Real k(unit="N/m") = 3.08e8 "PLACEHOLDER tooth stiffness (benchmark value 308000 N/mm)";
    parameter Real c(unit="N.s/m") = 3000 "PLACEHOLDER tooth damping";
    parameter Real jn(unit="m", displayUnit="mm") = 0.05e-3 "PLACEHOLDER normal backlash";
    parameter Real alpha_deg = 20 "pressure angle [deg]";
    parameter Real gapSplit = 0.5 "share of the backlash on flank A at t = 0";
    annotation (Documentation(info="<html><p>Pitch radii follow from the centre distance (from the shaft positions) and the tooth counts.</p></html>"));
  end MeshData;

  record BearingData "Radial bearing with clearance"
    parameter Real k(unit="N/m") = 2e8 "PLACEHOLDER radial stiffness";
    parameter Real c(unit="N.s/m") = 200 "PLACEHOLDER radial damping";
    parameter Real clr(unit="m", displayUnit="mm") = 10e-6 "PLACEHOLDER radial clearance (free radius)";
    parameter Real mu = 0.001 "PLACEHOLDER friction coefficient";
    parameter Real dFric(unit="m", displayUnit="mm") = 0.020 "PLACEHOLDER friction diameter";
  end BearingData;

  record PinData "Non-rotating pin (fixed shaft) carrying a step shaft or idler"
    parameter Real dAo(unit="m", displayUnit="mm") = 0.018 "PLACEHOLDER outer diameter";
    parameter Real dAi(unit="m", displayUnit="mm") = 0 "PLACEHOLDER inner diameter";
    parameter Real L1(unit="m", displayUnit="mm") = 0.015 "PLACEHOLDER length block side -> gear";
    parameter Real L2(unit="m", displayUnit="mm") = 0.015 "PLACEHOLDER length gear -> case side";
    parameter Real E(unit="N/m2") = 2.1e11;
    parameter Real rho(unit="kg/m3") = 7850;
    parameter Real cBend(unit="N.s/m") = 100;
  end PinData;

  record SupportTables "Pin ends in the crankcase halves: tables {displacement [mm], force [N], damping [N.s/m]}"
    parameter Real tabBlock[:, 3] = [-2, -2e6, 200; -1, -2e5, 20; -0.002, -10, 20; 0, 0, 20; 0.002, 10, 20; 1, 2e5, 20; 2, 2e6, 200]
      "PLACEHOLDER (benchmark BlockX/Y)";
    parameter Real tabCase[:, 3] = [-2, -1e6, 200; -1, -1e5, 20; -0.002, -10, 20; 0, 0, 20; 0.002, 10, 20; 1, 1e5, 20; 2, 1e6, 200]
      "PLACEHOLDER (benchmark CaseX/Y)";
  end SupportTables;

  record CamTorqueData "Cam drag torque: T = T_mean + sum(amps*sin(orders*cam angle + phases)) + tableScale*table(cam angle)"
    parameter Real T_mean(unit="N.m") = 1.5 "PLACEHOLDER mean drag torque (positive = brakes the shaft)";
    parameter Real orders[:] = {2, 4, 6} "PLACEHOLDER harmonic orders per revolution of THIS shaft";
    parameter Real amps[size(orders, 1)](each unit="N.m") = {5, 2, 1} "PLACEHOLDER amplitudes";
    parameter Real phases[size(orders, 1)](each unit="rad") = zeros(size(orders, 1)) "phases";
    parameter Real phase0_deg = 0 "angle offset of this shaft [deg]";
    parameter Real table[:, 2] = [0, 0; 360, 0] "optional torque table {shaft angle [deg], torque [N.m]}, periodic over 360 deg";
    parameter Real tableScale = 1 "multiplier on the table";
  end CamTorqueData;

  record CrankData "Crankshaft with crank gear"
    parameter Real y(unit="m", displayUnit="mm") = 0 "drawing Y";
    parameter Real z(unit="m", displayUnit="mm") = 0 "drawing Z";
    parameter Real J(unit="kg.m2") = 69.470e-4 "crankshaft inertia (69.470 kg cm2)";
    parameter Real m(unit="kg") = 5 "PLACEHOLDER lateral mass at the gear plane";
    parameter Real kSupport(unit="N/m") = 1e9 "PLACEHOLDER main-bearing stiffness (x, y)";
    parameter Real dSupport(unit="N.s/m") = 5000 "PLACEHOLDER main-bearing damping";
    parameter Real kDrive(unit="N.m/rad") = 1e6 "PLACEHOLDER spring between imposed crank motion and crank body";
    parameter Real dDrive(unit="N.m.s/rad") = 50 "PLACEHOLDER";
    parameter Real irrOrders[:] = fill(0.0, 0) "crank speed irregularity: orders (empty = constant speed)";
    parameter Real irrAmps[size(irrOrders, 1)](each unit="rad") = fill(0.0, size(irrOrders, 1)) "angle amplitudes";
    parameter Real irrPhases[size(irrOrders, 1)](each unit="rad") = fill(0.0, size(irrOrders, 1)) "phases";
  end CrankData;

  record IdlerData "Step shaft or idler: gear(s) on a bearing on a fixed pin"
    parameter Real y(unit="m", displayUnit="mm") = 0 "drawing Y";
    parameter Real z(unit="m", displayUnit="mm") = 0 "drawing Z";
    parameter Real J(unit="kg.m2") = 3.5e-4 "inertia of the rotating part";
    parameter Real m(unit="kg") = 0.6 "PLACEHOLDER mass of the rotating part";
    parameter Real nCheck = 0 "speed / crank speed from the drawing (0 = no check)";
    PinData pin;
    BearingData bearing;
    SupportTables support;
  end IdlerData;

  record CamshaftData "Camshaft with drive gear, rotating in the head"
    parameter Real y(unit="m", displayUnit="mm") = 0 "drawing Y";
    parameter Real z(unit="m", displayUnit="mm") = 0 "drawing Z";
    parameter Real J(unit="kg.m2") = 1.53e-4 "total camshaft inertia incl. gear";
    parameter Real gearShare = 0.3 "PLACEHOLDER share of J at the gear end (rest at the lobes)";
    parameter Real kTorsion(unit="N.m/rad") = 1.2e4 "PLACEHOLDER camshaft torsional stiffness gear -> lobes";
    parameter Real dTorsion(unit="N.m.s/rad") = 1 "PLACEHOLDER";
    parameter Real m(unit="kg") = 0.6 "PLACEHOLDER lateral mass at the gear plane";
    parameter Real kLobeSupport(unit="N/m") = 5e8 "PLACEHOLDER lateral support of the lobe-side mass";
    parameter Real dLobeSupport(unit="N.s/m") = 1000 "PLACEHOLDER";
    parameter Real nCheck = 0 "speed / crank speed from the drawing (0 = no check)";
    BearingData bearing(clr=25e-6, k=1.5e8, c=500, dFric=0.024) "PLACEHOLDER journal bearing at the gear plane";
    CamTorqueData load;
  end CamshaftData;

  record BankData "One bank: step shaft, idler, 2 camshafts, 4 meshes"
    IdlerData step(J=3.625e-4, m=0.8, nCheck=0.600) "step shaft (gears z40 / z25)";
    IdlerData idler(J=3.435e-4, m=0.6, nCheck=0.2941) "idler (z51)";
    CamshaftData cam1(nCheck=0.500) "camshaft driven by the idler";
    CamshaftData cam2(nCheck=0.500) "camshaft driven by cam1";
    MeshData crankStep(z_a=24, z_b=40) "crank gear -> step shaft big gear";
    MeshData stepIdler(z_a=25, z_b=51) "step shaft small gear -> idler";
    MeshData idlerCam1(z_a=51, z_b=30) "idler -> cam1";
    MeshData cam1Cam2(z_a=30, z_b=30) "cam1 -> cam2";
    CamTorqueData idlerDrag(T_mean=5, orders=fill(0.0, 0), amps=fill(0.0, 0)) "Level 1 only: PLACEHOLDER equivalent drag of both camshafts, seen at the idler";
  end BankData;

  record CamtrainData "Complete camtrain"
    CrankData crank;
    BankData bankL "left bank (drawing Y < 0)";
    BankData bankR "right bank (drawing Y > 0)";
  end CamtrainData;

  // ===================================================================== data sets
  record Camtrain_Nominal "Camtrain coordinates drawing (positions, inertias, tooth counts); everything else PLACEHOLDER"
    extends CamtrainData(
      crank(y=0, z=0, J=69.470e-4),
      bankL(
        step(y=-50.660e-3, z=67.630e-3, J=3.625e-4),
        idler(y=-111.097e-3, z=121.258e-3, J=3.435e-4),
        cam1(y=-157.030e-3, z=195.109e-3, J=1.531e-4),
        cam2(y=-199.588e-3, z=146.151e-3, J=1.533e-4)),
      bankR(
        step(y=63.181e-3, z=56.110e-3, J=3.625e-4),
        idler(y=110.164e-3, z=121.847e-3, J=3.435e-4),
        cam1(y=157.030e-3, z=195.109e-3, J=1.535e-4),
        cam2(y=199.588e-3, z=146.151e-3, J=1.532e-4)));
    annotation (Documentation(info="<html>
<p>Source: 'Camtrain Coordinates' drawing. Drawing Y -> model x, drawing Z -> model y, crank at the origin.
Inertias converted from kg cm2 (1 kg cm2 = 1e-4 kg m2).</p>
<table border=1 cellspacing=0 cellpadding=3>
<tr><th>Shaft</th><th>Y [mm]</th><th>Z [mm]</th><th>I [kg cm2]</th><th>n / n_crank</th></tr>
<tr><td>Crankshaft (z24)</td><td>0</td><td>0</td><td>69.470</td><td>1.000</td></tr>
<tr><td>Stepshaft L (z40/z25)</td><td>-50.660</td><td>67.630</td><td>3.625</td><td>0.600</td></tr>
<tr><td>Idler L (z51)</td><td>-111.097</td><td>121.258</td><td>3.435</td><td>0.2941</td></tr>
<tr><td>Camshaft L1 (z30)</td><td>-157.030</td><td>195.109</td><td>1.531</td><td>0.500</td></tr>
<tr><td>Camshaft L2 (z30)</td><td>-199.588</td><td>146.151</td><td>1.533</td><td>0.500</td></tr>
<tr><td>Stepshaft R</td><td>63.181</td><td>56.110</td><td>3.625</td><td>0.600</td></tr>
<tr><td>Idler R</td><td>110.164</td><td>121.847</td><td>3.435</td><td>0.2941</td></tr>
<tr><td>Camshaft R1</td><td>157.030</td><td>195.109</td><td>1.535</td><td>0.500</td></tr>
<tr><td>Camshaft R2</td><td>199.588</td><td>146.151</td><td>1.532</td><td>0.500</td></tr>
</table></html>"));
  end Camtrain_Nominal;

  record Camtrain_Example_Variant "Example variant: only the differences to Camtrain_Nominal"
    extends Camtrain_Nominal(
      bankL(idlerCam1(jn=0.08e-3), cam1(load(T_mean=2.5))),
      bankR(idlerCam1(jn=0.08e-3), cam1(load(T_mean=2.5))));
  end Camtrain_Example_Variant;
end Data;
