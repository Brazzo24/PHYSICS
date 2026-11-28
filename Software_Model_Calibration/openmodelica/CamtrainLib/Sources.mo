within CamtrainLib;
package Sources "Imposed crank motion and cam torques"
  extends GearMeshBenchmark.Icons.Package;

  model CrankDrive "Imposed crank rotation: phi = Omega*t + sum(amps*sin(orders*Omega*t + phases))"
    outer Environment env;
    parameter Real orders[:] = fill(0.0, 0) "irregularity orders (crank)";
    parameter Real amps[size(orders, 1)](each unit="rad") = fill(0.0, size(orders, 1)) "angle amplitudes";
    parameter Real phases[size(orders, 1)](each unit="rad") = fill(0.0, size(orders, 1));
    GearMeshBenchmark.Frame frame annotation (Placement(transformation(extent={{90,-10},{110,10}})));
    Real nominalAngle(unit="rad") = env.Omega*time;
  equation
    frame.u = 0;
    frame.v = 0;
    frame.phi = nominalAngle + sum(amps[i]*sin(orders[i]*env.Omega*time + phases[i]) for i in 1:size(orders, 1));
    annotation (Icon(graphics={Ellipse(extent={{-60,60},{60,-60}}, lineColor={255,0,0}, thickness=1),
          Line(points={{0,0},{40,40}}, color={255,0,0}, thickness=1), Text(extent={{-100,-70},{100,-100}}, textString="%name")}));
  end CrankDrive;

  model CamTorque "Cam torque on a shaft: mean + harmonics + periodic table vs shaft angle; positive T brakes the shaft"
    outer Environment env;
    parameter Data.CamTorqueData data;
    parameter Real ratio "speed of this shaft / crank speed (signed)";
    final parameter Real dirSign = sign(ratio*env.rotDir) "direction of rotation of this shaft";
    GearMeshBenchmark.Frame frame annotation (Placement(transformation(extent={{-110,-10},{-90,10}})));
    Real shaftAngle_deg "shaft angle [deg] (from the nominal crank angle) + phase0";
    Real T(unit="N.m") "drag torque, positive = brakes the shaft";
    Real Tapplied(unit="N.m") "torque applied to the shaft (signed)";
  equation
    shaftAngle_deg = abs(ratio)*env.crankAngle_deg + data.phase0_deg;
    T = env.loadScale*(data.T_mean + env.harmonicScale*(
      sum(data.amps[i]*sin(data.orders[i]*shaftAngle_deg*pi/180 + data.phases[i]) for i in 1:size(data.orders, 1))
      + data.tableScale*GearMeshBenchmark.Functions.interp1(noEvent(mod(shaftAngle_deg, 360)), data.table[:, 1], data.table[:, 2])));
    Tapplied = -dirSign*T;
    frame.t = -Tapplied;
    frame.fx = 0;
    frame.fy = 0;
    annotation (Icon(graphics={Line(points={{-90,0},{-40,0}}), Line(points={{-40,40},{40,40},{40,-40}}, color={255,0,0},
          arrow={Arrow.None,Arrow.Filled}), Text(extent={{-100,-50},{100,-80}}, textString="%name")}));
  end CamTorque;
end Sources;
