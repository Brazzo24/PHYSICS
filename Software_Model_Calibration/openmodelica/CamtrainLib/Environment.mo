within CamtrainLib;
model Environment "Global settings: crank speed, direction of rotation, calibration scale factors (use as 'inner env')"
  parameter Real speed_rpm = 6000 "crank speed [rpm]" annotation (Dialog(group="Operating point"));
  parameter Real rotDir = 1 "+1: counter-clockwise in the Y-Z drawing plane, -1: clockwise" annotation (Dialog(group="Operating point"));
  parameter Real kMeshScale = 1 "multiplies the stiffness of ALL meshes" annotation (Dialog(group="Calibration scale factors"));
  parameter Real cMeshScale = 1 "multiplies the damping of ALL meshes" annotation (Dialog(group="Calibration scale factors"));
  parameter Real kBearingScale = 1 "multiplies the stiffness of ALL bearings with clearance" annotation (Dialog(group="Calibration scale factors"));
  parameter Real playScale = 1 "multiplies ALL backlashes and bearing clearances (0 = closed contacts, for linearisation)" annotation (Dialog(group="Calibration scale factors"));
  parameter Real jnClosed(unit="m", displayUnit="mm") = 5e-6 "backlash used when playScale = 0 (small, but larger than the lateral play, so only ONE flank closes)" annotation (Dialog(group="Calibration scale factors"));
  parameter Real harmonicScale = 1 "multiplies the fluctuating part (harmonics + table) of ALL cam torques (0 = mean drag only, for linearisation)" annotation (Dialog(group="Calibration scale factors"));
  parameter Real loadScale = 1 "multiplies ALL cam torques" annotation (Dialog(group="Calibration scale factors"));
  final parameter Real Omega(unit="rad/s") = rotDir*speed_rpm*pi/30 "signed crank speed";
  Real crankAngle(unit="rad") = Omega*time "nominal crank angle (reference for order analysis)";
  Real crankAngle_deg = abs(Omega)*time*180/pi "nominal crank angle [deg], always increasing";
  annotation (defaultComponentName="env", defaultComponentPrefixes="inner",
    missingInnerMessage="No 'env' found: add 'inner CamtrainLib.Environment env' to the system model.",
    Icon(graphics={Rectangle(extent={{-100,100},{100,-100}}, lineColor={0,0,0}, fillColor={230,240,255},
          fillPattern=FillPattern.Solid, radius=10), Text(extent={{-90,60},{90,10}}, textString="env"),
        Text(extent={{-90,-10},{90,-60}}, textString="%speed_rpm rpm")}));
end Environment;
