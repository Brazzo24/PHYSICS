within DrivelineTorsion;
package Components "Chain building blocks with icons (same laws as drivetorsion/transient.py)"
  extends Modelica.Icons.Package;
  import Modelica.Units.SI;

  connector Flange_a "Rotational flange (filled): absolute angle and cut torque"
    SI.Angle phi;
    flow SI.Torque tau;
    annotation (Icon(graphics={Ellipse(extent={{-100,100},{100,-100}}, lineColor={64,64,64},
            fillColor={135,135,135}, fillPattern=FillPattern.Solid)}),
      Diagram(graphics={Ellipse(extent={{-40,40},{40,-40}}, lineColor={64,64,64},
            fillColor={135,135,135}, fillPattern=FillPattern.Solid)}));
  end Flange_a;

  connector Flange_b "Rotational flange (open): absolute angle and cut torque"
    SI.Angle phi;
    flow SI.Torque tau;
    annotation (Icon(graphics={Ellipse(extent={{-100,100},{100,-100}}, lineColor={64,64,64},
            fillColor={255,255,255}, fillPattern=FillPattern.Solid)}),
      Diagram(graphics={Ellipse(extent={{-40,40},{40,-40}}, lineColor={64,64,64},
            fillColor={255,255,255}, fillPattern=FillPattern.Solid)}));
  end Flange_b;

  partial model PartialTwoFlanges "Element between two inertias: twist, twist rate, transmitted torque"
    Flange_a flange_a "input side (crank side)"
      annotation (Placement(transformation(extent={{-110,-10},{-90,10}})));
    Flange_b flange_b "output side (wheel side)"
      annotation (Placement(transformation(extent={{90,-10},{110,10}})));
    SI.Angle delta "twist phi_a - phi_b";
    SI.AngularVelocity ddelta "twist rate";
    SI.Torque tau "transmitted torque (positive = drive)";
  equation
    delta = flange_a.phi - flange_b.phi;
    ddelta = der(delta);
    flange_a.tau = tau;
    flange_b.tau = -tau;
  end PartialTwoFlanges;

  model Inertia "Lumped inertia with optional damping to ground"
    parameter SI.Inertia J "moment of inertia (referred to crank speed)";
    parameter SI.RotationalDampingConstant dAbs = 0 "damping to ground";
    parameter SI.AngularVelocity w0 = 0 "initial speed" annotation (Dialog(group="Initialisation"));
    Flange_a flange_a annotation (Placement(transformation(extent={{-110,-10},{-90,10}})));
    Flange_b flange_b annotation (Placement(transformation(extent={{90,-10},{110,10}})));
    SI.Angle phi(start=0, fixed=true);
    SI.AngularVelocity w(start=w0, fixed=true);
    SI.AngularAcceleration a;
  equation
    phi = flange_a.phi;
    phi = flange_b.phi;
    w = der(phi);
    a = der(w);
    J*a = flange_a.tau + flange_b.tau - dAbs*w;
    annotation (Icon(graphics={
          Rectangle(extent={{-90,8},{-50,-8}}, lineColor={64,64,64}, fillColor={192,192,192},
            fillPattern=FillPattern.HorizontalCylinder),
          Rectangle(extent={{50,8},{90,-8}}, lineColor={64,64,64}, fillColor={192,192,192},
            fillPattern=FillPattern.HorizontalCylinder),
          Rectangle(extent={{-50,60},{50,-60}}, lineColor={64,64,64}, fillColor={128,128,128},
            fillPattern=FillPattern.HorizontalCylinder, radius=6),
          Text(extent={{-150,110},{150,70}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-150,-70},{150,-105}}, textString="J=%J")}));
  end Inertia;

  model SpringDamper "Linear torsional spring-damper"
    extends PartialTwoFlanges;
    parameter SI.RotationalSpringConstant k "stiffness";
    parameter SI.RotationalDampingConstant d "viscous damping, d = 2 zeta sqrt(k J_eff)";
  equation
    tau = k*delta + d*ddelta;
    annotation (Icon(graphics={
          Line(points={{-90,0},{-60,0},{-50,30},{-30,-30},{-10,30},{10,-30},{30,30},{50,-30},{60,0},{90,0}},
            color={0,0,0}),
          Text(extent={{-150,85},{150,45}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-150,-45},{150,-85}}, textString="k=%k")}));
  end SpringDamper;

  model LashElement "Spring-damper with free play +-lash and an end stop beyond +-phiStop"
    extends PartialTwoFlanges;
    parameter SI.RotationalSpringConstant k "stiffness outside the free play";
    parameter SI.RotationalDampingConstant d "viscous damping (only in contact)";
    parameter SI.Angle lash(displayUnit="deg") "half free play";
    parameter SI.Angle phiStop(displayUnit="deg") "end stop starts at +-phiStop";
    parameter SI.RotationalSpringConstant kStop "end stop stiffness (added to k)";
    parameter Boolean linear = false "true: plain linear spring-damper (modal assumption)";
  equation
    if linear then
      tau = k*delta + d*ddelta;
    else
      tau = if delta > lash then max(0, k*(delta - lash) + kStop*max(0, delta - phiStop) + d*ddelta)
            elseif delta < -lash then min(0, k*(delta + lash) + kStop*min(0, delta + phiStop) + d*ddelta)
            else 0;
    end if;
    annotation (Icon(graphics={
          Line(points={{-90,0},{-50,0}}, color={0,0,0}),
          Line(points={{-50,-40},{-50,40}}, color={0,0,0}, thickness=0.5),
          Line(points={{-30,-40},{-30,40}}, color={0,0,0}, thickness=0.5),
          Line(points={{-30,0},{-20,0},{-10,30},{10,-30},{30,30},{50,-30},{60,0},{90,0}}, color={0,0,0}),
          Line(points={{-48,-55},{-32,-55}}, color={238,46,47}, arrow={Arrow.Filled,Arrow.Filled}),
          Text(extent={{-150,95},{150,55}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-150,-60},{150,-100}}, textString="k=%k")}));
  end LashElement;

  model PrimaryDamper "Primary damper: spring table x sK + bump stop + viscous + friction disc (Dahl)"
    extends PartialTwoFlanges;
    import DrivelineTorsion.Data;
    replaceable parameter Data.Dampers.Baseline damper constrainedby Data.Damper
      "spring table, bump stop, friction disc" annotation (choicesAllMatching=true);
    parameter SI.RotationalDampingConstant d "viscous damping (springs etc.)";
    parameter SI.RotationalSpringConstant kLin = damper.sK*(damper.TPts[end] - damper.TPts[1])
      /(damper.phiPts[end] - damper.phiPts[1]) "rate used when linear = true (secant of the table)";
    parameter Boolean linear = false "true: linear spring-damper kLin, no stop, no friction";
    parameter Real ratio = 1 "speed ratio damper / crank: converts to values AT THE DAMPER";
    SI.Torque Tf(start=0, fixed=true) "friction disc torque";
    SI.Angle deltaDamper(displayUnit="deg") = delta*ratio "twist at the damper (physical)";
    SI.Torque tauDamper = tau/ratio "torque at the damper (physical)";
    SI.Angle phiStopDamper(displayUnit="deg") = damper.phiStop*ratio "bump stop at the damper (physical)";
  equation
    if linear then
      der(Tf) = 0;
      tau = kLin*delta + d*ddelta;
    else
      der(Tf) = (damper.Tfric*ddelta - sqrt(ddelta^2 + damper.wEps^2)*Tf)/damper.phiPresl;
      tau = damper.sK*Functions.interp(delta, damper.phiPts, damper.TPts)
            + damper.kStop*(max(0, delta - damper.phiStop) + min(0, delta + damper.phiStop))
            + d*ddelta + Tf;
    end if;
    annotation (Icon(graphics={
          Line(points={{-90,0},{-70,0},{-70,40},{-60,40}}, color={0,0,0}),
          Line(points={{-70,0},{-70,-40},{-40,-40}}, color={0,0,0}),
          Line(points={{-60,40},{-50,60},{-30,20},{-10,60},{10,20},{30,60},{50,20},{60,40},{70,40},{70,0},{90,0}},
            color={0,0,0}),
          Rectangle(extent={{-40,-25},{10,-55}}, lineColor={0,0,0}, fillColor={255,255,255},
            fillPattern=FillPattern.Solid),
          Line(points={{-20,-40},{30,-40},{30,-40}}, color={0,0,0}),
          Rectangle(extent={{30,-28},{42,-52}}, lineColor={0,0,0}, fillColor={175,175,175},
            fillPattern=FillPattern.Solid),
          Rectangle(extent={{44,-28},{56,-52}}, lineColor={0,0,0}, fillColor={175,175,175},
            fillPattern=FillPattern.Solid),
          Line(points={{56,-40},{70,-40},{70,0}}, color={0,0,0}),
          Text(extent={{-150,110},{150,70}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-150,-60},{150,-100}}, textString="n=%ratio")}));
  end PrimaryDamper;


  model Clutch "Clutch disc package: stiffness k while stuck, slips at TCap (drive) / TCapCoast (anti-hopping)"
    extends PartialTwoFlanges;
    parameter SI.RotationalSpringConstant k "disc package stiffness while stuck";
    parameter SI.RotationalDampingConstant d "viscous damping";
    parameter SI.Torque TCap = 178 "slip torque, drive side (crank-referred)";
    parameter SI.Torque TCapCoast = TCap "slip torque, coast side (crank-referred; anti-hopping threshold)";
    parameter Real n = 4 "sharpness of the stick-slip transition (1 = Dahl)";
    parameter SI.AngularVelocity wEps = 0.01 "regularisation of |slip rate|";
    parameter Boolean slip = false "false: plain linear spring-damper k (no slip)";
    SI.Torque Tc(start=0, fixed=true) "elastic / friction torque of the disc package";
    SI.Torque Tmax "current slip torque (drive or coast side)";
    parameter Real ratio = 1 "speed ratio clutch / crank: converts to values AT THE CLUTCH";
    SI.Torque tauClutch = tau/ratio "torque at the clutch (physical)";
    SI.AngularVelocity slipClutch = ddelta*ratio "slip speed at the clutch (physical; incl. elastic part)";
  equation
    Tmax = noEvent(if Tc >= 0 then TCap else TCapCoast);
    if slip then
      der(Tc) = k*(ddelta - sqrt(ddelta^2 + wEps^2)*sign(Tc)*abs(Tc/Tmax)^n);
    else
      der(Tc) = k*ddelta;
    end if;
    tau = Tc + d/k*der(Tc) "damping acts on the elastic rate only, not on the slip";
    annotation (Icon(graphics={
          Line(points={{-90,0},{-30,0}}, color={0,0,0}),
          Line(points={{30,0},{90,0}}, color={0,0,0}),
          Rectangle(extent={{-30,50},{-10,-50}}, lineColor={0,0,0}, fillColor={175,175,175},
            fillPattern=FillPattern.Solid),
          Rectangle(extent={{10,50},{30,-50}}, lineColor={0,0,0}, fillColor={175,175,175},
            fillPattern=FillPattern.Solid),
          Line(points={{-10,-60},{10,-60}}, color={238,46,47}, arrow={Arrow.None,Arrow.Filled}),
          Text(extent={{-150,105},{150,65}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-150,-65},{150,-105}}, textString="%TCap / -%TCapCoast")}));
  end Clutch;

  model Gearbox "Gear stage with dog engagement; optional upshift: old dog out, free flight, new dog in"
    import Modelica.Constants.pi;
    parameter SI.RotationalSpringConstant k "gear / dog contact stiffness (output side, referred)";
    parameter SI.RotationalDampingConstant d "viscous damping";
    parameter Real qOld = 1 "speed ratio of the engaged gear / reference gear of the data";
    parameter Real qNew = 1 "speed ratio of the next gear / reference gear" annotation (Dialog(group="Upshift"));
    parameter Boolean shift = false "true: upshift qOld -> qNew" annotation (Dialog(group="Upshift"));
    parameter SI.Time tDis = 1e6 "old dog starts to disengage" annotation (Dialog(group="Upshift"));
    parameter SI.Time dtDis = 0.005 "old dog torque ramps out over" annotation (Dialog(group="Upshift"));
    parameter SI.Time tEng = 1e6 "free flight over, new dog may contact" annotation (Dialog(group="Upshift"));
    parameter SI.Angle gap(displayUnit="deg") = 0 "free travel of the new dog to either flank (crank-referred)"
      annotation (Dialog(group="Upshift"));
    Flange_a flange_a "input shaft" annotation (Placement(transformation(extent={{-110,-10},{-90,10}})));
    Flange_b flange_b "output shaft" annotation (Placement(transformation(extent={{90,-10},{110,10}})));
    SI.AngularVelocity wA "input speed";
    SI.AngularVelocity wB "output speed";
    SI.Angle thOld(start=0, fixed=true) "relative angle in the old gear";
    SI.Angle thNew(start=0, fixed=true) "relative angle in the new gear (0 at the start of free flight end)";
    Real eOld "old dog engagement (1 = engaged)";
    SI.Torque tauOld "output torque through the old gear";
    SI.Torque tauNew "output torque through the new gear";
    SI.Torque tau "output-side torque (referred)";
    SI.Angle delta "relative angle of the engaged gear";
    Boolean newEngaged = shift and time >= tEng;
  equation
    wA = der(flange_a.phi);
    wB = der(flange_b.phi);
    der(thOld) = qOld*wA - wB;
    der(thNew) = if newEngaged then qNew*wA - wB else 0;
    eOld = if not shift or time < tDis then 1 else max(0, 1 - (time - tDis)/dtDis);
    tauOld = eOld*(k*thOld + d*(qOld*wA - wB));
    tauNew = if not newEngaged then 0
             elseif thNew > gap then max(0, k*(thNew - gap) + d*(qNew*wA - wB))
             elseif thNew < -gap then min(0, k*(thNew + gap) + d*(qNew*wA - wB))
             else 0;
    tau = tauOld + tauNew;
    delta = if newEngaged then thNew else thOld;
    flange_a.tau = qOld*tauOld + qNew*tauNew;
    flange_b.tau = -tau;
    annotation (Icon(graphics={
          Line(points={{-90,0},{-40,0}}, color={0,0,0}),
          Line(points={{40,0},{90,0}}, color={0,0,0}),
          Rectangle(extent={{-40,60},{-10,-60}}, lineColor={0,0,0}, fillColor={160,160,164},
            fillPattern=FillPattern.Solid),
          Rectangle(extent={{10,40},{40,-40}}, lineColor={0,0,0}, fillColor={160,160,164},
            fillPattern=FillPattern.Solid),
          Text(extent={{-150,110},{150,70}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-150,-65},{150,-105}}, textString="q=%qOld")}));
  end Gearbox;

  model Engine "Engine: mean torque programme + per-cylinder order ripple, applied to the crank pins"
    import Modelica.Constants.pi;
    import DrivelineTorsion.Data;
    replaceable parameter Data.Engines.V4FiringA data constrainedby Data.Engine
      "cylinders, orders, excitation table" annotation (choicesAllMatching=true);
    parameter Data.Manoeuvre man "torque programme (set by the driveline model)";
    parameter Real ef = 1 "engine torque factor (drive side)";
    parameter Boolean useRipple = true "false: mean torque only";
    Flange_a cyl[data.nCyl] "one flange per cylinder (crank pin)"
      annotation (Placement(transformation(extent={{-10,-110},{10,-90}})));
    Flange_b crank "speed and angle reference (no torque)"
      annotation (Placement(transformation(extent={{-110,-10},{-90,10}})));
    Modelica.Blocks.Interfaces.RealOutput Tprog(unit="N.m") "mean engine torque, for the dyno feed-forward"
      annotation (Placement(transformation(extent={{100,-10},{120,10}})));
    Modelica.Blocks.Tables.CombiTable1Ds excTable(
      tableOnFile=true,
      tableName=data.tableName,
      fileName=data.fileName,
      columns=2:1 + 4*data.nCyl*size(data.orders, 1),
      smoothness=Modelica.Blocks.Types.Smoothness.LinearSegments,
      extrapolation=Modelica.Blocks.Types.Extrapolation.HoldLastPoint)
      "per-cylinder order phasors, linear in rpm";
    Real rpm "crank speed [rpm]";
    Real lf "gas load factor Tprog/Tref";
    Real s0 "ramp-in of the mass phasors";
    SI.Torque Tbase "torque programme from the manoeuvre table";
    SI.Torque cylT[data.nCyl] "torque per cylinder";
    SI.Torque Teng "total engine torque incl. ripple";
  protected
    SI.AngularVelocity w;
  equation
    crank.tau = 0;
    w = der(crank.phi);
    rpm = w*30/pi;
    excTable.u = rpm;
    Tbase = Functions.interp(time, man.tT, man.vT);
    Tprog = if Tbase > 0 then ef*Tbase else Tbase;
    lf = max(0, Tprog)/data.Tref;
    s0 = min(1, time/data.tInit);
    cylT = fill(Tprog/data.nCyl, data.nCyl) + (if useRipple then Functions.cylTorques(
      crank.phi, lf, s0, data.orders, excTable.y, data.nCyl) else zeros(data.nCyl));
    for c in 1:data.nCyl loop
      cyl[c].tau = -cylT[c];
    end for;
    Teng = sum(cylT);
    annotation (Icon(graphics={
          Rectangle(extent={{-100,80},{100,-90}}, lineColor={0,0,0}, fillColor={255,255,255},
            fillPattern=FillPattern.Solid, radius=10),
          Rectangle(extent={{-80,60},{-40,10}}, lineColor={0,0,0}, fillColor={192,192,192},
            fillPattern=FillPattern.Solid),
          Rectangle(extent={{-20,60},{20,10}}, lineColor={0,0,0}, fillColor={192,192,192},
            fillPattern=FillPattern.Solid),
          Rectangle(extent={{40,60},{80,10}}, lineColor={0,0,0}, fillColor={192,192,192},
            fillPattern=FillPattern.Solid),
          Line(points={{-60,10},{-60,-30},{60,-30},{60,10}}, color={0,0,0}),
          Line(points={{0,10},{0,-90}}, color={0,0,0}),
          Text(extent={{-150,125},{150,85}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-100,-40},{100,-80}}, textString="ef=%ef")}));
  end Engine;

  model Dyno "Speed-controlled dyno: follows the rpm programme, with feed-forward of the mean torque and run-up"
    import Modelica.Constants.pi;
    import DrivelineTorsion.Data;
    parameter Data.Manoeuvre man "speed programme (set by the driveline model)";
    parameter SI.Inertia Jsum "total chain inertia (feed-forward of the run-up)";
    parameter SI.RotationalDampingConstant kp = 100 "speed control gain";
    Flange_a flange annotation (Placement(transformation(extent={{-110,-10},{-90,10}})));
    Modelica.Blocks.Interfaces.RealInput Tprog(unit="N.m") "mean engine torque"
      annotation (Placement(transformation(extent={{-20,-20},{20,20}}, rotation=90, origin={0,-120})));
    SI.AngularVelocity wRef "speed reference";
    SI.AngularVelocity w;
    SI.Torque tau "torque applied to the chain end";
  equation
    w = der(flange.phi);
    wRef = Functions.interp(time, man.tW, man.vW)*pi/30;
    tau = Jsum*Functions.slope(time, man.tW, man.vW)*pi/30 - Tprog - kp*(w - wRef);
    flange.tau = -tau;
    annotation (Icon(graphics={
          Rectangle(extent={{-100,80},{100,-100}}, lineColor={0,0,0}, fillColor={230,230,230},
            fillPattern=FillPattern.Solid, radius=10),
          Ellipse(extent={{-50,50},{50,-50}}, lineColor={0,0,0}),
          Line(points={{0,0},{30,30}}, color={238,46,47}, thickness=0.5),
          Text(extent={{-150,125},{150,85}}, textString="%name", textColor={0,0,255}),
          Text(extent={{-100,-55},{100,-95}}, textString="kp=%kp")}));
  end Dyno;
end Components;
