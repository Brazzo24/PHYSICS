within CamtrainLib;
package Systems "Calibration levels: L1 (left bank drive), L2 (left bank), L3 (full camtrain)"
  extends GearMeshBenchmark.Icons.Package;

  partial model PartialCamtrain "Common part: data set, environment, crank"
    replaceable parameter Data.Camtrain_Nominal data constrainedby Data.CamtrainData
      "data set (positions, inertias, teeth, contacts, loads)" annotation (choicesAllMatching=true, Dialog(group="Data set"));
    inner Environment env(speed_rpm=6000) annotation (Placement(transformation(extent={{-90,70},{-70,90}})));
    Assemblies.CrankGear crank(data=data.crank) annotation (Placement(transformation(extent={{-10,-50},{10,-30}})));
    annotation (experiment(StartTime=0, StopTime=0.1, Interval=1e-5, Tolerance=1e-7, __OpenModelica_Algorithm="dassl"));
  end PartialCamtrain;

  model L1_LeftBankDrive "Level 1: crank + left step shaft + left idler (camshafts replaced by drag torque on the idler)"
    extends PartialCamtrain;
    Assemblies.Bank bankL(data=data.bankL, pCrank={data.crank.y, data.crank.z}, withCams=false) annotation (Placement(transformation(extent={{-60,20},{-40,40}})));
  equation
    connect(crank.gearFrame, bankL.crankFrame) annotation (Line(points={{0,-50},{-50,20}}));
    annotation (experiment(StartTime=0, StopTime=0.1, Interval=1e-5, Tolerance=1e-7, __OpenModelica_Algorithm="dassl"));
  end L1_LeftBankDrive;

  model L2_LeftBank "Level 2: crank + complete left bank (4 meshes, 2 camshafts)"
    extends PartialCamtrain;
    Assemblies.Bank bankL(data=data.bankL, pCrank={data.crank.y, data.crank.z}) annotation (Placement(transformation(extent={{-60,20},{-40,40}})));
  equation
    connect(crank.gearFrame, bankL.crankFrame) annotation (Line(points={{0,-50},{-50,20}}));
    annotation (experiment(StartTime=0, StopTime=0.1, Interval=1e-5, Tolerance=1e-7, __OpenModelica_Algorithm="dassl"));
  end L2_LeftBank;

  model L3_FullCamtrain "Level 3: crank + both banks (8 meshes, 4 camshafts)"
    extends PartialCamtrain;
    Assemblies.Bank bankL(data=data.bankL, pCrank={data.crank.y, data.crank.z}) annotation (Placement(transformation(extent={{-60,20},{-40,40}})));
    Assemblies.Bank bankR(data=data.bankR, pCrank={data.crank.y, data.crank.z}) annotation (Placement(transformation(extent={{40,20},{60,40}})));
  equation
    connect(crank.gearFrame, bankL.crankFrame) annotation (Line(points={{0,-50},{-50,20}}));
    connect(crank.gearFrame, bankR.crankFrame) annotation (Line(points={{0,-50},{50,20}}));
    annotation (experiment(StartTime=0, StopTime=0.1, Interval=1e-5, Tolerance=1e-7, __OpenModelica_Algorithm="dassl"));
  end L3_FullCamtrain;
end Systems;
