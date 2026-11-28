within ;
package CamtrainLib "Gear camtrain of a V engine (two banks), built from GearMeshBenchmark components"
  extends GearMeshBenchmark.Icons.Package;
  constant Real pi = 3.141592653589793;

  annotation (
    version="0.1.0",
    uses(GearMeshBenchmark(version="1.0.0")),
    preferredView="info",
    Documentation(info="<html>
<h3>CamtrainLib: camtrain model with calibration levels</h3>
<p>Load <code>GearMeshBenchmark.mo</code> first, then <code>CamtrainLib/package.mo</code>.</p>
<h4>Structure</h4>
<table border=1 cellspacing=0 cellpadding=3>
<tr><th>Package</th><th>Content</th></tr>
<tr><td>Environment</td><td><code>inner env</code>: crank speed, direction of rotation, global calibration scale factors</td></tr>
<tr><td>Data</td><td>records for every part, plus <b>Camtrain_Nominal</b> (geometry from the camtrain coordinate drawing). <b>All inputs live here.</b></td></tr>
<tr><td>Assemblies</td><td>CrankGear, IdlerShaft (step shaft, idler), Camshaft, MeshPair, Bank</td></tr>
<tr><td>Sources</td><td>CrankDrive (imposed crank motion with optional irregularity), CamTorque</td></tr>
<tr><td>Systems</td><td>calibration levels L1, L2 and L3</td></tr>
</table>
<h4>Calibration levels</h4>
<ul>
<li><b>L1_LeftBankDrive</b>: crank, left step shaft and left idler. The camshafts are replaced by an equivalent drag torque on the idler (meshes crank-step and step-idler).</li>
<li><b>L2_LeftBank</b>: crank and the complete left bank (4 meshes, 2 camshafts).</li>
<li><b>L3_FullCamtrain</b>: crank and both banks (8 meshes).</li>
</ul>
<h4>Changing inputs</h4>
<ul>
<li><b>Geometry, inertias, tooth counts:</b> edit <code>Data.Camtrain_Nominal</code>, or create a new record that extends it and states only the differences (see <code>Data.Camtrain_Example_Variant</code>). Then choose it in the system's <code>data</code> dropdown.</li>
<li><b>Positions</b> use the drawing coordinates: model x = drawing Y, model y = drawing Z, crank at the origin.</li>
<li><b>Speed, direction of rotation, global scaling</b> of mesh stiffness, damping, backlash and clearances: the <code>env</code> component.</li>
<li><b>From Python (mbspost.OMRunner):</b> override any record field without recompiling, e.g. <code>data.bankL.idlerCam1.jn</code>, <code>data.bankR.cam1.J</code>, <code>env.speed_rpm</code>, <code>env.kMeshScale</code>.</li>
</ul>
<p>Values marked <b>PLACEHOLDER</b> in the Data records are not taken from the drawing and must be replaced with real data.</p>
<p>Speed checks: every shaft record has a field <code>nCheck</code> (speed / crank speed from the drawing). The Bank model asserts that the tooth counts reproduce it.</p>
</html>"));
end CamtrainLib;
