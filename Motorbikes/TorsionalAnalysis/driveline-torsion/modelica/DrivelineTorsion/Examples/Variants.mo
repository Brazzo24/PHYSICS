within DrivelineTorsion.Examples;
package Variants "How to build variants without touching the generated files"
  extends Modelica.Icons.ExamplesPackage;

  model QuickshiftSoftDamper "Quickshift with the damper spring table scaled to 50 %"
    extends Examples.Quickshift(Primary_Damper(damper(sK=0.5)));
    annotation (experiment(StopTime=2, NumberOfIntervals=10000, Tolerance=1e-7));
  end QuickshiftSoftDamper;

  model QuickshiftNoFriction "Quickshift without the friction disc"
    extends Examples.Quickshift(Primary_Damper(damper(Tfric=0)));
    annotation (experiment(StopTime=2, NumberOfIntervals=10000, Tolerance=1e-7));
  end QuickshiftNoFriction;

  model TipInHeavyGenerator "Tip-in with 50 % more generator inertia (single block changed)"
    extends Examples.TipIn(Generator(J=1.5*0.00301159));
    annotation (experiment(StopTime=2, NumberOfIntervals=10000, Tolerance=1e-7));
  end TipInHeavyGenerator;

  model TipInReducedTorque "Tip-in with 10 % less engine torque"
    extends Examples.TipIn(engine(ef=0.9));
    annotation (experiment(StopTime=2, NumberOfIntervals=10000, Tolerance=1e-7));
  end TipInReducedTorque;

  model TipIn5Mass "Tip-in on the 5-mass reduced chain (centroid method) with its transformed damper law"
    extends Models.V4_5mass_centroid(redeclare Data.Manoeuvres.TipIn man);
    annotation (experiment(StopTime=2, NumberOfIntervals=10000, Tolerance=1e-7,
        __OpenModelica_simulationFlags(s="dassl")));
  end TipIn5Mass;

  annotation (Documentation(info="<html>
<p>Ways to make a variant:</p>
<ol>
<li><b>Click a block</b> in a copy of a model (or in an extended model) and change its value.
    In text: <code>Examples.TipIn(Generator(J=0.0045))</code>.</li>
<li><b>Change a record field</b>: <code>Quickshift(Primary_Damper(damper(sK=0.5)))</code>, <code>TipIn(engine(ef=0.9))</code>.</li>
<li><b>Swap a record</b> with <code>redeclare</code> or the dropdown in the block's dialog
    (another damper law in <code>Data.Dampers</code>, another manoeuvre in <code>Data.Manoeuvres</code>).</li>
<li><b>Change the structure</b> (add an absorber, a coupling, a branch): duplicate <code>Models.V4Baseline</code>
    under a new name and edit the diagram.</li>
</ol>
</html>"));
end Variants;
