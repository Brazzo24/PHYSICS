within CamtrainLib;
package Interfaces "Partial models (contracts between assemblies and systems)"
  extends GearMeshBenchmark.Icons.Package;

  partial model PartialShaftAssembly "A rotating shaft with one or more gears; meshes and loads connect to gearFrame"
    outer Environment env;
    parameter Real ratio "speed of this shaft / crank speed (signed, from tooth counts)";
    GearMeshBenchmark.Frame gearFrame "gear(s) of this shaft: connect meshes here"
      annotation (Placement(transformation(extent={{-10,-110},{10,-90}})));
    annotation (Icon(graphics={Ellipse(extent={{-80,80},{80,-80}}, lineColor={0,0,0}, thickness=1, fillColor={235,235,235},
          fillPattern=FillPattern.Solid), Ellipse(extent={{-25,25},{25,-25}}, lineColor={0,0,0}),
          Text(extent={{-150,130},{150,90}}, textString="%name"), Text(extent={{-70,-30},{70,-60}}, textString="i=%ratio")}));
  end PartialShaftAssembly;
end Interfaces;
