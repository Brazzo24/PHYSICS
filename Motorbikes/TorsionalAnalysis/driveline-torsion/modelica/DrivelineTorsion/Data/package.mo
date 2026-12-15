within DrivelineTorsion;
package Data "Record definitions and data sets (Dampers, Engines, Manoeuvres)"
  extends Modelica.Icons.MaterialPropertiesPackage;
  import Modelica.Units.SI;

  record Damper "Primary damper law (used by Components.PrimaryDamper)"
    extends Modelica.Icons.Record;
    parameter SI.Angle phiPts[:](each displayUnit="deg") "spring table: twist";
    parameter SI.Torque TPts[size(phiPts, 1)] "spring table: torque";
    parameter Real sK = 1 "scale factor on the spring table";
    parameter SI.Angle phiStop(displayUnit="deg") "bump stop starts at +-phiStop";
    parameter SI.RotationalSpringConstant kStop "bump stop stiffness";
    parameter SI.Torque Tfric "friction disc torque";
    parameter SI.Angle phiPresl(displayUnit="deg") "friction disc pre-sliding twist";
    parameter SI.AngularVelocity wEps = 0.01 "regularisation of |ddelta| in the friction law";
  end Damper;

  record Engine "Engine excitation: per-cylinder order phasors over rpm, read from a text table"
    extends Modelica.Icons.Record;
    parameter Integer nCyl "number of cylinders";
    parameter String cylNames[nCyl];
    parameter Real orders[:] "engine orders, in the column order of the table";
    parameter SI.Torque Tref "full-load mean torque; the gas phasors scale with Tprog/Tref";
    parameter String fileName "excitation table file (Modelica text table format)";
    parameter String tableName = "excitation" "name of the matrix in the file";
    parameter SI.Time tInit = 0.2 "ramp-in time of the mass phasors";
  end Engine;

  record Manoeuvre "Engine torque programme and speed (dyno) programme over time"
    extends Modelica.Icons.Record;
    parameter SI.Time tT[:] "torque table: time";
    parameter SI.Torque vT[size(tT, 1)] "torque table: mean engine torque (drive side scaled by ef)";
    parameter SI.Time tW[:] "speed table: time";
    parameter Real vW[size(tW, 1)] "speed table: crank speed [rpm]";
  end Manoeuvre;
end Data;
