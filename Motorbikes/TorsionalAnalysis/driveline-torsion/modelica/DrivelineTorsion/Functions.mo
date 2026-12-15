within DrivelineTorsion;
package Functions "Interpolation and order-excitation helpers"
  extends Modelica.Icons.FunctionsPackage;

  function interp "Piecewise linear interpolation with linear extrapolation (= drivetorsion.transient.interp)"
    input Real x;
    input Real xs[:];
    input Real ys[size(xs, 1)];
    output Real y;
  protected
    Integer i = 1;
  algorithm
    for j in 2:size(xs, 1) - 1 loop
      if x >= xs[j] then
        i := j;
      end if;
    end for;
    y := ys[i] + (ys[i + 1] - ys[i])/(xs[i + 1] - xs[i])*(x - xs[i]);
  end interp;

  function slope "Slope of the active segment of interp"
    input Real x;
    input Real xs[:];
    input Real ys[size(xs, 1)];
    output Real s;
  protected
    Integer i = 1;
  algorithm
    for j in 2:size(xs, 1) - 1 loop
      if x >= xs[j] then
        i := j;
      end if;
    end for;
    s := (ys[i + 1] - ys[i])/(xs[i + 1] - xs[i]);
  end slope;

  function cylTorques "Ripple torque per cylinder: sum_k Re((lf*G_k + s0*M_k) e^(j k phi))"
    input Real phi "crank angle [rad]";
    input Real lf "gas load factor Tprog/Tref";
    input Real s0 "ramp-in factor of the mass phasors";
    input Real orders[:] "engine orders";
    input Real p[:] "interpolated table row: per cylinder, per order: Re G, Im G, Re M, Im M";
    input Integer nCyl;
    output Real T[nCyl];
  protected
    Integer nK = size(orders, 1);
    Integer j;
    Real cr;
    Real ci;
  algorithm
    assert(size(p, 1) == 4*nCyl*nK, "excitation table has " + String(size(p, 1))
      + " data columns, expected 4*nCyl*nOrders = " + String(4*nCyl*nK));
    for c in 1:nCyl loop
      T[c] := 0;
      for k in 1:nK loop
        j := 4*((c - 1)*nK + k - 1);
        cr := lf*p[j + 1] + s0*p[j + 3];
        ci := lf*p[j + 2] + s0*p[j + 4];
        T[c] := T[c] + cr*cos(orders[k]*phi) - ci*sin(orders[k]*phi);
      end for;
    end for;
  end cylTorques;
end Functions;
