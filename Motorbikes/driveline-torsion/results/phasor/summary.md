# Phasor (order-domain) analysis

Engine excitation: crank-torsion-rootcause (firing 'A', fire angles A1 315 deg, B1 695 deg, A2 495 deg, B2 155 deg), cylinders on nodes A1->CrankPin1, B1->CrankPin2, A2->CrankPin3, B2->CrankPin4. Orders 0.5..12, 3000..21000 rpm. Linear model (stage-1 damper rate, no friction disc, no lash). Operating range 8000..20000 rpm.

## Verification

* Phasor solver vs `modal.frf` (unit pin torque): max rel. difference 2.6e-11.
* Energy balance (input power = dissipated power, all rpm and orders): max rel. error 4.1e-14.
* Time domain: linear transient at constant speed (transient-model ripple excitation, 6000 and 10000 rpm), FFT over whole cycles vs phasor of the same excitation: amplitude within 5.24 %, phase within 2.67 deg for every order carrying > 10 % of the element's largest component; at 10000 rpm within 1.8 %. The 6000 rpm differences (+2..5 %) are physical: the transient applies the excitation synchronously with the actual crank angle, and the cyclic irregularity (crank angle oscillation +-0.7 deg at 6000 rpm, +-0.2 deg at 10000 rpm) modulates it into neighbouring orders, which the constant-speed phasor model does not contain. Phasor: < 0.1 s for both speeds; transient 9 s per speed.
* Modal superposition with diagonal damping vs exact solve: max rel. difference 3.0 % (non-proportional damping) -> amplitudes use the exact solve, the modal split is for interpretation only.

## Mode x order crossings in the operating range, ranked by the crank-nose torque (Segment2, amplitude of that order within +-3 % rpm)

| mode | f [Hz] | order | rpm | phase-star eff. | Segment2 [Nm] | Half_MainJournal1 [Nm] | RotSD2 [Nm] | Primary_Damper [Nm] | RotSD3 [Nm] | Chain [Nm] | RWD1 [Nm] | dissipated [W] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M5 | 771 | 3 | 15413 | 0.68 | 1203.4 | 1221.3 | 243.6 | 29.3 | 41.9 | 10.9 | 1.3 | 1372 |
| M5 | 771 | 3.5 | 13211 | 0.61 | 859.5 | 872.3 | 165.3 | 19.9 | 28.5 | 7.4 | 0.9 | 649 |
| M5 | 771 | 4 | 11560 | 0.72 | 682.2 | 692.5 | 141.2 | 17.0 | 24.4 | 6.3 | 0.8 | 454 |
| M5 | 771 | 5.5 | 8407 | 0.78 | 464.9 | 471.9 | 88.7 | 10.7 | 15.3 | 4.0 | 0.5 | 189 |
| M5 | 771 | 2.5 | 18495 | 0.25 | 446.8 | 453.5 | 92.6 | 11.1 | 16.0 | 4.1 | 0.5 | 197 |
| M5 | 771 | 4.5 | 10275 | 0.50 | 424.5 | 430.9 | 89.5 | 10.8 | 15.3 | 4.0 | 0.5 | 182 |
| M5 | 771 | 5 | 9248 | 0.50 | 353.8 | 359.1 | 72.0 | 8.7 | 12.3 | 3.2 | 0.4 | 120 |
| M6 | 860 | 3 | 17200 | 0.35 | 195.3 | 196.7 | 33.3 | 3.2 | 19.0 | 3.7 | 0.4 | 23 |
| M7 | 1301 | 5.5 | 14193 | 0.78 | 167.5 | 156.2 | 140.8 | 9.1 | 3.1 | 0.2 | 0.0 | 141 |
| M7 | 1301 | 4 | 19515 | 0.71 | 151.3 | 141.1 | 150.0 | 9.7 | 3.3 | 0.2 | 0.0 | 152 |
| M7 | 1301 | 4.5 | 17347 | 0.44 | 112.5 | 104.9 | 120.1 | 7.7 | 2.6 | 0.2 | 0.0 | 95 |
| M7 | 1301 | 5 | 15612 | 0.47 | 107.5 | 100.3 | 108.5 | 7.0 | 2.4 | 0.2 | 0.0 | 79 |
| M6 | 860 | 3.5 | 14743 | 0.51 | 93.3 | 94.0 | 23.8 | 2.3 | 14.3 | 2.8 | 0.3 | 9 |
| M8 | 1932 | 6.5 | 17837 | 0.57 | 89.5 | 69.7 | 131.8 | 5.3 | 1.8 | 0.1 | 0.0 | 98 |

## Dynamic torque per element (all orders superposed, linear)

| element | max half p-p in operating range [Nm] | at rpm | max total torque [Nm] | dominant order there |
|---|---:|---:|---:|---:|
| Segment2 | 1473.2 | 15400 | 1504.3 | 3 |
| Half_MainJournal1 | 1479.9 | 15400 | 1519.5 | 3 |
| RotSD2 | 487.3 | 15450 | 609.1 | 3 |
| Primary_Damper | 40.1 | 15425 | 175.7 | 3 |
| RotSD3 | 47.8 | 15450 | 190.4 | 3 |
| Chain | 13.8 | 15425 | 154.2 | 3 |
| RWD1 | 6.5 | 11525 | 144.7 | 0.5 |

## Operating point of figure 04

M5 (771 Hz) x order 3 at 15425 rpm: Segment2 torque 1203.4 Nm, loss angle (torque vs elastic torque) 0.4 deg, dissipated 1372 W.

## Phase-star efficiency of the crank modes at the main orders

| mode | f [Hz] | o0.5 | o1 | o1.5 | o2 | o2.5 | o3 | o3.5 | o4 | o4.5 | o5 | o5.5 | o6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 | 355 | 0.06 | 0.15 | 0.20 | 0.94 | 0.29 | 0.13 | 0.42 | 0.77 | 0.50 | 0.10 | 0.59 | 0.50 |
| M5 | 771 | 0.13 | 0.77 | 0.38 | 0.86 | 0.25 | 0.68 | 0.61 | 0.72 | 0.50 | 0.50 | 0.78 | 0.51 |
| M6 | 860 | 0.07 | 0.39 | 0.29 | 0.94 | 0.25 | 0.35 | 0.51 | 0.77 | 0.48 | 0.26 | 0.67 | 0.51 |
| M7 | 1301 | 0.13 | 0.68 | 0.40 | 0.86 | 0.17 | 0.61 | 0.62 | 0.71 | 0.44 | 0.47 | 0.78 | 0.49 |
| M8 | 1932 | 0.12 | 0.98 | 0.36 | 0.14 | 0.14 | 0.87 | 0.56 | 0.18 | 0.38 | 0.65 | 0.69 | 0.22 |
