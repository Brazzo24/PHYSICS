# Phasor (order-domain) analysis

Engine excitation: crank-torsion-rootcause (firing 'A', fire angles A1 315 deg, B1 695 deg, A2 495 deg, B2 155 deg), cylinders on nodes A1->CrankPin1, B1->CrankPin2, A2->CrankPin3, B2->CrankPin4. Orders 0.5..12, 4000..20000 rpm. Linear model (stage-1 damper rate, no friction disc, no lash). Operating range 4000..20000 rpm.

## Verification

* Phasor solver vs `modal.frf` (unit pin torque): max rel. difference 2.5e-11.
* Energy balance (input power = dissipated power, all rpm and orders): max rel. error 1.0e-14.
* Time domain: linear transient at constant speed (same per-cylinder excitation, orders <= 6, 6000 and 10000 rpm), FFT over whole cycles vs phasor of the same excitation: every order carrying > 25 % of an element's largest component within 7.4 % and 4.6 deg; smaller components (10..25 %) within 7 %. The differences are physical: the transient applies the excitation synchronously with the actual crank angle, and the cyclic irregularity (crank angle oscillation +-0.9 deg at 6000 rpm, +-0.4 deg at 10000 rpm) modulates it into neighbouring orders, which the constant-speed phasor model does not contain. Phasor: < 0.1 s for both speeds; transient 21 s per speed.
* Modal superposition with diagonal damping vs exact solve: max rel. difference 4.5 % (non-proportional damping) -> amplitudes use the exact solve, the modal split is for interpretation only.

## Mode x order crossings in the operating range, ranked by the crank-nose torque (Segment2, amplitude of that order within +-3 % rpm)

| mode | f [Hz] | order | rpm | phase-star eff. | Segment2 [Nm] | Half_MainJournal1 [Nm] | RotSD2 [Nm] | Primary_Damper [Nm] | RotSD3 [Nm] | Chain [Nm] | RWD1 [Nm] | dissipated [W] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M5 | 770 | 3 | 15409 | 0.68 | 1229.1 | 1247.5 | 250.1 | 28.4 | 40.6 | 10.5 | 1.3 | 1397 |
| M5 | 770 | 3.5 | 13207 | 0.61 | 878.8 | 892.1 | 169.5 | 19.3 | 27.6 | 7.1 | 0.9 | 662 |
| M5 | 770 | 4 | 11557 | 0.72 | 699.1 | 709.6 | 144.7 | 16.4 | 23.6 | 6.1 | 0.7 | 461 |
| M5 | 770 | 5.5 | 8405 | 0.78 | 476.4 | 483.6 | 91.7 | 10.4 | 14.8 | 3.8 | 0.5 | 194 |
| M5 | 770 | 2.5 | 18490 | 0.25 | 456.2 | 463.0 | 95.3 | 10.8 | 15.4 | 4.0 | 0.5 | 201 |
| M5 | 770 | 4.5 | 10272 | 0.50 | 434.4 | 440.9 | 92.2 | 10.5 | 14.9 | 3.9 | 0.5 | 187 |
| M5 | 770 | 5 | 9245 | 0.50 | 362.2 | 367.7 | 74.1 | 8.4 | 12.0 | 3.1 | 0.4 | 122 |
| M5 | 770 | 6.5 | 7112 | 0.71 | 272.6 | 276.7 | 58.7 | 6.6 | 9.6 | 2.5 | 0.3 | 75 |
| M5 | 770 | 6 | 7704 | 0.51 | 243.9 | 247.5 | 51.1 | 5.8 | 8.3 | 2.1 | 0.3 | 58 |
| M5 | 770 | 7.5 | 6163 | 0.86 | 230.2 | 233.7 | 44.8 | 5.1 | 7.3 | 1.9 | 0.2 | 46 |
| M6 | 860 | 3 | 17196 | 0.35 | 194.9 | 196.3 | 33.4 | 3.0 | 18.2 | 3.5 | 0.4 | 22 |
| M7 | 1301 | 5.5 | 14188 | 0.78 | 172.4 | 160.8 | 145.3 | 8.9 | 3.0 | 0.2 | 0.0 | 145 |
| M7 | 1301 | 4 | 19508 | 0.71 | 156.6 | 146.0 | 155.1 | 9.5 | 3.3 | 0.2 | 0.0 | 157 |
| M5 | 770 | 8.5 | 5438 | 0.83 | 147.8 | 150.0 | 31.9 | 3.6 | 5.2 | 1.3 | 0.2 | 22 |

## Dynamic torque per element (all orders superposed, linear)

| element | max half p-p in operating range [Nm] | at rpm | max total torque [Nm] | dominant order there |
|---|---:|---:|---:|---:|
| Segment2 | 1500.6 | 15400 | 1527.8 | 3 |
| Half_MainJournal1 | 1507.9 | 15400 | 1544.2 | 3 |
| RotSD2 | 497.5 | 15450 | 620.0 | 3 |
| Primary_Damper | 41.8 | 4000 | 174.6 | 2 |
| RotSD3 | 46.0 | 15450 | 188.5 | 3 |
| Chain | 26.1 | 4000 | 153.8 | 0.5 |
| RWD1 | 31.7 | 4000 | 144.4 | 0.5 |

## Operating point of figure 04

M5 (770 Hz) x order 3 at 15400 rpm: Segment2 torque 1220.0 Nm, loss angle (torque vs elastic torque) 0.4 deg, dissipated 1388 W.

## Phase-star efficiency of the crank modes at the main orders

| mode | f [Hz] | o0.5 | o1 | o1.5 | o2 | o2.5 | o3 | o3.5 | o4 | o4.5 | o5 | o5.5 | o6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 | 354 | 0.06 | 0.15 | 0.20 | 0.94 | 0.29 | 0.13 | 0.42 | 0.77 | 0.50 | 0.10 | 0.59 | 0.50 |
| M5 | 770 | 0.13 | 0.77 | 0.38 | 0.86 | 0.25 | 0.68 | 0.61 | 0.72 | 0.50 | 0.50 | 0.78 | 0.51 |
| M6 | 860 | 0.07 | 0.39 | 0.29 | 0.94 | 0.25 | 0.35 | 0.51 | 0.77 | 0.48 | 0.26 | 0.67 | 0.51 |
| M7 | 1301 | 0.13 | 0.68 | 0.40 | 0.86 | 0.17 | 0.61 | 0.62 | 0.71 | 0.44 | 0.47 | 0.78 | 0.49 |
| M8 | 1932 | 0.12 | 0.98 | 0.36 | 0.14 | 0.14 | 0.87 | 0.56 | 0.18 | 0.38 | 0.65 | 0.69 | 0.22 |
