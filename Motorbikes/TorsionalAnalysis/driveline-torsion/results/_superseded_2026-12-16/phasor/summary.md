# Phasor (order-domain) analysis

Engine excitation: crank-torsion-rootcause (firing 'A', fire angles A1 315 deg, B1 695 deg, A2 495 deg, B2 155 deg), cylinders on nodes A1->CrankPin1, B1->CrankPin2, A2->CrankPin3, B2->CrankPin4. Orders 0.5..12, 4000..20000 rpm. Linear model (stage-1 damper rate, no friction disc, no lash). Operating range 4000..20000 rpm.

## Verification

* Phasor solver vs `modal.frf` (unit pin torque): max rel. difference 8.3e-12.
* Energy balance (input power = dissipated power, all rpm and orders): max rel. error 1.7e-14.
* Time domain: linear transient at constant speed (same per-cylinder excitation, orders <= 6, 6000 and 10000 rpm), FFT over whole cycles vs phasor of the same excitation: every order carrying > 25 % of an element's largest component within 5.4 % and 4.1 deg; smaller components (10..25 %) within 11 %. The differences are physical: the transient applies the excitation synchronously with the actual crank angle, and the cyclic irregularity (crank angle oscillation +-0.9 deg at 6000 rpm, +-0.4 deg at 10000 rpm) modulates it into neighbouring orders, which the constant-speed phasor model does not contain. Phasor: < 0.1 s for both speeds; transient 34 s per speed.
* Modal superposition with diagonal damping vs exact solve: max rel. difference 3.7 % (non-proportional damping) -> amplitudes use the exact solve, the modal split is for interpretation only.

## Mode x order crossings in the operating range, ranked by the crank-nose torque (Segment2, amplitude of that order within +-3 % rpm)

| mode | f [Hz] | order | rpm | phase-star eff. | Segment2 [Nm] | Half_MainJournal1 [Nm] | RotSD2 [Nm] | Primary_Damper [Nm] | RotSD3 [Nm] | Chain [Nm] | RWD1 [Nm] | dissipated [W] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M5 | 777 | 3 | 15542 | 0.65 | 869.4 | 881.6 | 144.5 | 50.3 | 78.4 | 19.8 | 2.3 | 1009 |
| M5 | 777 | 3.5 | 13322 | 0.61 | 636.1 | 645.1 | 98.0 | 34.2 | 53.2 | 13.4 | 1.6 | 479 |
| M5 | 777 | 4 | 11656 | 0.74 | 507.9 | 515.1 | 86.8 | 30.1 | 47.0 | 11.9 | 1.4 | 358 |
| M5 | 777 | 5.5 | 8477 | 0.78 | 345.9 | 350.8 | 53.2 | 18.6 | 29.0 | 7.3 | 0.9 | 141 |
| M5 | 777 | 2.5 | 18650 | 0.25 | 328.9 | 333.6 | 56.4 | 19.6 | 30.6 | 7.7 | 0.9 | 152 |
| M5 | 777 | 4.5 | 10361 | 0.51 | 307.3 | 311.6 | 54.3 | 18.9 | 29.3 | 7.4 | 0.9 | 139 |
| M5 | 777 | 5 | 9325 | 0.49 | 247.3 | 250.9 | 41.4 | 14.5 | 22.3 | 5.6 | 0.7 | 83 |
| M5 | 777 | 6.5 | 7173 | 0.71 | 196.3 | 199.1 | 34.6 | 12.1 | 18.8 | 4.7 | 0.6 | 57 |
| M6 | 868 | 3 | 17351 | 0.33 | 191.0 | 192.2 | 29.2 | 6.1 | 37.9 | 7.3 | 0.8 | 27 |
| M5 | 777 | 6 | 7771 | 0.52 | 175.2 | 177.7 | 30.5 | 10.6 | 16.6 | 4.2 | 0.5 | 44 |
| M5 | 777 | 7.5 | 6217 | 0.86 | 170.6 | 173.0 | 26.4 | 9.2 | 14.3 | 3.6 | 0.4 | 35 |
| M5 | 777 | 8.5 | 5485 | 0.84 | 104.9 | 106.4 | 18.8 | 6.5 | 10.3 | 2.6 | 0.3 | 17 |
| M7 | 1317 | 5.5 | 14371 | 0.77 | 104.2 | 96.8 | 78.2 | 12.2 | 4.0 | 0.3 | 0.0 | 82 |
| M6 | 868 | 3.5 | 14873 | 0.50 | 91.1 | 91.7 | 21.2 | 5.0 | 28.9 | 5.5 | 0.6 | 12 |

## Dynamic torque per element (all orders superposed, linear)

| element | max half p-p in operating range [Nm] | at rpm | max total torque [Nm] | dominant order there |
|---|---:|---:|---:|---:|
| Segment2 | 1143.1 | 15550 | 1205.5 | 3 |
| Half_MainJournal1 | 1153.4 | 15550 | 1212.2 | 3 |
| RotSD2 | 313.7 | 15575 | 433.7 | 3 |
| Primary_Damper | 93.9 | 4050 | 219.4 | 2 |
| RotSD3 | 93.8 | 15600 | 238.4 | 3 |
| Chain | 56.5 | 4000 | 170.0 | 0.5 |
| RWD1 | 62.7 | 4000 | 156.0 | 0.5 |

## Operating point of figure 04

M5 (777 Hz) x order 3 at 15550 rpm: Segment2 torque 868.9 Nm, loss angle (torque vs elastic torque) 0.4 deg, dissipated 1009 W.

## Phase-star efficiency of the crank modes at the main orders

| mode | f [Hz] | o0.5 | o1 | o1.5 | o2 | o2.5 | o3 | o3.5 | o4 | o4.5 | o5 | o5.5 | o6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 | 367 | 0.06 | 0.17 | 0.20 | 0.94 | 0.29 | 0.15 | 0.43 | 0.77 | 0.50 | 0.11 | 0.60 | 0.50 |
| M5 | 777 | 0.13 | 0.74 | 0.37 | 0.89 | 0.25 | 0.65 | 0.61 | 0.74 | 0.51 | 0.49 | 0.78 | 0.52 |
| M6 | 868 | 0.06 | 0.37 | 0.28 | 0.94 | 0.25 | 0.33 | 0.50 | 0.77 | 0.48 | 0.25 | 0.67 | 0.51 |
| M7 | 1317 | 0.13 | 0.71 | 0.40 | 0.83 | 0.16 | 0.63 | 0.62 | 0.68 | 0.43 | 0.49 | 0.77 | 0.48 |
| M8 | 1939 | 0.12 | 0.98 | 0.36 | 0.14 | 0.14 | 0.87 | 0.56 | 0.18 | 0.38 | 0.65 | 0.69 | 0.22 |
