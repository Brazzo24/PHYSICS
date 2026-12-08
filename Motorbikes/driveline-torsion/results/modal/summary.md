# Modal summary

Model: 23 inertias, 22 elements, all referred to the crank (node ratios = 1, sheet values used as given).
Total inertia 27.1915 kg m^2, crank pins 4.9000e-03 kg m^2.

| mode | f undamped [Hz] | f damped [Hz] | zeta | max strain energy | max kinetic energy |
|---:|---:|---:|---:|---|---|
| 1 | 8.6 | 8.5 | 0.198 | Tyre_to_Ground (99 %) | Wheel (91 %) |
| 2 | 26.8 | 26.8 | 0.063 | RWD1 (60 %) | Generator (18 %) |
| 3 | 102.3 | 101.0 | 0.172 | Primary_Damper (67 %) | ClutchPackage (24 %) |
| 4 | 354.5 | 350.7 | 0.120 | Chain (78 %) | Sprock_HUB (74 %) |
| 5 | 770.6 | 770.8 | 0.009 | Segment2 (46 %) | Generator (62 %) |
| 6 | 860.0 | 859.5 | 0.023 | RotSD3 (66 %) | SecondaryShaft (72 %) |
| 7 | 1301.0 | 1300.6 | 0.017 | Segment2 (24 %) | Primary_Gear (40 %) |
| 8 | 1932.3 | 1932.3 | 0.013 | Web2 (19 %) | Primary_Gear (24 %) |
| 9 | 2185.9 | 2181.2 | 0.057 | Disc_Package (95 %) | Clutch_PD (55 %) |
| 10 | 2746.8 | 2746.5 | 0.014 | CrankPin3-CrankPin4 (24 %) | MainJournal2 (33 %) |
| 11 | 4020.4 | 4019.7 | 0.020 | Web4 (23 %) | CrankPin3 (25 %) |
| 12 | 4572.5 | 4571.1 | 0.023 | Web1 (24 %) | MainJournal2 (21 %) |
| 13 | 5087.9 | 5086.2 | 0.022 | RotSD2 (30 %) | CRCS (48 %) |
| 14 | 5711.8 | 5710.0 | 0.025 | CrankPin1-CrankPin2 (39 %) | CrankPin1 (37 %) |
| 15 | 5730.3 | 5720.8 | 0.058 | Clutch_to_Primary (81 %) | PrimaryShaft (94 %) |
| 16 | 5918.2 | 5915.7 | 0.026 | CrankPin3-CrankPin4 (32 %) | CrankPin4 (33 %) |
| 17 | 17363.8 | 17362.4 | 0.013 | Half_MainJournal1 (77 %) | Valvetrain (70 %) |
| 18 | 20593.5 | 20592.7 | 0.009 | Segment4 (43 %) | Primary (87 %) |
| 19 | 36064.6 | 36057.4 | 0.020 | Segment1 (100 %) | End_Segment1 (100 %) |
| 20 | 65961.0 | 65938.6 | 0.026 | Segment3 (80 %) | Segment3-MainJournal1 (81 %) |
| 21 | 69158.7 | 69133.0 | 0.027 | Half_MainJournal3 (55 %) | MainJournal3-Segment4 (94 %) |
| 22 | 107709.7 | 107658.4 | 0.031 | Segment5 (82 %) | Segment5_End (96 %) |

Sensitivity rule: d ln f_r / d ln k_e = SE_e,r / 2 and d ln f_r / d ln J_i = -KE_i,r / 2. A +10 % change of an element with 60 % strain energy shifts that mode by about +3 %.

## Order crossings below 1600 Hz (rpm <= 21000)

| mode | f [Hz] | order | rpm |
|---:|---:|---:|---:|
| 1 | 9 | 0.5 | 1037 |
| 2 | 27 | 0.5 | 3221 |
| 2 | 27 | 1 | 1611 |
| 2 | 27 | 1.5 | 1074 |
| 3 | 102 | 0.5 | 12276 |
| 3 | 102 | 1 | 6138 |
| 3 | 102 | 1.5 | 4092 |
| 3 | 102 | 2 | 3069 |
| 3 | 102 | 2.5 | 2455 |
| 3 | 102 | 3 | 2046 |
| 3 | 102 | 3.5 | 1754 |
| 3 | 102 | 4 | 1535 |
| 3 | 102 | 4.5 | 1364 |
| 3 | 102 | 5 | 1228 |
| 3 | 102 | 5.5 | 1116 |
| 3 | 102 | 6 | 1023 |
| 4 | 355 | 1.5 | 14181 |
| 4 | 355 | 2 | 10636 |
| 4 | 355 | 2.5 | 8509 |
| 4 | 355 | 3 | 7091 |
| 4 | 355 | 3.5 | 6078 |
| 4 | 355 | 4 | 5318 |
| 4 | 355 | 4.5 | 4727 |
| 4 | 355 | 5 | 4254 |
| 4 | 355 | 5.5 | 3868 |
| 4 | 355 | 6 | 3545 |
| 5 | 771 | 2.5 | 18495 |
| 5 | 771 | 3 | 15413 |
| 5 | 771 | 3.5 | 13211 |
| 5 | 771 | 4 | 11560 |
| 5 | 771 | 4.5 | 10275 |
| 5 | 771 | 5 | 9248 |
| 5 | 771 | 5.5 | 8407 |
| 5 | 771 | 6 | 7706 |
| 6 | 860 | 2.5 | 20640 |
| 6 | 860 | 3 | 17200 |
| 6 | 860 | 3.5 | 14743 |
| 6 | 860 | 4 | 12900 |
| 6 | 860 | 4.5 | 11466 |
| 6 | 860 | 5 | 10320 |
| 6 | 860 | 5.5 | 9382 |
| 6 | 860 | 6 | 8600 |
| 7 | 1301 | 4 | 19515 |
| 7 | 1301 | 4.5 | 17347 |
| 7 | 1301 | 5 | 15612 |
| 7 | 1301 | 5.5 | 14193 |
| 7 | 1301 | 6 | 13010 |

## Torque transmissibility peaks (1 Nm on the crank pins, damped)

| element | peak at [Hz] | peak gain [-] | static gain [-] |
|---|---:|---:|---:|
| Segment5 | 26.7 | 5.97 | 1.00 |
| RotSD2 | 26.7 | 6.15 | 1.00 |
| Primary_Damper | 26.7 | 6.53 | 1.00 |
| Disc_Package | 26.8 | 6.84 | 1.00 |
| Chain | 26.8 | 7.66 | 1.00 |
| RWD1 | 26.8 | 8.01 | 1.00 |
| Tyre_to_Ground | 8.4 | 3.05 | 0.99 |
