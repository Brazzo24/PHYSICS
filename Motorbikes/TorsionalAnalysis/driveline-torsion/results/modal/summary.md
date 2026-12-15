# Modal summary

Model: 23 inertias, 22 elements, all referred to the crank (node ratios = 1, sheet values used as given).
Total inertia 27.1915 kg m^2, crank pins 4.9000e-03 kg m^2.

| mode | f undamped [Hz] | f damped [Hz] | zeta | max strain energy | max kinetic energy |
|---:|---:|---:|---:|---|---|
| 1 | 8.7 | 8.5 | 0.198 | Tyre_to_Ground (99 %) | Wheel (91 %) |
| 2 | 30.0 | 29.9 | 0.078 | RWD1 (78 %) | Generator (17 %) |
| 3 | 169.8 | 168.4 | 0.145 | Primary_Damper (72 %) | Sprock_HUB (29 %) |
| 4 | 366.9 | 363.4 | 0.116 | Chain (74 %) | Sprock_HUB (65 %) |
| 5 | 777.1 | 777.5 | 0.012 | Segment2 (46 %) | Generator (61 %) |
| 6 | 867.6 | 867.1 | 0.028 | RotSD3 (65 %) | SecondaryShaft (69 %) |
| 7 | 1317.4 | 1316.3 | 0.029 | Segment2 (23 %) | Primary_Gear (40 %) |
| 8 | 1938.5 | 1938.5 | 0.017 | Web2 (18 %) | Primary_Gear (25 %) |
| 9 | 2196.9 | 2188.0 | 0.066 | Disc_Package (94 %) | Clutch_PD (56 %) |
| 10 | 2748.0 | 2747.1 | 0.015 | CrankPin3-CrankPin4 (24 %) | MainJournal2 (33 %) |
| 11 | 4020.9 | 4020.1 | 0.020 | Web4 (23 %) | CrankPin3 (25 %) |
| 12 | 4573.0 | 4571.3 | 0.023 | Web1 (24 %) | MainJournal2 (21 %) |
| 13 | 5088.6 | 5086.3 | 0.023 | RotSD2 (30 %) | CRCS (48 %) |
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

## Order crossings below 1600 Hz (rpm <= 20000)

| mode | f [Hz] | order | rpm |
|---:|---:|---:|---:|
| 1 | 9 | 0.5 | 1038 |
| 2 | 30 | 0.5 | 3595 |
| 2 | 30 | 1 | 1797 |
| 2 | 30 | 1.5 | 1198 |
| 3 | 170 | 1 | 10188 |
| 3 | 170 | 1.5 | 6792 |
| 3 | 170 | 2 | 5094 |
| 3 | 170 | 2.5 | 4075 |
| 3 | 170 | 3 | 3396 |
| 3 | 170 | 3.5 | 2911 |
| 3 | 170 | 4 | 2547 |
| 3 | 170 | 4.5 | 2264 |
| 3 | 170 | 5 | 2038 |
| 3 | 170 | 5.5 | 1852 |
| 3 | 170 | 6 | 1698 |
| 4 | 367 | 1.5 | 14675 |
| 4 | 367 | 2 | 11006 |
| 4 | 367 | 2.5 | 8805 |
| 4 | 367 | 3 | 7337 |
| 4 | 367 | 3.5 | 6289 |
| 4 | 367 | 4 | 5503 |
| 4 | 367 | 4.5 | 4892 |
| 4 | 367 | 5 | 4402 |
| 4 | 367 | 5.5 | 4002 |
| 4 | 367 | 6 | 3669 |
| 5 | 777 | 2.5 | 18650 |
| 5 | 777 | 3 | 15542 |
| 5 | 777 | 3.5 | 13322 |
| 5 | 777 | 4 | 11656 |
| 5 | 777 | 4.5 | 10361 |
| 5 | 777 | 5 | 9325 |
| 5 | 777 | 5.5 | 8477 |
| 5 | 777 | 6 | 7771 |
| 6 | 868 | 3 | 17351 |
| 6 | 868 | 3.5 | 14873 |
| 6 | 868 | 4 | 13013 |
| 6 | 868 | 4.5 | 11568 |
| 6 | 868 | 5 | 10411 |
| 6 | 868 | 5.5 | 9464 |
| 6 | 868 | 6 | 8676 |
| 7 | 1317 | 4 | 19761 |
| 7 | 1317 | 4.5 | 17565 |
| 7 | 1317 | 5 | 15808 |
| 7 | 1317 | 5.5 | 14371 |
| 7 | 1317 | 6 | 13174 |

## Torque transmissibility peaks (1 Nm on the crank pins, damped)

| element | peak at [Hz] | peak gain [-] | static gain [-] |
|---|---:|---:|---:|
| Segment5 | 29.7 | 4.45 | 1.00 |
| RotSD2 | 29.7 | 4.59 | 1.00 |
| Primary_Damper | 29.7 | 4.86 | 1.00 |
| Disc_Package | 29.8 | 5.16 | 1.00 |
| Chain | 29.8 | 5.99 | 1.00 |
| RWD1 | 29.9 | 6.33 | 1.00 |
| Tyre_to_Ground | 8.4 | 2.97 | 0.99 |
