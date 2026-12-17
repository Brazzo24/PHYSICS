# Modal summary

Model: 23 inertias, 22 elements, all referred to the crank (node ratios = 1, sheet values used as given).
Total inertia 27.1915 kg m^2, crank pins 4.9000e-03 kg m^2.

| mode | f undamped [Hz] | f damped [Hz] | zeta | max strain energy | max kinetic energy |
|---:|---:|---:|---:|---|---|
| 1 | 8.6 | 8.5 | 0.198 | Tyre_to_Ground (99 %) | Wheel (91 %) |
| 2 | 26.5 | 26.5 | 0.062 | RWD1 (59 %) | Generator (18 %) |
| 3 | 99.3 | 98.1 | 0.173 | Primary_Damper (66 %) | ClutchPackage (25 %) |
| 4 | 354.2 | 350.4 | 0.120 | Chain (78 %) | Sprock_HUB (74 %) |
| 5 | 770.4 | 770.6 | 0.008 | Segment2 (46 %) | Generator (62 %) |
| 6 | 859.8 | 859.3 | 0.022 | RotSD3 (66 %) | SecondaryShaft (72 %) |
| 7 | 1300.5 | 1300.2 | 0.016 | Segment2 (24 %) | Primary_Gear (40 %) |
| 8 | 1932.1 | 1932.2 | 0.013 | Web2 (19 %) | Primary_Gear (24 %) |
| 9 | 2185.6 | 2181.1 | 0.057 | Disc_Package (95 %) | Clutch_PD (55 %) |
| 10 | 2746.7 | 2746.5 | 0.014 | CrankPin3-CrankPin4 (24 %) | MainJournal2 (33 %) |
| 11 | 4020.4 | 4019.7 | 0.020 | Web4 (23 %) | CrankPin3 (25 %) |
| 12 | 4572.5 | 4571.0 | 0.023 | Web1 (24 %) | MainJournal2 (21 %) |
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

## Order crossings below 1600 Hz (rpm <= 20000)

| mode | f [Hz] | order | rpm |
|---:|---:|---:|---:|
| 1 | 9 | 0.5 | 1037 |
| 2 | 27 | 0.5 | 3181 |
| 2 | 27 | 1 | 1591 |
| 2 | 27 | 1.5 | 1060 |
| 3 | 99 | 0.5 | 11922 |
| 3 | 99 | 1 | 5961 |
| 3 | 99 | 1.5 | 3974 |
| 3 | 99 | 2 | 2980 |
| 3 | 99 | 2.5 | 2384 |
| 3 | 99 | 3 | 1987 |
| 3 | 99 | 3.5 | 1703 |
| 3 | 99 | 4 | 1490 |
| 3 | 99 | 4.5 | 1325 |
| 3 | 99 | 5 | 1192 |
| 3 | 99 | 5.5 | 1084 |
| 4 | 354 | 1.5 | 14168 |
| 4 | 354 | 2 | 10626 |
| 4 | 354 | 2.5 | 8501 |
| 4 | 354 | 3 | 7084 |
| 4 | 354 | 3.5 | 6072 |
| 4 | 354 | 4 | 5313 |
| 4 | 354 | 4.5 | 4723 |
| 4 | 354 | 5 | 4251 |
| 4 | 354 | 5.5 | 3864 |
| 4 | 354 | 6 | 3542 |
| 5 | 770 | 2.5 | 18490 |
| 5 | 770 | 3 | 15409 |
| 5 | 770 | 3.5 | 13207 |
| 5 | 770 | 4 | 11557 |
| 5 | 770 | 4.5 | 10272 |
| 5 | 770 | 5 | 9245 |
| 5 | 770 | 5.5 | 8405 |
| 5 | 770 | 6 | 7704 |
| 6 | 860 | 3 | 17196 |
| 6 | 860 | 3.5 | 14739 |
| 6 | 860 | 4 | 12897 |
| 6 | 860 | 4.5 | 11464 |
| 6 | 860 | 5 | 10317 |
| 6 | 860 | 5.5 | 9379 |
| 6 | 860 | 6 | 8598 |
| 7 | 1301 | 4 | 19508 |
| 7 | 1301 | 4.5 | 17340 |
| 7 | 1301 | 5 | 15606 |
| 7 | 1301 | 5.5 | 14188 |
| 7 | 1301 | 6 | 13005 |

## Torque transmissibility peaks (1 Nm on the crank pins, damped)

| element | peak at [Hz] | peak gain [-] | static gain [-] |
|---|---:|---:|---:|
| Segment5 | 26.4 | 6.12 | 1.00 |
| RotSD2 | 26.4 | 6.31 | 1.00 |
| Primary_Damper | 26.4 | 6.69 | 1.00 |
| Disc_Package | 26.4 | 7.00 | 1.00 |
| Chain | 26.5 | 7.83 | 1.00 |
| RWD1 | 26.5 | 8.16 | 1.00 |
| Tyre_to_Ground | 8.4 | 3.06 | 0.99 |
