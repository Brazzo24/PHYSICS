# Reduced models vs. full chain

Full chain: 23 inertias. Target mode for method 'modal': M3 (102.3 Hz, dominated by Primary_Damper).

## Cut suggestion (modes below 1000 Hz, element with the largest strain energy)

| mode | f [Hz] | element | strain-energy share |
|---:|---:|---|---:|
| 1 | 8.6 | Tyre_to_Ground | 99 % |
| 2 | 26.8 | RWD1 | 60 % |
| 3 | 102.3 | Primary_Damper | 67 % |
| 4 | 354.5 | Chain | 78 % |
| 5 | 770.6 | Segment2 | 46 % |
| 6 | 860.0 | RotSD3 | 66 % |

## 2-mass: cuts at Primary_Damper

Groups: G1 = End_Segment1 .. Primary_Gear (16 nodes); G2 = Clutch_PD .. Generic (7 nodes)

### Modes (reduced mode -> best-matching full mode; MAC on the expanded shape; KE = share of the full mode's kinetic energy in rigid group motion = cut quality)

| full mode | f full [Hz] | KE in groups | rigid f [Hz] (err, MAC) | centroid f [Hz] (err, MAC) | modal f [Hz] (err, MAC) | fitted f [Hz] (err, MAC) |
|---:|---:|---:|---|---|---|---|
| M2 | 26.8 | 0.81 | 45.9 (+71.1 %, 0.81) | 22.9 (-14.7 %, 0.81) | - | 102.3 (+281.1 %, 0.81) |
| M3 | 102.3 | 0.14 | - | - | 102.3 (-0.0 %, 1.00) | - |

### Torque transfer and transients

| method | Primary_Damper static gain err | Primary_Damper FRF RMS err 1-300 Hz [dB] | TipIn: required travel [deg] (full) | Quickshift: required travel [deg] (full) | twist RMS err TipIn | CPU speed-up |
|---|---:|---:|---:|---:|---:|---:|
| rigid | -0.0 % | 8.3 | 6.25 (8.61) | 6.79 (10.25) | 17.7 % | 2x |
| centroid | +0.0 % | 5.6 | 8.77 (8.61) | 9.15 (10.25) | 39.2 % | 2x |
| modal | -86.4 % | 15.7 | 6.25 (8.61) | 6.99 (10.25) | 11.9 % | 2x |
| fitted | -0.0 % | 11.5 | n/a | n/a | - | - |

Notes: fitted: Primary_Damper: k_c = 5506 Nm/rad is so far above the element rate that its law cannot be transferred (negative series compliance)

## 3-mass: cuts at Primary_Damper, RWD1

Groups: G1 = End_Segment1 .. Primary_Gear (16 nodes); G2 = Clutch_PD .. Sprock_HUB (5 nodes); G3 = Wheel .. Generic (2 nodes)

### Modes (reduced mode -> best-matching full mode; MAC on the expanded shape; KE = share of the full mode's kinetic energy in rigid group motion = cut quality)

| full mode | f full [Hz] | KE in groups | rigid f [Hz] (err, MAC) | centroid f [Hz] (err, MAC) | modal f [Hz] (err, MAC) | fitted f [Hz] (err, MAC) |
|---:|---:|---:|---|---|---|---|
| M2 | 26.8 | 0.92 | 27.5 (+2.5 %, 0.92) | 20.8 (-22.6 %, 0.92) | 28.1 (+4.6 %, 1.00) | 26.8 (-0.0 %, 0.92) |
| M3 | 102.3 | 1.00 | 103.3 (+0.9 %, 1.00) | 90.9 (-11.2 %, 0.99) | 102.3 (+0.0 %, 1.00) | 102.3 (+0.0 %, 1.00) |

### Torque transfer and transients

| method | Primary_Damper static gain err | Primary_Damper FRF RMS err 1-300 Hz [dB] | TipIn: required travel [deg] (full) | Quickshift: required travel [deg] (full) | twist RMS err TipIn | CPU speed-up |
|---|---:|---:|---:|---:|---:|---:|
| rigid | -0.0 % | 0.8 | 9.18 (8.61) | 11.06 (10.25) | 4.5 % | 1x |
| centroid | +0.0 % | 4.3 | 7.55 (8.61) | 6.11 (10.25) | 8.6 % | 1x |
| modal | -4.6 % | 1.1 | 8.97 (8.61) | 10.50 (10.25) | 3.7 % | 1x |
| fitted | -0.0 % | 0.6 | 9.04 (8.61) | 10.72 (10.25) | 2.8 % | 1x |

## 4-mass: cuts at Primary_Damper, RWD1, Tyre_to_Ground

Groups: G1 = End_Segment1 .. Primary_Gear (16 nodes); G2 = Clutch_PD .. Sprock_HUB (5 nodes); G3 = Wheel .. Wheel (1 nodes); G4 = Generic .. Generic (1 nodes)

### Modes (reduced mode -> best-matching full mode; MAC on the expanded shape; KE = share of the full mode's kinetic energy in rigid group motion = cut quality)

| full mode | f full [Hz] | KE in groups | rigid f [Hz] (err, MAC) | centroid f [Hz] (err, MAC) | modal f [Hz] (err, MAC) | fitted f [Hz] (err, MAC) |
|---:|---:|---:|---|---|---|---|
| M1 | 8.6 | 1.00 | 8.6 (+0.0 %, 1.00) | 8.6 (-0.0 %, 1.00) | 8.6 (+0.0 %, 1.00) | 8.6 (-0.0 %, 1.00) |
| M2 | 26.8 | 1.00 | 28.5 (+6.1 %, 1.00) | 26.8 (-0.1 %, 1.00) | 28.2 (+4.9 %, 1.00) | 26.8 (-0.0 %, 1.00) |
| M3 | 102.3 | 1.00 | 103.4 (+1.1 %, 1.00) | 97.6 (-4.6 %, 1.00) | 102.3 (-0.0 %, 1.00) | 102.3 (+0.0 %, 1.00) |

### Torque transfer and transients

| method | Primary_Damper static gain err | Primary_Damper FRF RMS err 1-300 Hz [dB] | TipIn: required travel [deg] (full) | Quickshift: required travel [deg] (full) | twist RMS err TipIn | CPU speed-up |
|---|---:|---:|---:|---:|---:|---:|
| rigid | -0.0 % | 1.2 | 8.63 (8.61) | 10.61 (10.25) | 4.4 % | 1x |
| centroid | +0.0 % | 0.7 | 8.20 (8.61) | 9.46 (10.25) | 2.3 % | 1x |
| modal | -0.0 % | 1.0 | 8.55 (8.61) | 10.51 (10.25) | 3.6 % | 1x |
| fitted | -0.0 % | 0.9 | 8.19 (8.61) | 9.39 (10.25) | 2.2 % | 1x |

## 5-mass: cuts at Primary_Damper, Chain, RWD1, Tyre_to_Ground

Groups: G1 = End_Segment1 .. Primary_Gear (16 nodes); G2 = Clutch_PD .. SecondaryShaft (4 nodes); G3 = Sprock_HUB .. Sprock_HUB (1 nodes); G4 = Wheel .. Wheel (1 nodes); G5 = Generic .. Generic (1 nodes)

### Modes (reduced mode -> best-matching full mode; MAC on the expanded shape; KE = share of the full mode's kinetic energy in rigid group motion = cut quality)

| full mode | f full [Hz] | KE in groups | rigid f [Hz] (err, MAC) | centroid f [Hz] (err, MAC) | modal f [Hz] (err, MAC) | fitted f [Hz] (err, MAC) |
|---:|---:|---:|---|---|---|---|
| M1 | 8.6 | 1.00 | 8.6 (+0.0 %, 1.00) | 8.6 (-0.0 %, 1.00) | 8.6 (+0.0 %, 1.00) | 8.6 (+0.0 %, 1.00) |
| M2 | 26.8 | 1.00 | 27.2 (+1.3 %, 1.00) | 26.8 (-0.1 %, 1.00) | 27.4 (+2.2 %, 1.00) | 26.8 (-0.0 %, 1.00) |
| M3 | 102.3 | 1.00 | 103.2 (+0.9 %, 1.00) | 101.5 (-0.8 %, 1.00) | 102.3 (+0.0 %, 1.00) | 102.3 (+0.0 %, 1.00) |
| M4 | 354.5 | 0.98 | 373.3 (+5.3 %, 0.98) | 348.4 (-1.7 %, 0.98) | 431.3 (+21.7 %, 0.98) | 354.5 (+0.0 %, 0.98) |

### Torque transfer and transients

| method | Primary_Damper static gain err | Primary_Damper FRF RMS err 1-300 Hz [dB] | TipIn: required travel [deg] (full) | Quickshift: required travel [deg] (full) | twist RMS err TipIn | CPU speed-up |
|---|---:|---:|---:|---:|---:|---:|
| rigid | -0.0 % | 0.3 | 8.60 (8.61) | 10.38 (10.25) | 1.2 % | 1x |
| centroid | +0.0 % | 0.1 | 8.54 (8.61) | 10.11 (10.25) | 1.0 % | 1x |
| modal | -0.0 % | 0.5 | 8.59 (8.61) | 10.40 (10.25) | 1.8 % | 1x |
| fitted | -0.0 % | 0.1 | 8.57 (8.61) | 10.15 (10.25) | 0.7 % | 1x |

## 7-mass: cuts at Tyre_to_Ground, RWD1, Primary_Damper, Chain, Segment2, RotSD3

Groups: G1 = End_Segment1 .. Generator (2 nodes); G2 = Valvetrain .. Primary_Gear (14 nodes); G3 = Clutch_PD .. PrimaryShaft (3 nodes); G4 = SecondaryShaft .. SecondaryShaft (1 nodes); G5 = Sprock_HUB .. Sprock_HUB (1 nodes); G6 = Wheel .. Wheel (1 nodes); G7 = Generic .. Generic (1 nodes)

### Modes (reduced mode -> best-matching full mode; MAC on the expanded shape; KE = share of the full mode's kinetic energy in rigid group motion = cut quality)

| full mode | f full [Hz] | KE in groups | rigid f [Hz] (err, MAC) | centroid f [Hz] (err, MAC) | modal f [Hz] (err, MAC) | fitted f [Hz] (err, MAC) |
|---:|---:|---:|---|---|---|---|
| M1 | 8.6 | 1.00 | 8.6 (+0.0 %, 1.00) | 8.6 (-0.0 %, 1.00) | 8.6 (+0.0 %, 1.00) | 8.6 (-0.0 %, 1.00) |
| M2 | 26.8 | 1.00 | 27.0 (+0.6 %, 1.00) | 26.8 (-0.0 %, 1.00) | 26.8 (-0.1 %, 1.00) | 26.8 (-0.0 %, 1.00) |
| M3 | 102.3 | 1.00 | 103.1 (+0.8 %, 1.00) | 102.2 (-0.1 %, 1.00) | 102.3 (-0.0 %, 1.00) | 102.3 (+0.0 %, 1.00) |
| M4 | 354.5 | 1.00 | 358.7 (+1.2 %, 1.00) | 353.2 (-0.4 %, 1.00) | 349.1 (-1.5 %, 1.00) | 354.5 (-0.0 %, 1.00) |
| M5 | 770.6 | 0.81 | 1015.2 (+31.7 %, 0.80) | 748.8 (-2.8 %, 0.81) | 596.0 (-22.7 %, 0.80) | 770.6 (-0.0 %, 0.81) |
| M6 | 860.0 | 0.99 | 958.6 (+11.5 %, 0.98) | 844.4 (-1.8 %, 0.99) | 786.6 (-8.5 %, 0.99) | 860.0 (+0.0 %, 0.99) |

### Torque transfer and transients

| method | Primary_Damper static gain err | Primary_Damper FRF RMS err 1-300 Hz [dB] | TipIn: required travel [deg] (full) | Quickshift: required travel [deg] (full) | twist RMS err TipIn | CPU speed-up |
|---|---:|---:|---:|---:|---:|---:|
| rigid | -0.0 % | 0.1 | 8.61 (8.61) | 10.30 (10.25) | 0.7 % | 1x |
| centroid | +0.0 % | 0.1 | 8.57 (8.61) | 10.17 (10.25) | 0.7 % | 1x |
| modal | +0.0 % | 0.2 | 8.58 (8.61) | 10.14 (10.25) | 0.8 % | 1x |
| fitted | -0.0 % | 0.1 | 8.58 (8.61) | 10.19 (10.25) | 0.7 % | 1x |
