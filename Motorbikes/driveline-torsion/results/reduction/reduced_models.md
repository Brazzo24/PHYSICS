# Reduced model parameters

## 2-mass / rigid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Generic] | 2.7178e+01 | 7 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1110 | 1110 | 0.3846 |

## 2-mass / centroid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Generic] | 2.7178e+01 | 7 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 275.7 | 1110 | 0.3846 |

## 2-mass / modal

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3321e-02 | 16 nodes |
| G2[Clutch_PD..Generic] | 2.0973e-03 | 7 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 748.7 | 1110 | 0.3846 |

## 2-mass / fitted

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Generic] | 2.7178e+01 | 7 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 5506 | 1110 | 0.3846 |

## 3-mass / rigid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1220e-03 | 5 nodes |
| G3[Wheel..Generic] | 2.7173e+01 | 2 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1110 | 1110 | 0.3846 |
| RWD1 | 773 | 773 | 0.7552 |

## 3-mass / centroid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1220e-03 | 5 nodes |
| G3[Wheel..Generic] | 2.7173e+01 | 2 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 994.1 | 1110 | 0.3846 |
| RWD1 | 381.5 | 773 | 0.7552 |

## 3-mass / modal

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3321e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1207e-03 | 5 nodes |
| G3[Wheel..Generic] | 2.6887e-01 | 2 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1088 | 1110 | 0.3846 |
| RWD1 | 754.9 | 773 | 0.7552 |

## 3-mass / fitted

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1220e-03 | 5 nodes |
| G3[Wheel..Generic] | 2.7173e+01 | 2 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1114 | 1110 | 0.3846 |
| RWD1 | 720.2 | 773 | 0.7552 |

## 4-mass / rigid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1220e-03 | 5 nodes |
| G3[Wheel] | 2.7300e-01 | 1 nodes |
| G4[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1110 | 1110 | 0.3846 |
| RWD1 | 773 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 4-mass / centroid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1220e-03 | 5 nodes |
| G3[Wheel] | 2.7300e-01 | 1 nodes |
| G4[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 994.1 | 1110 | 0.3846 |
| RWD1 | 682 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 4-mass / modal

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3321e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1207e-03 | 5 nodes |
| G3[Wheel] | 2.7300e-01 | 1 nodes |
| G4[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1088 | 1110 | 0.3846 |
| RWD1 | 755 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 4-mass / fitted

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..Sprock_HUB] | 5.1220e-03 | 5 nodes |
| G3[Wheel] | 2.7300e-01 | 1 nodes |
| G4[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1160 | 1110 | 0.3846 |
| RWD1 | 643.3 | 773 | 0.7552 |
| Tyre_to_Ground | 857.1 | 857 | 6.288 |

## 5-mass / rigid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..SecondaryShaft] | 3.7720e-03 | 4 nodes |
| G3[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G4[Wheel] | 2.7300e-01 | 1 nodes |
| G5[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1110 | 1110 | 0.3846 |
| Chain | 4970 | 4970 | 0.1071 |
| RWD1 | 773 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 5-mass / centroid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..SecondaryShaft] | 3.7720e-03 | 4 nodes |
| G3[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G4[Wheel] | 2.7300e-01 | 1 nodes |
| G5[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1059 | 1110 | 0.3846 |
| Chain | 4266 | 4970 | 0.1071 |
| RWD1 | 773 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 5-mass / modal

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3321e-02 | 16 nodes |
| G2[Clutch_PD..SecondaryShaft] | 3.7717e-03 | 4 nodes |
| G3[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G4[Wheel] | 2.7300e-01 | 1 nodes |
| G5[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1081 | 1110 | 0.3846 |
| Chain | 6804 | 4970 | 0.1071 |
| RWD1 | 773 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 5-mass / fitted

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Primary_Gear] | 1.3333e-02 | 16 nodes |
| G2[Clutch_PD..SecondaryShaft] | 3.7720e-03 | 4 nodes |
| G3[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G4[Wheel] | 2.7300e-01 | 1 nodes |
| G5[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Primary_Damper | 1091 | 1110 | 0.3846 |
| Chain | 4441 | 4970 | 0.1071 |
| RWD1 | 759.7 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 7-mass / rigid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Generator] | 3.0116e-03 | 2 nodes |
| G2[Valvetrain..Primary_Gear] | 1.0322e-02 | 14 nodes |
| G3[Clutch_PD..PrimaryShaft] | 2.5520e-03 | 3 nodes |
| G4[SecondaryShaft] | 1.2200e-03 | 1 nodes |
| G5[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G6[Wheel] | 2.7300e-01 | 1 nodes |
| G7[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Segment2 | 9.48e+04 | 9.48e+04 | 0.1365 |
| Primary_Damper | 1110 | 1110 | 0.3846 |
| RotSD3 | 2.72e+04 | 2.72e+04 | 0.1002 |
| Chain | 4970 | 4970 | 0.1071 |
| RWD1 | 773 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 7-mass / centroid

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Generator] | 3.0116e-03 | 2 nodes |
| G2[Valvetrain..Primary_Gear] | 1.0322e-02 | 14 nodes |
| G3[Clutch_PD..PrimaryShaft] | 2.5520e-03 | 3 nodes |
| G4[SecondaryShaft] | 1.2200e-03 | 1 nodes |
| G5[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G6[Wheel] | 2.7300e-01 | 1 nodes |
| G7[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Segment2 | 5.155e+04 | 9.48e+04 | 0.1365 |
| Primary_Damper | 1082 | 1110 | 0.3846 |
| RotSD3 | 2.037e+04 | 2.72e+04 | 0.1002 |
| Chain | 4970 | 4970 | 0.1071 |
| RWD1 | 773 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 7-mass / modal

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Generator] | 3.0116e-03 | 2 nodes |
| G2[Valvetrain..Primary_Gear] | 1.0313e-02 | 14 nodes |
| G3[Clutch_PD..PrimaryShaft] | 2.5520e-03 | 3 nodes |
| G4[SecondaryShaft] | 1.2200e-03 | 1 nodes |
| G5[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G6[Wheel] | 2.7300e-01 | 1 nodes |
| G7[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Segment2 | 3.263e+04 | 9.48e+04 | 0.1365 |
| Primary_Damper | 1088 | 1110 | 0.3846 |
| RotSD3 | 1.72e+04 | 2.72e+04 | 0.1002 |
| Chain | 4970 | 4970 | 0.1071 |
| RWD1 | 773 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

## 7-mass / fitted

| node | J [kg m^2] | lumps |
|---|---:|---|
| G1[End_Segment1..Generator] | 3.0116e-03 | 2 nodes |
| G2[Valvetrain..Primary_Gear] | 1.0322e-02 | 14 nodes |
| G3[Clutch_PD..PrimaryShaft] | 2.5520e-03 | 3 nodes |
| G4[SecondaryShaft] | 1.2200e-03 | 1 nodes |
| G5[Sprock_HUB] | 1.3500e-03 | 1 nodes |
| G6[Wheel] | 2.7300e-01 | 1 nodes |
| G7[Generic] | 2.6900e+01 | 1 nodes |

| connection | k_c [Nm/rad] | element k [Nm/rad] | c [Nm s/rad] |
|---|---:|---:|---:|
| Segment2 | 5.46e+04 | 9.48e+04 | 0.1365 |
| Primary_Damper | 1088 | 1110 | 0.3846 |
| RotSD3 | 2.124e+04 | 2.72e+04 | 0.1002 |
| Chain | 4987 | 4970 | 0.1071 |
| RWD1 | 770.7 | 773 | 0.7552 |
| Tyre_to_Ground | 857 | 857 | 6.288 |

