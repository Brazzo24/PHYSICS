# Python (scipy Radau) vs OpenModelica 1.27 (DASSL)

Both runs use rtol = 1e-7 and output every 0.2 ms, on the reduced transient chain (inputs.TRANSIENT_J_MIN). Differences are evaluated on the Python time grid.

| manoeuvre | element | peak Python [Nm] | peak OM [Nm] | max abs diff [Nm] | RMS diff / RMS signal |
|---|---|---:|---:|---:|---:|
| TipIn | RotSD2 | 228.2 | 228.2 | 0.00 | 6.0e-06 |
| TipIn | Primary_Damper | 230.9 | 230.9 | 0.00 | 1.2e-06 |
| TipIn | Chain | 229.5 | 229.5 | 0.00 | 7.1e-07 |
| TipIn | RWD1 | 235.4 | 235.4 | 0.00 | 8.4e-07 |
| TipIn | Tyre_to_Ground | 211.1 | 211.1 | 0.00 | 6.1e-08 |
| TipOut | RotSD2 | 167.8 | 167.8 | 0.00 | 9.0e-06 |
| TipOut | Primary_Damper | 170.4 | 170.4 | 0.00 | 1.3e-06 |
| TipOut | Chain | 150.8 | 150.8 | 0.00 | 6.4e-07 |
| TipOut | RWD1 | 134.2 | 134.2 | 0.00 | 4.0e-07 |
| TipOut | Tyre_to_Ground | 130.1 | 130.1 | 0.00 | 6.3e-08 |
| Quickshift | RotSD2 | 417.8 | 417.8 | 0.01 | 7.9e-06 |
| Quickshift | Primary_Damper | 379.8 | 379.8 | 0.00 | 1.4e-06 |
| Quickshift | Chain | 371.3 | 371.3 | 0.00 | 7.2e-07 |
| Quickshift | RWD1 | 379.2 | 379.2 | 0.00 | 1.0e-06 |
| Quickshift | Tyre_to_Ground | 261.5 | 261.5 | 0.00 | 1.3e-07 |
| TipInLinear | RotSD2 | 157.8 | 157.8 | 0.05 | 3.9e-05 |
| TipInLinear | Primary_Damper | 160.2 | 160.2 | 0.00 | 7.8e-06 |
| TipInLinear | Chain | 169.6 | 169.6 | 0.00 | 9.2e-06 |
| TipInLinear | RWD1 | 172.4 | 172.4 | 0.00 | 9.7e-06 |
| TipInLinear | Tyre_to_Ground | 206.2 | 206.2 | 0.00 | 5.8e-06 |
| Upshift45 | RotSD2 | 457.3 | 457.3 | 0.02 | 8.6e-06 |
| Upshift45 | Primary_Damper | 375.5 | 375.5 | 0.01 | 3.9e-06 |
| Upshift45 | Chain | 613.3 | 613.3 | 0.01 | 5.2e-06 |
| Upshift45 | RWD1 | 693.1 | 693.1 | 0.02 | 5.8e-06 |
| Upshift45 | Tyre_to_Ground | 221.8 | 221.8 | 0.00 | 3.0e-07 |

## Run time

| manoeuvre | Python Radau CPU [s] | OM simulation [s] | OM total incl. translate + compile [s] |
|---|---:|---:|---:|
| TipIn | 178.20 | 29.94 | 32.25 |
| TipOut | 239.35 | 30.21 | 32.45 |
| Quickshift | 238.64 | 37.95 | 40.29 |
| RunUp | (not run) | 74.90 | 77.17 |
| TipInLinear | 0.65 | 0.71 | 3.07 |
| Upshift45 | 234.11 | 29.16 | 31.59 |

## Linear transient vs. modal analysis

Ringing frequency of the RWD1 torque after the linear tip-in (zero crossings 1.1 to 1.6 s): Python 28.10 Hz, OpenModelica 28.10 Hz. Modal analysis, mode 2: undamped 29.96 Hz, zeta 0.078, damped 29.87 Hz.
