# Python (scipy Radau) vs OpenModelica 1.27 (DASSL)

Both runs use rtol = 1e-7 and output every 0.2 ms, on the reduced transient chain (inputs.TRANSIENT_J_MIN). Differences are evaluated on the Python time grid.

| manoeuvre | element | peak Python [Nm] | peak OM [Nm] | max abs diff [Nm] | RMS diff / RMS signal |
|---|---|---:|---:|---:|---:|
| TipIn | RotSD2 | 207.2 | 207.2 | 0.00 | 4.5e-06 |
| TipIn | Primary_Damper | 197.0 | 197.0 | 0.00 | 1.3e-06 |
| TipIn | Chain | 239.6 | 239.6 | 0.00 | 5.3e-07 |
| TipIn | RWD1 | 260.0 | 260.0 | 0.00 | 4.6e-07 |
| TipIn | Tyre_to_Ground | 203.6 | 203.6 | 0.00 | 5.8e-08 |
| TipOut | RotSD2 | 168.5 | 168.5 | 0.00 | 5.1e-06 |
| TipOut | Primary_Damper | 166.6 | 166.6 | 0.00 | 1.5e-06 |
| TipOut | Chain | 149.9 | 149.9 | 0.00 | 6.1e-07 |
| TipOut | RWD1 | 133.8 | 133.8 | 0.00 | 1.6e-07 |
| TipOut | Tyre_to_Ground | 130.0 | 130.0 | 0.00 | 6.1e-08 |
| Quickshift | RotSD2 | 328.7 | 328.7 | 0.02 | 1.4e-05 |
| Quickshift | Primary_Damper | 251.8 | 251.8 | 0.01 | 5.3e-06 |
| Quickshift | Chain | 254.5 | 254.5 | 0.00 | 1.5e-06 |
| Quickshift | RWD1 | 270.7 | 270.7 | 0.00 | 1.2e-06 |
| Quickshift | Tyre_to_Ground | 247.2 | 247.2 | 0.00 | 1.5e-07 |
| TipInLinear | RotSD2 | 157.8 | 157.9 | 0.07 | 3.0e-05 |
| TipInLinear | Primary_Damper | 160.2 | 160.2 | 0.00 | 6.5e-06 |
| TipInLinear | Chain | 169.6 | 169.6 | 0.00 | 7.4e-06 |
| TipInLinear | RWD1 | 172.4 | 172.4 | 0.00 | 7.7e-06 |
| TipInLinear | Tyre_to_Ground | 206.2 | 206.2 | 0.00 | 4.3e-06 |
| Upshift45 | RotSD2 | 342.7 | 342.7 | 0.03 | 2.3e-05 |
| Upshift45 | Primary_Damper | 265.4 | 265.4 | 0.03 | 1.3e-05 |
| Upshift45 | Chain | 449.4 | 449.4 | 0.04 | 1.5e-05 |
| Upshift45 | RWD1 | 520.8 | 520.8 | 0.09 | 1.9e-05 |
| Upshift45 | Tyre_to_Ground | 226.8 | 226.8 | 0.00 | 1.6e-06 |

## Run time

| manoeuvre | Python Radau CPU [s] | OM simulation [s] | OM total incl. translate + compile [s] |
|---|---:|---:|---:|
| TipIn | 212.93 | 42.53 | 54.34 |
| TipOut | 137.11 | 33.64 | 38.60 |
| Quickshift | 354.64 | 79.40 | 83.24 |
| RunUp | (not run) | 106.62 | 111.26 |
| TipInLinear | 0.65 | 0.86 | 4.41 |
| Upshift45 | 235.32 | 38.31 | 41.72 |

## Linear transient vs. modal analysis

Ringing frequency of the RWD1 torque after the linear tip-in (zero crossings 1.1 to 1.6 s): Python 28.10 Hz, OpenModelica 28.10 Hz. Modal analysis, mode 2: undamped 29.96 Hz, zeta 0.078, damped 29.87 Hz.
