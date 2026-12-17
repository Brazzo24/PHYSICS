# Python (scipy Radau) vs OpenModelica 1.27 (DASSL)

Both runs use rtol = 1e-7 and output every 0.2 ms, on the reduced transient chain (inputs.TRANSIENT_J_MIN). Differences are evaluated on the Python time grid.

| manoeuvre | element | peak Python [Nm] | peak OM [Nm] | max abs diff [Nm] | RMS diff / RMS signal |
|---|---|---:|---:|---:|---:|
| TipIn | RotSD2 | 208.9 | 208.9 | 0.00 | 7.4e-06 |
| TipIn | Primary_Damper | 191.3 | 191.3 | 0.00 | 1.5e-06 |
| TipIn | Chain | 263.2 | 263.2 | 0.00 | 6.9e-07 |
| TipIn | RWD1 | 285.9 | 285.9 | 0.00 | 5.6e-07 |
| TipIn | Tyre_to_Ground | 204.0 | 204.0 | 0.00 | 1.1e-07 |
| TipOut | RotSD2 | 163.4 | 163.4 | 0.01 | 1.0e-05 |
| TipOut | Primary_Damper | 145.1 | 145.1 | 0.00 | 1.2e-06 |
| TipOut | Chain | 135.6 | 135.6 | 0.00 | 3.9e-07 |
| TipOut | RWD1 | 131.2 | 131.2 | 0.00 | 2.2e-07 |
| TipOut | Tyre_to_Ground | 130.5 | 130.5 | 0.00 | 6.5e-08 |
| Quickshift | RotSD2 | 414.9 | 415.0 | 0.04 | 1.9e-05 |
| Quickshift | Primary_Damper | 273.4 | 273.5 | 0.05 | 6.2e-06 |
| Quickshift | Chain | 255.1 | 255.1 | 0.00 | 1.4e-06 |
| Quickshift | RWD1 | 275.1 | 275.1 | 0.01 | 1.5e-06 |
| Quickshift | Tyre_to_Ground | 247.4 | 247.4 | 0.00 | 2.4e-07 |
| TipInLinear | RotSD2 | 168.9 | 168.9 | 0.06 | 4.7e-05 |
| TipInLinear | Primary_Damper | 172.0 | 172.0 | 0.00 | 9.7e-06 |
| TipInLinear | Chain | 181.4 | 181.4 | 0.00 | 1.1e-05 |
| TipInLinear | RWD1 | 184.2 | 184.2 | 0.00 | 1.2e-05 |
| TipInLinear | Tyre_to_Ground | 193.6 | 193.6 | 0.00 | 2.9e-06 |
| Upshift45 | RotSD2 | 411.7 | 411.7 | 0.02 | 1.0e-05 |
| Upshift45 | Primary_Damper | 326.1 | 326.1 | 0.02 | 2.5e-06 |
| Upshift45 | Chain | 351.1 | 351.1 | 0.01 | 5.4e-06 |
| Upshift45 | RWD1 | 459.5 | 459.5 | 0.03 | 7.4e-06 |
| Upshift45 | Tyre_to_Ground | 235.6 | 235.6 | 0.00 | 3.8e-07 |

## Run time

| manoeuvre | Python Radau CPU [s] | OM simulation [s] | OM total incl. translate + compile [s] |
|---|---:|---:|---:|
| TipIn | 175.26 | 34.19 | 43.36 |
| TipOut | 88.91 | 22.16 | 25.15 |
| Quickshift | 242.19 | 71.31 | 74.25 |
| RunUp | (not run) | 80.72 | 86.65 |
| TipInLinear | 0.48 | 0.95 | 4.02 |
| Upshift45 | 240.07 | 28.57 | 31.66 |

## Linear transient vs. modal analysis

Ringing frequency of the RWD1 torque after the linear tip-in (zero crossings 1.1 to 1.6 s): Python 26.72 Hz, OpenModelica 26.72 Hz. Modal analysis, mode 2: undamped 26.51 Hz, zeta 0.062, damped 26.46 Hz.
