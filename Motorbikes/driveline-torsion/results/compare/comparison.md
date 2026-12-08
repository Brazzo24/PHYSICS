# Python (scipy Radau) vs OpenModelica 1.27 (DASSL)

Both runs use rtol = 1e-7 and output every 0.2 ms, on the reduced transient chain (inputs.TRANSIENT_J_MIN). Differences are evaluated on the Python time grid.

| manoeuvre | element | peak Python [Nm] | peak OM [Nm] | max abs diff [Nm] | RMS diff / RMS signal |
|---|---|---:|---:|---:|---:|
| TipIn | RotSD2 | 367.9 | 367.9 | 0.02 | 8.9e-06 |
| TipIn | Primary_Damper | 357.8 | 357.9 | 0.03 | 6.0e-06 |
| TipIn | Chain | 276.7 | 276.7 | 0.00 | 2.9e-06 |
| TipIn | RWD1 | 310.9 | 310.9 | 0.01 | 3.4e-06 |
| TipIn | Tyre_to_Ground | 211.4 | 211.4 | 0.00 | 6.7e-07 |
| TipOut | RotSD2 | 148.3 | 148.3 | 0.02 | 1.9e-05 |
| TipOut | Primary_Damper | 151.1 | 151.1 | 0.01 | 6.9e-06 |
| TipOut | Chain | 135.0 | 135.0 | 0.00 | 5.8e-06 |
| TipOut | RWD1 | 135.7 | 135.7 | 0.00 | 4.7e-06 |
| TipOut | Tyre_to_Ground | 130.7 | 130.7 | 0.00 | 3.3e-06 |
| Quickshift | RotSD2 | 467.1 | 467.1 | 0.06 | 2.4e-05 |
| Quickshift | Primary_Damper | 481.2 | 481.2 | 0.11 | 1.6e-05 |
| Quickshift | Chain | 377.2 | 377.1 | 0.01 | 6.4e-06 |
| Quickshift | RWD1 | 455.5 | 455.5 | 0.02 | 5.8e-06 |
| Quickshift | Tyre_to_Ground | 265.2 | 265.2 | 0.00 | 7.7e-07 |
| RunUp | RotSD2 | 186.1 | 186.1 | 0.01 | 2.3e-05 |
| RunUp | Primary_Damper | 191.6 | 191.6 | 0.01 | 1.9e-05 |
| RunUp | Chain | 210.6 | 210.6 | 0.01 | 1.0e-05 |
| RunUp | RWD1 | 228.4 | 228.4 | 0.03 | 9.1e-06 |
| RunUp | Tyre_to_Ground | 136.8 | 136.8 | 0.00 | 3.4e-06 |
| TipInLinear | RotSD2 | 171.5 | 171.5 | 0.06 | 6.8e-05 |
| TipInLinear | Primary_Damper | 174.6 | 174.6 | 0.02 | 5.5e-05 |
| TipInLinear | Chain | 184.9 | 184.9 | 0.03 | 6.5e-05 |
| TipInLinear | RWD1 | 188.0 | 188.0 | 0.03 | 6.8e-05 |
| TipInLinear | Tyre_to_Ground | 200.7 | 200.7 | 0.01 | 1.8e-05 |

## Run time

| manoeuvre | Python Radau CPU [s] | OM simulation [s] | OM total incl. translate + compile [s] |
|---|---:|---:|---:|
| TipIn | 28.01 | 2.28 | 5.29 |
| TipOut | 27.86 | 2.70 | 5.66 |
| Quickshift | 58.78 | 3.79 | 7.06 |
| RunUp | 140.54 | 8.96 | 12.16 |
| TipInLinear | 0.78 | 0.49 | 3.53 |

## Linear transient vs. modal analysis

Ringing frequency of the RWD1 torque after the linear tip-in (zero crossings 1.1 to 1.6 s): Python 26.65 Hz, OpenModelica 26.65 Hz. Modal analysis, mode 2: undamped 26.84 Hz, zeta 0.063, damped 26.79 Hz.
