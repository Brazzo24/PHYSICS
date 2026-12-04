# Python (scipy Radau) vs OpenModelica 1.27 (DASSL)

Both runs use rtol = 1e-7 and output every 0.2 ms. Differences are evaluated on the Python time grid.

| manoeuvre | element | peak Python [Nm] | peak OM [Nm] | max abs diff [Nm] | RMS diff / RMS signal |
|---|---|---:|---:|---:|---:|
| TipIn | Segment5 | 295.1 | 295.0 | 0.22 | 8.7e-05 |
| TipIn | Primary_Damper | 287.2 | 287.2 | 0.11 | 2.7e-05 |
| TipIn | Chain | 303.4 | 303.4 | 0.03 | 2.1e-05 |
| TipIn | RWD1 | 316.3 | 316.3 | 0.06 | 2.4e-05 |
| TipIn | Tyre_to_Ground | 181.6 | 181.6 | 0.00 | 4.9e-06 |
| TipOut | Segment5 | 101.1 | 101.2 | 0.05 | 1.1e-04 |
| TipOut | Primary_Damper | 101.2 | 101.2 | 0.02 | 6.3e-05 |
| TipOut | Chain | 101.6 | 101.6 | 0.03 | 7.4e-05 |
| TipOut | RWD1 | 103.2 | 103.2 | 0.03 | 7.6e-05 |
| TipOut | Tyre_to_Ground | 105.1 | 105.1 | 0.01 | 1.7e-05 |
| TipInLinear | Segment5 | 155.9 | 155.9 | 0.06 | 7.4e-05 |
| TipInLinear | Primary_Damper | 161.4 | 161.4 | 0.03 | 6.4e-05 |
| TipInLinear | Chain | 172.2 | 172.2 | 0.04 | 7.6e-05 |
| TipInLinear | RWD1 | 175.4 | 175.4 | 0.04 | 7.9e-05 |
| TipInLinear | Tyre_to_Ground | 168.8 | 168.8 | 0.01 | 1.9e-05 |
| TipInRipple | Segment5 | 357.1 | 357.0 | 0.14 | 1.2e-04 |
| TipInRipple | Primary_Damper | 350.7 | 350.6 | 0.13 | 3.7e-05 |
| TipInRipple | Chain | 313.5 | 313.5 | 0.03 | 1.8e-05 |
| TipInRipple | RWD1 | 341.6 | 341.6 | 0.05 | 2.5e-05 |
| TipInRipple | Tyre_to_Ground | 183.0 | 183.0 | 0.00 | 4.6e-06 |

## Run time

| manoeuvre | Python Radau CPU [s] | OM simulation [s] | OM total incl. translate + compile [s] |
|---|---:|---:|---:|
| TipIn | 3.16 | 0.93 | 2.48 |
| TipOut | 2.49 | 0.73 | 2.42 |
| TipInLinear | 0.59 | 0.69 | 2.25 |
| TipInRipple | 13.62 | 2.95 | 4.49 |

## Linear transient vs. modal analysis

Ringing frequency of the RWD1 torque after the linear tip-in (zero crossings 1.1 to 1.6 s): Python 26.64 Hz, OpenModelica 26.64 Hz. Modal analysis, mode 2: undamped 26.84 Hz, zeta 0.063, damped 26.79 Hz.
