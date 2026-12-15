# Primary damper study

Bump stop at +-5.0 deg. Spring: inputs.PRIMARY_DAMPER table x sK; rate at small twist 4412 Nm/rad at sK = 1 (77 Nm/deg). Friction disc T_fric (Dahl, pre-sliding 0.05 deg). Engine T_max = 120 Nm x ef, coast -25 Nm.

Runs without bump stop. Utilisation u = required travel (max |twist| over TipIn, TipOut, Quickshift, RunUp) / phi_stop; u > 1 means bump-stop contact.

## Engine 100 % (120 Nm)

| T_fric [Nm] | min rate, u = 1 [Nm/rad] | min rate, u = 0.9 [Nm/rad] | damper mode at that rate: sliding / friction locked [Hz] | governing manoeuvre |
|---:|---:|---:|---|---|
| 0 | 4365 | 4911 | 169 / 169 | Quickshift |
| 15 | 4145 | 4658 | 166 / 431 | Quickshift |
| 30 | 3948 | 4397 | 163 / 469 | Quickshift |
| 45 | 3829 | 4252 | 161 / 2459 | Quickshift |
| 60 | 3757 | 4188 | 160 / 2548 | Quickshift |

## Minimum damper rate per manoeuvre (u = 1) [Nm/rad]

Shows how much the governing manoeuvre costs; nan = not reached within the swept range, <= = already fulfilled at the lowest swept rate.

| engine | T_fric [Nm] | TipIn | TipOut | Quickshift | RunUp |
|---|---:|---:|---:|---:|---:|
| 100 % | 0 | 2643 | <= 1765 | 4365 | nan |
| 100 % | 15 | 2452 | <= 1765 | 4145 | nan |
| 100 % | 30 | 2261 | <= 1765 | 3948 | nan |
| 100 % | 45 | 2073 | <= 1765 | 3829 | nan |
| 100 % | 60 | 1852 | <= 1765 | 3757 | nan |


## Quickshift: ignition-cut duration 10 to 80 ms (engine 100 %, T_fric 30 Nm)

Best/worst over the realistic range 20 to 80 ms.

| damper rate [Nm/rad] | travel at 40 ms [deg] | best cut [deg] | worst cut [deg] | worst cut duration [ms] |
|---:|---:|---:|---:|---:|
| 2206 | 8.12 | 4.20 | 8.12 | 40 |
| 4412 | 4.48 | 2.39 | 4.48 | 40 |

Minimum damper rate for the worst cut duration (no stop contact): 3864 Nm/rad
