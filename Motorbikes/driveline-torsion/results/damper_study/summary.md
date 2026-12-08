# Primary damper study

Bump stop at +-8.0 deg. Spring: stage 1 = sK x 1110 Nm/rad up to 4 deg, stage 2 = 2 x stage 1. Friction disc T_fric (Dahl, pre-sliding 0.05 deg). Engine T_max = 120 Nm x ef, coast -25 Nm.

Runs without bump stop. Utilisation u = required travel (max |twist| over TipIn, TipOut, Quickshift, RunUp) / phi_stop; u > 1 means bump-stop contact.

## Engine 100 % (120 Nm)

| T_fric [Nm] | min stage-1 rate, u = 1 [Nm/rad] | min stage-1 rate, u = 0.9 [Nm/rad] | damper mode at that rate: sliding / friction locked [Hz] | governing manoeuvre |
|---:|---:|---:|---|---|
| 0 | 1780 | 2107 | 121 / 121 | Quickshift |
| 5 | 1705 | 1997 | 119 / 203 | Quickshift |
| 10 | 1634 | 1916 | 117 / 236 | Quickshift |
| 20 | 1519 | 1797 | 114 / 440 | Quickshift |
| 30 | 1433 | 1712 | 112 / 465 | Quickshift |
| 40 | 1362 | 1625 | 110 / 481 | Quickshift |

## Engine 90 % (108 Nm)

| T_fric [Nm] | min stage-1 rate, u = 1 [Nm/rad] | min stage-1 rate, u = 0.9 [Nm/rad] | damper mode at that rate: sliding / friction locked [Hz] | governing manoeuvre |
|---:|---:|---:|---|---|
| 0 | 1598 | 1853 | 116 / 116 | Quickshift |
| 5 | 1519 | 1764 | 114 / 201 | Quickshift |
| 10 | 1431 | 1684 | 112 / 235 | Quickshift |
| 20 | 1304 | 1551 | 108 / 439 | Quickshift |
| 30 | 1220 | 1457 | 106 / 464 | Quickshift |
| 40 | 1171 | 1374 | 104 / 481 | Quickshift |

## Minimum stage-1 rate per manoeuvre (u = 1) [Nm/rad]

Shows how much the governing manoeuvre costs; nan = not reached within the swept range, <= = already fulfilled at the lowest swept rate.

| engine | T_fric [Nm] | TipIn | TipOut | Quickshift | RunUp |
|---|---:|---:|---:|---:|---:|
| 100 % | 0 | 1271 | 641 | 1780 | 988 |
| 100 % | 5 | 1252 | 633 | 1705 | 899 |
| 100 % | 10 | 1227 | 629 | 1634 | 854 |
| 100 % | 20 | 1148 | 611 | 1519 | 679 |
| 100 % | 30 | 1067 | 597 | 1433 | 616 |
| 100 % | 40 | 984 | 586 | 1362 | 588 |
| 90 % | 0 | 1123 | 574 | 1598 | 853 |
| 90 % | 5 | 1103 | 561 | 1519 | 766 |
| 90 % | 10 | 1074 | 557 | 1431 | 713 |
| 90 % | 20 | 984 | <= 555 | 1304 | 589 |
| 90 % | 30 | 891 | <= 555 | 1220 | <= 555 |
| 90 % | 40 | 796 | <= 555 | 1171 | <= 555 |

## Effect of the -10 % engine

| T_fric [Nm] | min rate 100 % [Nm/rad] | min rate 90 % [Nm/rad] | change |
|---:|---:|---:|---:|
| 0 | 1780 | 1598 | -10.2 % |
| 5 | 1705 | 1519 | -10.9 % |
| 10 | 1634 | 1431 | -12.5 % |
| 20 | 1519 | 1304 | -14.2 % |
| 30 | 1433 | 1220 | -14.9 % |
| 40 | 1362 | 1171 | -14.0 % |

## Quickshift: ignition-cut duration 10 to 80 ms (engine 90 %, T_fric 20 Nm)

Best/worst over the realistic range 20 to 80 ms.

| stage-1 rate [Nm/rad] | travel at 40 ms [deg] | best cut [deg] | worst cut [deg] | worst cut duration [ms] |
|---:|---:|---:|---:|---:|
| 1110 | 8.73 | 5.18 | 10.01 | 50 |
| 1388 | 7.71 | 4.57 | 8.57 | 45 |
| 1665 | 6.86 | 4.13 | 7.54 | 45 |
| 1942 | 6.16 | 3.56 | 6.66 | 45 |

Minimum stage-1 rate for the worst cut duration (no stop contact): 1528 Nm/rad
