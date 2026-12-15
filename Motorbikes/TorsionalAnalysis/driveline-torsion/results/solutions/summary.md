# Crank-nose countermeasures (phasor model, full chain, all orders 0.5..12)

Baseline: crank-nose mode M5 = 777 Hz; max dynamic torque (half p-p) in Segment2 1143 Nm at 15550 rpm; RotSD2 314 Nm, Primary_Damper 94 Nm, Chain 57 Nm (range 4000-20000 rpm).

| option | generator mode [Hz] | max Segment2 [Nm] | change | at rpm | at 20000 rpm [Nm] | max RotSD2 [Nm] | max Primary_Damper [Nm] | max Chain [Nm] | detail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A generator inertia x0.5 | 950 | 1121 | -2 % | 19050 | 711 | 443 | 132 | 73 |  |
| A generator inertia x0.7 | 877 | 1339 | +17 % | 17150 | 735 | 382 | 100 | 92 |  |
| A generator inertia x0.85 | 816 | 1354 | +18 % | 16325 | 869 | 299 | 97 | 61 |  |
| A generator inertia x1 | 777 | 1143 | +0 % | 15550 | 1093 | 314 | 94 | 57 |  |
| A generator inertia x1.25 | 726 | 1952 | +71 % | 20000 | 1952 | 228 | 91 | 50 |  |
| A generator inertia x1.5 | 687 | 5186 | +354 % | 20000 | 5186 | 547 | 273 | 69 |  |
| B Segment2 stiffness x0.5 | 632 | 9707 | +749 % | 18975 | 2316 | 1056 | 614 | 156 |  |
| B Segment2 stiffness x0.75 | 721 | 1808 | +58 % | 20000 | 1808 | 212 | 96 | 57 |  |
| B Segment2 stiffness x1 | 777 | 1143 | +0 % | 15550 | 1093 | 314 | 94 | 57 |  |
| B Segment2 stiffness x1.5 | 838 | 1631 | +43 % | 16775 | 993 | 392 | 96 | 78 |  |
| B Segment2 stiffness x2 | 883 | 1342 | +17 % | 17225 | 871 | 374 | 94 | 91 |  |
| B Segment2 stiffness x3 | 912 | 1187 | +4 % | 18275 | 941 | 345 | 116 | 57 |  |
| D Segment2 damping x2 | 777 | 1091 | -5 % | 20000 | 1091 | 291 | 94 | 57 | c = 0.273 Nm s/rad |
| D Segment2 damping x5 | 777 | 1085 | -5 % | 20000 | 1085 | 244 | 94 | 57 | c = 0.682 Nm s/rad |
| D Segment2 damping x10 | 777 | 1071 | -6 % | 20000 | 1071 | 199 | 94 | 57 | c = 1.365 Nm s/rad |
| E tuned absorber mu=0.05 | 848 | 1597 | +40 % | 20000 | 1597 | 208 | 92 | 54 | J_a 0.25 g m^2 (x1e-3 kg m^2), f_a 740 Hz, zeta_a 0.13, k_a 5.33e+03 Nm/rad |
| E tuned absorber mu=0.1 | 877 | 1530 | +34 % | 19925 | 1528 | 260 | 94 | 52 | J_a 0.49 g m^2 (x1e-3 kg m^2), f_a 706 Hz, zeta_a 0.17, k_a 9.71e+03 Nm/rad |
| E tuned absorber mu=0.2 | 894 | 1150 | +1 % | 18525 | 1032 | 259 | 92 | 48 | J_a 0.99 g m^2 (x1e-3 kg m^2), f_a 648 Hz, zeta_a 0.21, k_a 1.63e+04 Nm/rad |
| F isolating coupling k x0.03, zeta 0.15 | 152 | 68 | -94 % | 4525 | 55 | 282 | 79 | 56 | k 2844 Nm/rad, c 0.88 Nm s/rad, generator on coupling 155 Hz |
| F isolating coupling k x0.05, zeta 0.15 | 234 | 83 | -93 % | 4000 | 74 | 276 | 91 | 61 | k 4740 Nm/rad, c 1.13 Nm s/rad, generator on coupling 200 Hz |
| F isolating coupling k x0.1, zeta 0.15 | 317 | 160 | -86 % | 12675 | 132 | 259 | 92 | 55 | k 9480 Nm/rad, c 1.60 Nm s/rad, generator on coupling 282 Hz |
| F isolating coupling k x0.05, zeta 0.3 | 234 | 118 | -90 % | 20000 | 118 | 247 | 87 | 58 | k 4740 Nm/rad, c 2.27 Nm s/rad, generator on coupling 200 Hz |

## Map generator inertia x Segment2 stiffness (max Segment2 dynamic torque, % of baseline)

| inertia \ stiffness | x0.5 | x0.75 | x1 | x1.5 | x2 | x2.5 | x3 | x4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| x0.5 | 83 % (814 Hz) | 85 % (906 Hz) | 98 % (950 Hz) | 97 % (990 Hz) | 96 % (1008 Hz) | 75 % (1017 Hz) | 70 % (1023 Hz) | 66 % (1030 Hz) |
| x0.6 | 73 % (762 Hz) | 117 % (849 Hz) | 92 % (908 Hz) | 105 % (956 Hz) | 109 % (978 Hz) | 109 % (990 Hz) | 109 % (997 Hz) | 98 % (1007 Hz) |
| x0.7 | 125 % (720 Hz) | 104 % (811 Hz) | 117 % (877 Hz) | 105 % (924 Hz) | 111 % (950 Hz) | 112 % (964 Hz) | 110 % (973 Hz) | 109 % (984 Hz) |
| x0.85 | 770 % (670 Hz) | 94 % (761 Hz) | 118 % (816 Hz) | 108 % (885 Hz) | 104 % (912 Hz) | 110 % (929 Hz) | 112 % (940 Hz) | 109 % (954 Hz) |
| x1 | 849 % (632 Hz) | 158 % (721 Hz) | 100 % (777 Hz) | 143 % (838 Hz) | 117 % (883 Hz) | 98 % (900 Hz) | 104 % (912 Hz) | 110 % (927 Hz) |
| x1.25 | 815 % (585 Hz) | 980 % (670 Hz) | 171 % (726 Hz) | 116 % (791 Hz) | 147 % (826 Hz) | 157 % (846 Hz) | 145 % (855 Hz) | 108 % (891 Hz) |
| x1.5 | 761 % (551 Hz) | 1055 % (632 Hz) | 454 % (687 Hz) | 144 % (753 Hz) | 121 % (791 Hz) | 138 % (814 Hz) | 150 % (829 Hz) | 154 % (846 Hz) |

## G: primary-damper rate vs driveline ripple (linear, friction disc slipping, full load)

| damper rate [Nm/rad] | damper mode [Hz] | order-2 crossing [rpm] | max PD <= 8000 rpm [Nm] | max Chain <= 8000 | max RWD1 <= 8000 | max PD >= 8000 | max Chain >= 8000 | max RWD1 >= 8000 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1765 | 121 | 3618 | 68 | 39 | 47 | 57 | 18 | 6 |
| 2206 | 131 | 3931 | 84 | 45 | 55 | 64 | 20 | 6 |
| 2647 | 140 | 4211 | 95 | 49 | 60 | 70 | 22 | 7 |
| 3309 | 153 | 4580 | 99 | 53 | 62 | 77 | 24 | 8 |
| 4412 | 170 | 5094 | 94 | 57 | 63 | 87 | 29 | 9 |
| 5515 | 184 | 5513 | 92 | 57 | 62 | 99 | 35 | 11 |
