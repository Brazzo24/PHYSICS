# Crank-nose countermeasures (phasor model, full chain, all orders 0.5..12)

Baseline: crank-nose mode M5 = 770 Hz; max dynamic torque (half p-p) in Segment2 1500 Nm at 15400 rpm; RotSD2 497 Nm, Primary_Damper 42 Nm, Chain 26 Nm (range 4000-20000 rpm).

| option | generator mode [Hz] | max Segment2 [Nm] | change | at rpm | at 20000 rpm [Nm] | max RotSD2 [Nm] | max Primary_Damper [Nm] | max Chain [Nm] | detail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A generator inertia x0.5 | 938 | 1786 | +19 % | 18775 | 649 | 835 | 77 | 33 |  |
| A generator inertia x0.7 | 856 | 1955 | +30 % | 17125 | 789 | 611 | 48 | 65 |  |
| A generator inertia x0.85 | 810 | 1709 | +14 % | 16200 | 886 | 449 | 45 | 28 |  |
| A generator inertia x1 | 770 | 1500 | +0 % | 15400 | 1107 | 497 | 42 | 26 |  |
| A generator inertia x1.25 | 719 | 2087 | +39 % | 20000 | 2087 | 336 | 38 | 24 |  |
| A generator inertia x1.5 | 680 | 7496 | +400 % | 20000 | 7496 | 1074 | 140 | 36 |  |
| B Segment2 stiffness x0.5 | 627 | 13059 | +770 % | 18825 | 1995 | 1807 | 276 | 69 |  |
| B Segment2 stiffness x0.75 | 715 | 1922 | +28 % | 20000 | 1922 | 297 | 41 | 26 |  |
| B Segment2 stiffness x1 | 770 | 1500 | +0 % | 15400 | 1107 | 497 | 42 | 26 |  |
| B Segment2 stiffness x1.5 | 833 | 2079 | +39 % | 16650 | 910 | 571 | 53 | 42 |  |
| B Segment2 stiffness x2 | 866 | 2151 | +43 % | 17250 | 848 | 662 | 54 | 71 |  |
| B Segment2 stiffness x3 | 897 | 2037 | +36 % | 17925 | 900 | 699 | 66 | 34 |  |
| D Segment2 damping x2 | 770 | 1300 | -13 % | 15400 | 1105 | 446 | 42 | 26 | c = 0.273 Nm s/rad |
| D Segment2 damping x5 | 770 | 1099 | -27 % | 20000 | 1099 | 351 | 41 | 26 | c = 0.682 Nm s/rad |
| D Segment2 damping x10 | 770 | 1085 | -28 % | 20000 | 1085 | 270 | 41 | 26 | c = 1.365 Nm s/rad |
| E tuned absorber mu=0.05 | 842 | 1636 | +9 % | 20000 | 1636 | 278 | 40 | 25 | J_a 0.24 g m^2 (x1e-3 kg m^2), f_a 734 Hz, zeta_a 0.13, k_a 5.17e+03 Nm/rad |
| E tuned absorber mu=0.1 | 863 | 1506 | +0 % | 19650 | 1474 | 312 | 39 | 24 | J_a 0.49 g m^2 (x1e-3 kg m^2), f_a 700 Hz, zeta_a 0.17, k_a 9.41e+03 Nm/rad |
| E tuned absorber mu=0.2 | 882 | 1150 | -23 % | 17825 | 975 | 332 | 36 | 23 | J_a 0.97 g m^2 (x1e-3 kg m^2), f_a 642 Hz, zeta_a 0.21, k_a 1.58e+04 Nm/rad |
| F isolating coupling k x0.03, zeta 0.15 | 177 | 86 | -94 % | 4100 | 58 | 370 | 34 | 25 | k 2844 Nm/rad, c 0.88 Nm s/rad, generator on coupling 155 Hz |
| F isolating coupling k x0.05, zeta 0.15 | 226 | 86 | -94 % | 4000 | 76 | 352 | 37 | 26 | k 4740 Nm/rad, c 1.13 Nm s/rad, generator on coupling 200 Hz |
| F isolating coupling k x0.1, zeta 0.15 | 314 | 156 | -90 % | 12425 | 135 | 322 | 39 | 26 | k 9480 Nm/rad, c 1.60 Nm s/rad, generator on coupling 282 Hz |
| F isolating coupling k x0.05, zeta 0.3 | 226 | 117 | -92 % | 20000 | 117 | 297 | 37 | 26 | k 4740 Nm/rad, c 2.27 Nm s/rad, generator on coupling 200 Hz |

## Map generator inertia x Segment2 stiffness (max Segment2 dynamic torque, % of baseline)

| inertia \ stiffness | x0.5 | x0.75 | x1 | x1.5 | x2 | x2.5 | x3 | x4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| x0.5 | 75 % (810 Hz) | 107 % (896 Hz) | 119 % (938 Hz) | 114 % (976 Hz) | 116 % (993 Hz) | 108 % (1002 Hz) | 95 % (1007 Hz) | 79 % (1014 Hz) |
| x0.6 | 62 % (757 Hz) | 115 % (847 Hz) | 119 % (896 Hz) | 129 % (942 Hz) | 127 % (963 Hz) | 125 % (975 Hz) | 121 % (982 Hz) | 118 % (991 Hz) |
| x0.7 | 99 % (715 Hz) | 98 % (806 Hz) | 130 % (856 Hz) | 129 % (911 Hz) | 131 % (936 Hz) | 129 % (950 Hz) | 128 % (959 Hz) | 123 % (969 Hz) |
| x0.85 | 845 % (666 Hz) | 82 % (755 Hz) | 114 % (810 Hz) | 135 % (869 Hz) | 134 % (898 Hz) | 134 % (915 Hz) | 132 % (926 Hz) | 132 % (939 Hz) |
| x1 | 870 % (627 Hz) | 128 % (715 Hz) | 100 % (770 Hz) | 139 % (833 Hz) | 143 % (866 Hz) | 135 % (884 Hz) | 136 % (897 Hz) | 138 % (912 Hz) |
| x1.25 | 879 % (580 Hz) | 1172 % (664 Hz) | 139 % (719 Hz) | 115 % (784 Hz) | 139 % (819 Hz) | 155 % (840 Hz) | 162 % (854 Hz) | 145 % (873 Hz) |
| x1.5 | 866 % (545 Hz) | 1201 % (626 Hz) | 500 % (680 Hz) | 114 % (745 Hz) | 122 % (782 Hz) | 133 % (805 Hz) | 142 % (821 Hz) | 155 % (840 Hz) |

## G: primary-damper rate vs driveline ripple (linear, friction disc slipping, full load)

| damper rate [Nm/rad] | damper mode [Hz] | order-2 crossing [rpm] | max PD <= 8000 rpm [Nm] | max Chain <= 8000 | max RWD1 <= 8000 | max PD >= 8000 | max Chain >= 8000 | max RWD1 >= 8000 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 407 | 22 | 657 | 15 | 13 | 13 | 36 | 11 | 5 |
| 508 | 81 | 2438 | 18 | 15 | 16 | 36 | 11 | 5 |
| 610 | 85 | 2556 | 22 | 17 | 18 | 36 | 12 | 5 |
| 762 | 91 | 2723 | 29 | 21 | 23 | 37 | 12 | 6 |
| 1016 | 99 | 2980 | 42 | 26 | 32 | 39 | 13 | 6 |
| 1271 | 107 | 3215 | 54 | 31 | 39 | 42 | 15 | 7 |
