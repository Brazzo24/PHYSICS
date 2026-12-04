# Motorcycle turning, quasi-static: notebooks for discussion

Step-by-step Jupyter notebooks that take the steady turn of a motorcycle apart **one effect at a time**.
The goal is not a high-fidelity model (use the full MBS model for that) but **transparent material with
plots** for discussions and presentations: *what does weight balance, throttle, trail, swingarm length
etc. actually do to yaw moment, steer angle and under/oversteer?*

| Notebook | Question |
|---|---|
| `01_kinematics_and_lean` | Lean and steer angle a turn needs: point mass → tyre width → gyro → hang-off → kinematic steer |
| `02_force_balance_and_weight_distribution` | Lateral force split, load transfer, friction circles, **yaw moment of drive/brake forces on a leaning bike (N_x)**, "which tyre works harder" maps |
| `03_tyres_camber_and_slip` | Camber thrust vs slip, required slip angles effect by effect, load sensitivity, combined slip |
| `04_under_and_oversteer` | Handling diagram, understeer-gradient waterfall, **weight distribution with/without load sensitivity**, throttle/brake, "bars held + throttle" |
| `05_yaw_moment_diagram` | Milliken-style yaw-moment diagram at fixed lean, N_β / N_δ, throttle shift, residual yaw moment of set-up changes, critical speed |
| `06_steering_torque_and_trail` | Steady steering torque split into contributions; trail, rake, front crown radius, speed, brake/throttle |
| `07_setup_studies` | Swingarm length (wheelbase, weight split, chain anti-squat, pitch → trail), tornado charts, interactive explorer |
| `08_front_brake_in_corner` | Trail-braking vs rolling through: load and lateral-force shift, braking envelope over lean, fork dive / pitch / rake / trail / wheelbase (`suspension_trim`), front contact patch forces, brake-force steering moment ("stand-up") |

All physics lives in **`mtq.py`** (one file, every equation written out, effect switches in `Effects`).
Baseline data are generic sports-bike values. Replace `Bike()` / `Tyre()` parameters with your own data;
the **tyre data (k_alpha, k_gamma, load sensitivity q, front vs rear) decides the sign of the baseline balance**.

Requirements: numpy, scipy, matplotlib, pandas (NB 07 table), optionally ipywidgets (NB 07 explorer).

Conventions: left turn, +y to turn centre, Fy > 0 towards centre, N > 0 yaws into the turn,
ax > 0 drive, steering torque > 0 = rider steers into the turn.
