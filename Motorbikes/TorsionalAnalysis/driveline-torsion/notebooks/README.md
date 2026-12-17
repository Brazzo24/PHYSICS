# Driveline dynamics by hand: explanation notebooks

These notebooks build a feel for how the clutch, the primary damper (spring + friction disc) and the gearbox
dogs interact. They use **small partial models** (2–4 inertias, same numbers as the full chain) and **hand
calculations** that are checked against simulation at every step. The question behind them: *does reasoning
with energy, torque and inertia work, and when does it go wrong?*

## Notebooks

| # | notebook | what it settles |
|---|---|---|
| 1 | `01_two_inertias_and_a_spring.ipynb` | torque split ("an element carries what accelerates the inertia behind it"); reduced inertia and frequency; dynamic load factor vs. rise time; energy for steps and impacts, and the two classic mistakes; the dog impact with and without clutch slip |
| 2 | `02_primary_damper_spring_and_friction.ipynb` | hysteresis loop and $4T_f\varphi_a$ per cycle; step twist $2(T_{qs}-T_f)/k$; Coulomb decay and sticking; lock-up threshold and loss of isolation at high rpm; amplitude-dependent equivalent damping |
| 3 | `03_clutch_slip_torque_limiter.ipynb` | slip torque = $T_c$; sync time $J_{red}\Delta\omega/T_c$; heat $\tfrac12 J_{red}\Delta\omega^2$ (independent of $T_c$); engine torque during slip; when a stuck clutch breaks loose; dog impact with and without slip |
| 4 | `04_upshift_partial_model_and_hand_recipe.ipynb` | the upshift in a four-inertia model; **hand rule for the damper twist during slip**; regime map (clutch limit vs. impact limit); the second hit through the dog free play; energy account; comparison with the full model; **the hand-calculation recipe** |
| 5 | `05_asymmetric_damper_and_anti_hopping_clutch.ipynb` | two-rate damper (77 / 37 Nm/deg): harmonic-mean frequency, swing leaning to the soft side by √(k_d/k_c); load steps per side; anti-hopping clutch (178 / 15.4 Nm crank-referred): coast torque cap, engine falling away when drag > threshold; the upshift with both — slipper protects the soft coast side |

Read them in order; each takes 25–45 minutes. Notebook 5 adds the anti-hopping clutch and the asymmetric damper (data of 2026-12-15). Each ends with take-aways and exercises.

**Units.** Everything is referred to the crank, like the full model: $J n^2$, $k n^2$, $T n$, $\varphi/n$ for a
part at $n$ × crank speed. The primary damper (in the clutch basket, $n$ = 0.48) has 77 / 37 Nm/deg, ±5° and
30 Nm **at the damper** = 1016 / 488 Nm/rad, ±10.4° and 14.4 Nm at the crank. Damper twists are reported at
the damper where they are compared with the stop. (Corrected 2026-12-16: until then the damper data had been
used as if crank-referred.)

## The key results

| quantity | hand formula | checked |
|---|---|---|
| torque in an element | torque that accelerates everything behind it | nb 1 A |
| two-mass frequency | $f = \frac{1}{2\pi}\sqrt{k/J_{red}}$, $J_{red} = J_1J_2/(J_1+J_2)$ | nb 1 B (83 Hz; 100 Hz with RWD1 to ground; full chain 99 Hz) |
| step, no friction | peak = 2 × quasi-static; ramp: DLF $= 1+|\sin(\pi t_r/T_n)|/(\pi t_r/T_n)$ | nb 1 C |
| impact through a spring | $T_{max} = \Delta\omega\sqrt{k J_{red}}$ | nb 1 D |
| step with friction disc | $\delta_{max} = 2(T_{qs}-T_f)/k$ | nb 2 B |
| friction damper lock-up | ripple amplitude below $T_f (J_E+J_D)/J_D$ → damper rigid | nb 2 D |
| clutch slip | $T = T_c$; $t_s = J_{red}\Delta\omega/T_c$; $Q = \tfrac12 J_{red}\Delta\omega^2 \cdot T_c/(T_c - T_e)$ | nb 3 A, B |
| **damper twist in an upshift** | $\delta \approx (T_{qs}-T_f)(1+e^{-\pi\zeta/\sqrt{1-\zeta^2}})/k$, $T_{qs} \approx 0.93\,T_c$, ζ of the 165 Hz *slip* mode | nb 4 B (upper bound; simulation 20–25 % lower with the soft damper) |
| speed gained in dog free play | $T_e s = \tfrac12 J\Delta\omega^2$ | nb 4 D |
| two-rate spring | $f_{bi} = 2f_df_c/(f_d+f_c)$, $a_c/a_d = \sqrt{k_d/k_c}$ | nb 5 A |
| slipper in coast | coast torque ≤ $T_{cc}$; engine falls away at $(|T_{drag}|-T_{cc})/J_C$ | nb 5 C |

## Files

| file | purpose |
|---|---|
| `drivelab.py` | small lumped-chain simulator: springs, primary damper (spring + friction disc + stop), clutch (disc package + slip), dog (free play, ratio). Every result has an energy account that closes to ~1e-6 J, so any hand energy balance can be checked term by term. `values_from_full_model()` lumps the real chain from `../inputs.py`. |
| `test_drivelab.py` | the hand formulas against simulation — `python -m pytest -q` |
| `build_notebooks.py` | regenerates the notebooks from `_build/nbXX.py`; `--execute` also runs them; `--execute 03` only one |
| `_build/` | notebook sources — edit these rather than the `.ipynb` files |

## Running

```bash
pip install numpy scipy matplotlib jupyter nbformat nbclient pytest
cd notebooks
jupyter lab 01_two_inertias_and_a_spring.ipynb
```

The notebooks import `inputs.py` and `drivetorsion` from the parent folder. Notebook 4, section F, reads
`../results/upshift/study.csv` (written by `run_upshift_study.py`). All torques and speeds are
**crank-referred**, as in the full model.
