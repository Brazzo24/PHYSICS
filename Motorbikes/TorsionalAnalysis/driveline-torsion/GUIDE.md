# Which calculation approach for which question?

This guide helps you choose the **cheapest model that still answers the question reliably**, from a hand formula to the full nonlinear transient. Every accuracy figure below comes from our own checks against the full chain (`REDUCTION.md`, `results/reduction/`, `results/damper_study/`). They hold for the current inputs, so re-check them after large changes.

---

## 1. Classify the question (four questions, in this order)

1. **What output do you need?**
   * a frequency or mode shape
   * a static or mean deflection or torque
   * a peak value during an event
   * an amplitude over rpm (steady state)
   * a local contact load (stop, lash, impact)
   * a crank stress
2. **Which frequency band matters?** List the modes in that band. Each mode needs its dominant soft element as a cut (`reduce.suggest_cuts`). Check that **KE in groups ≥ 0.95** for every mode you need.
3. **Is the behaviour linear in the range you care about?** It is *not* linear if any of these happen:
   * the torque crosses zero through a lash (RWD1, gear backlash)
   * the damper touches the bump stop
   * the damper changes spring stage (4° here)
   * the friction disc switches between sticking and slipping

   Nonlinear behaviour means a time-domain solution.
4. **Do you need one answer, or many (a sweep or optimisation)?** For many runs, reduce the model and use OpenModelica with `-override`. It runs 10 to 15 times faster than Python on the full chain, and the reduced 5-mass model gains another 2.4 to 8.7 times.

```mermaid
flowchart TD
    Q["Question"] --> A{"Output?"}
    A -->|"frequency / mode"| F{"Only a parameter change<br/>of the existing layout?"}
    F -->|yes| L0a["L0 energy rule<br/>f_new = f * sqrt(1 + SE * dk/k)"]
    F -->|"no, new layout"| L4["L4 full chain modal"]
    A -->|"static / mean deflection"| L0b["L0 spring table<br/>plus friction band"]
    A -->|"peak in an event"| N{"Single torque step,<br/>no stop contact?"}
    N -->|yes| L0c["L0 DAF rule, confirm with L3"]
    N -->|"no: quickshift, multi-step, stop contact"| L3["L3 5-mass or L5 full transient<br/>with timing sweep"]
    A -->|"amplitude over rpm"| R{"Linear?<br/>no friction locking, no lash"}
    R -->|yes| L4b["L4 FRF + Campbell"]
    R -->|no| L5r["L5 run-up transient"]
    A -->|"stop / lash impact loads"| L5c["L5 full or L3 centroid<br/>not rigid lumping"]
    A -->|"crank torsion / stress"| L5d["full chain + crank-torsion-rootcause<br/>no driveline reduction"]
```

---

## 2. The model ladder

| level | model | what it contains | valid band | cost | how good it is here |
|---|---|---|---|---|---|
| **L0** | hand formulas (section 4) | spring table, strain energy share SE from one modal run, SDOF formulas | one mode or quasi-static | seconds | frequency change within 0.5 %. Static deflection exact. Tip-in peak +3 % (conservative). |
| **L1** | 2-mass **modal** (cut at Primary_Damper) | engine 0.0133 / clutch side 0.0021 kg m², k 749 Nm/rad | **only** the damper mode (102 Hz) | seconds | Exact at the baseline. Wrong statics (−86 %), no shuffle, travel −27 to −34 %. |
| **L2** | 4-mass **rigid** (cuts at PD, RWD1, Tyre) | 0.0133 / 0.0051 / 0.273 / 26.9 kg m²; 1110 / 773 / 857 Nm/rad | modes below about 150 Hz (tyre, shuffle, damper) | hand / spreadsheet | Frequencies +1 to 6 %. Travel 0 to +4 % (conservative). |
| **L3** | 5-mass **centroid** (cuts at PD, Chain, RWD1, Tyre) | `python export_modelica.py 5-mass centroid` | modes up to about 400 Hz | OM 1 to 2 s per manoeuvre | Modes within 1.7 %. Travel within 1.4 %. Stop impact torque within 1 %. |
| **L4** | full chain, linear (`run_modal.py`) | 23 inertias: modes, energies, FRF, Campbell | everything, but linear (stage-1 rates, friction slipping) | 3 s | Reference for frequencies, mode shapes and linear amplitudes. |
| **L4p** | full chain, **phasor / order domain** (`run_phasor.py`, see `PHASOR.md`) | real engine excitation per cylinder (firing order, gas + mass torque), all orders, steady state | everything, linear, constant speed | about 1 s for 17,000 rpm × order points | Matches the time domain within 1.8 % (10,000 rpm) and 5 % (6000 rpm, cyclic irregularity). Phase star, power flow, modal split. |
| **L5** | full chain, nonlinear transient (`run_transient.py`, Modelica `DrivelineTorsion`) | lash, progressive damper, bump stop, friction, ripple | everything up to about 5.7 kHz (tiny inertias merged) | OM 2 to 9 s, Python 30 to 140 s per manoeuvre | Reference for peaks, contacts and friction. Python and OM agree within 0.11 Nm. |
| **L5s** | sweeps (`run_damper_study.py`) | L5 in OM with parameter overrides | as L5 | about 40 min for 624 runs | Design maps, minimum stiffness, isolation trade-off. |

**Rule of thumb:**
1. Answer at the lowest level that covers the band and the nonlinearity.
2. Confirm **once** at the next level up.
3. Move up a level whenever the check in section 5 fails.

---

## 3. Typical questions and the approach for each

| # | question | approach | quick answer | confirm with | pitfalls |
|---|---|---|---|---|---|
| 1 | *What happens to the **damper frequency** if its stiffness changes by X %?* | L0 energy rule with SE from `results/modal/strain_energy_share.csv` | f_new = f·√(1 + SE·X). Damper mode M3: SE = 0.67 | L4 (rerun with the new k) | Do **not** use f ∝ √k (L1): for −20 % it gives −10.6 %, the truth is −7.0 %. The energy rule gives −7.0 %. |
| 2 | *…and the **shuffle** frequency?* | L0 energy rule | M2: SE(PD) = 0.28 → −20 % k gives −2.8 % (truth −3.3 %) | L4 | The damper stiffness also moves the shuffle, but only by its share. |
| 3 | *What **mean / static deflection** at torque T?* | L0 spring table (any level gives the same) | δ = T_spring⁻¹(T/sK). Friction adds a hysteresis band of ±T_fric/k_stage | none needed | Use the progressive table, not the stage-1 k (stage 2 above 4°). Inertia torques are negligible below about 10 Hz. |
| 4 | *How much **peak deflection** in a tip-in (single torque step) after reducing the stiffness?* | L0 DAF rule (section 4), then L3 | T_peak = T₀ + DAF·(T₁ − T₀), δ_peak = T_spring⁻¹(T_peak). DAF = 2 when the torque crosses zero through a lash. | L3 transient (within 1.4 %) or L5 | The overshoot comes from the RWD1 lash impact, not from the damper mode. Without lash use the ramp DAF (section 4). |
| 5 | *Peak deflection in a **quickshift** or any multi-step event?* | L3 or L5 transient **with a sweep of the event timing** | no reliable hand formula | L5 at the worst timing | The result swings by a factor of about 2 with the cut duration (37 ms period = shuffle). One timing is not enough. |
| 6 | *Lowest stiffness that **does not hit the bump stop** across all manoeuvres?* | L5s (`run_damper_study.py`) | `results/damper_study/summary.md`; re-plot for another stop angle with `--plot-only` | L5 single runs at the chosen design, stop active | The study runs without the stop, so it gives required travel. Check stop contacts separately. |
| 7 | *At which **rpm** does an engine order hit the damper mode?* | L0 rpm = 60·f/order, with f from question 1 | e.g. order 2 × 102 Hz → 3060 rpm | L4 Campbell | With a locked friction disc the damper mode moves up (question 9). |
| 8 | *How much **ripple reaches the gearbox / chain** over rpm?* | L4p (real excitation, all orders) if T_fric = 0; otherwise L5 run-up | L4: torque transfer × order amplitude | L5 run-up | Friction locks the damper for small amplitudes, so the linear FRF (no friction) overestimates isolation. Above 6000 rpm: about 3 Nm without friction against 10 to 14 Nm with 20 to 40 Nm friction. |
| 9 | *Does the **friction disc lock** the damper, and what frequency results?* | L0 for the locked frequency, L5 to see whether it locks | Locked rate ≈ k + T_fric/φ_presl (e.g. 1110 + 20/0.00087 ≈ 24,000 Nm/rad → about 440 Hz), then question 1. The disc stays locked while the oscillating torque across it stays below T_fric. | L5 run-up (damper twist amplitude, `07_runup_vs_rpm.png`) | φ_presl (0.05°) is an assumption and sets the locked rate. |
| 10 | ***Bump-stop / lash impact** torque, gear rattle?* | L5 (or L3 centroid) | none | L5 | Lumping changes the inertia next to the contact. Rigid lumping overestimates by up to 2.4 times, while the centroid model is within 1 %. |
| 11 | *Effect of **−10 % engine torque**?* | L0 for static (linear in T via the table), L5s for design limits | static: read the table at 0.9·T | L5s | The gain in minimum stiffness is −10 to −15 % (friction stays constant). |
| 12 | ***Crank** torsion, crank stresses, modes above about 500 Hz?* | full chain L4p (order tracking at the crank sections) → L5 + `crank-torsion-rootcause` | none | measurement | No driveline reduction applies: crank modes deform the engine group, and the phases between cylinders matter. |
| 13 | ***Calibrate** against a measurement (frequencies, damping)?* | L4 (fit k and ζ per mode using SE / KE shares), then L5 | sensitivity d ln f / d ln k_e = SE_e/2 | L5 vs the measured time trace | Fit on the full chain, then rebuild the reduced models from it. Never fit the reduced model directly (see "fitted" in REDUCTION.md). |
| 14 | *New **layout** (other gearbox, other damper position)?* | L4 first, then `suggest_cuts` → new reduced model → `run_reduction.py` | – | L4/L5 | The cuts and the recommended model can change with the layout. |
| 15 | *Which engine orders can excite mode X at all? Effect of a **firing-order** change?* | L4p phase-star map | η = \|Σ φ_c e^{−jkθ_c}\| / Σ\|φ_c\| per mode and order | L4p order tracking | Depends on the cylinder-to-pin mapping and the firing order (both EST). |
| 16 | *Where does vibration energy enter, and **which element damps** mode X?* | L4p power flow | P_in per cylinder, P_diss per element | – | Linear viscous damping only; the friction disc is not included. |

---

## 4. Level-0 formulas (checked against the full chain)

**Frequency sensitivity (energy rule).** Mode r, element e with strain-energy share SE_e,r (from `run_modal.py`):

  f_r,new ≈ f_r · √(1 + SE_e,r · Δk/k)            first order: Δf/f ≈ SE/2 · Δk/k

| change of Primary_Damper k | full chain M3 (102.3 Hz) | energy rule | 2-mass modal (f ∝ √k) | 4-mass rigid | 5-mass centroid |
|---|---:|---:|---:|---:|---:|
| −20 % | 95.1 Hz (−7.0 %) | −7.0 % | −10.6 % | −7.1 % | −7.2 % |
| −10 % | 98.8 Hz (−3.4 %) | −3.4 % | −5.1 % | −3.5 % | −3.5 % |
| +20 % | 108.9 Hz (+6.5 %) | +6.5 % | +9.5 % | +6.7 % | +6.7 % |

For a mass change use the analogous rule with the kinetic energy share KE: f_new ≈ f / √(1 + KE·ΔJ/J).

**Static / mean deflection.** δ = T_spring⁻¹(T / sK). Stage 1 is linear to 4° (77.5 Nm at sK = 1), stage 2 has twice the rate:
* 120 Nm → 5.10°
* 108 Nm → 4.79°
* −25 Nm → −1.29°

With friction, the mean twist can sit anywhere within ±T_fric of the spring curve, depending on the history.

**Peak in a single torque step (DAF rule).** T_peak = T₀ + DAF·(T₁ − T₀), then δ_peak = T_spring⁻¹(T_peak).
* Step **crossing zero through a lash** (tip-in from coast): use DAF ≈ 2. The simulated value is 1.995.
* **Smooth step without lash** (ramp time t_r, period T_n of the mode that dominates the twist): DAF = 1 + |sin(π t_r/T_n)|/(π t_r/T_n). This is the undamped value and therefore conservative.

| tip-in −25 → 120 Nm, T_fric 10 Nm | sK 1.0 | sK 0.9 | sK 0.8 |
|---|---:|---:|---:|
| L0 DAF rule (DAF 2, T_peak 265 Nm) | 8.83° | 9.60° | 10.55° |
| full chain transient | 8.61° | 9.31° | 10.18° |
| error | +2.5 % | +3.1 % | +3.6 % |
| naive 1/k scaling of the baseline peak | – | 9.57° | 10.76° |

**Two-mass formulas** (rigid groups, L2 values):
* f = (1/2π)·√(k·(J₁ + J₂)/(J₁J₂))
* damper engine ↔ clutch side: 87 Hz with RWD1 disconnected, 103 Hz with it (the real value is 102 Hz)

---

## 5. Before trusting a reduced or hand answer: checklist

1. **Band:** Are all modes of the question below the first neglected mode of the model (5-mass: about 400 Hz; 4-mass: about 150 Hz)?
2. **Cuts:** Does every relevant mode have KE in groups ≥ 0.95 (`run_reduction.py`, or `reduce.verify_modal`)?
3. **Linearity:** Does the event cross a lash, touch a stop, change the spring stage or switch the friction between sticking and slipping? If yes, use a time domain model, not L0/L4.
4. **Timing:** For multi-step events (quickshift, cut + reapply), sweep the timing. Never take one sample.
5. **Local versus global:** Global quantities (twist, mean torque, frequencies) survive reduction. Local ones (impact torque, contact force) need L3 centroid or L5.
6. **Confirm once** at the next level up and note the difference in the result.

---

## 6. Common traps

* **A 2-mass model cut only at the damper** looks plausible but is wrong for anything except the damper mode. The shuffle needs RWD1 and the tyre as cuts.
* **f ∝ √k** is only true if 100 % of the mode's strain energy is in that element. Use the energy share.
* **Linear FRF with a friction disc:** the disc locks for small amplitudes, so the FRF overestimates isolation at high rpm.
* **Frequency-matched (fitted) models** can still be wrong in load distribution: −8 % travel in the 4-mass model.
* **Stage-1 rate at full load:** above 4° the damper runs on stage 2 (twice the rate), so the frequencies at the operating point are higher than the modal table at small amplitude.
* **Single quickshift timing:** in the realistic 20 to 80 ms range, the worst cut duration needs 11 to 15 % more travel than the nominal 40 ms cut.

---

## 7. Commands

```bash
python run_modal.py                      # L4: modes, SE/KE shares (energy rule inputs), FRF, Campbell
python run_reduction.py                  # verify reduced models (cut quality, errors)
python export_modelica.py 5-mass centroid   # L3 as a Modelica diagram model (MODELICA.md)
python run_transient.py                  # L5 Python reference
cd modelica && omc run_all.mos           # L5 OpenModelica
python run_damper_study.py [--plot-only] # L5s design sweep
```
```python
from drivetorsion import model, modal, reduce as rd
import inputs, numpy as np
full = model.build(inputs)
f, Phi = modal.normal_modes(full); _, se, _ = modal.energy_distribution(full, Phi)
e = full.el_index("Primary_Damper")
print(f[3] * np.sqrt(1 + se[e, 3] * (-0.2)))      # damper mode after -20 % stiffness (energy rule)
```
