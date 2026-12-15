# Reduced (concentrated-inertia) driveline models: options, use and limitations

`drivetorsion/reduce.py` builds the reduced models. `run_reduction.py` checks each one against the full chain. Results are in `results/reduction/` (`summary.md`, `reduced_models.md` and figures).

## 1. Idea
The chain is **cut at a few kept elements**, usually the soft ones: Primary_Damper, Chain, RWD1 and Tyre. Every run of nodes between two cuts becomes **one concentrated inertia** (a group). The kept elements become the **connections** between the groups. N groups give N−1 elastic modes.

What a reduced model is useful for:
* Physical insight, such as "engine side vs. clutch side on the damper" or "engine vs. vehicle on the cush drive".
* Hand calculations, for example f = (1/2π)·√(k·(J₁+J₂)/(J₁J₂)).
* Quick parameter studies and controller or calibration models. In Modelica the 5-mass model runs 2.4 to 8.7 times faster than the full chain.
* Models simple enough to hand to other departments.

**Rule 0: the choice of cuts matters more than the lumping method.** A reduced model can only represent modes in which every group moves (almost) as a rigid body.

### Choosing the cuts
* **Cut suggestion.** `reduce.suggest_cuts(dl, f_max)` lists, for every mode below f_max, the element with the largest strain-energy share. Cutting there makes each group nearly rigid in that mode. For this chain and modes below 1 kHz the list is Tyre (M1), RWD1 (M2), Primary_Damper (M3), Chain (M4), Segment2 (M5) and RotSD3 (M6).
* **Cut-quality indicator: "KE in groups".** This is the share of a full mode's kinetic energy that sits in the rigid motion of the groups, and it does not depend on the lumping method. A value of ≥ 0.95 means the cut set can represent that mode. A value of 0.81, as for the shuffle mode with a single cut at the damper, means about 20 % of the mode is deformation inside the groups, and no lumping method can repair that.

## 2. The four lumping methods
Notation:
* J_i, k_e: full chain.
* g: group.
* s: compliance coordinate along the chain, s_{i+1} = s_i + 1/k_i.
* φ_r: mode r of the full chain.

| method | group inertia J_g | connection rate k_c | what it preserves | typical error |
|---|---|---|---|---|
| **rigid** | Σ J_i | k of the kept element | total inertia, static torque path, the element itself | groups too stiff → frequencies too **high** (+1 to 6 % on the driveline modes, +32 % where a group is not stiff) |
| **centroid** (classic equivalent system) | Σ J_i, located at the inertia centroid s̄_g = Σ J_i s_i / Σ J_i | 1 / (s̄_{g+1} − s̄_g), i.e. the element plus the compliance from each centroid to the cut | total inertia **and** compliance between the inertia centroids | best without tuning (−0.1 to −2.8 %) as long as each group is internally stiff |
| **modal** (energy- and momentum-consistent) | (Σ J_i φ_i)² / Σ J_i φ_i², amplitude φ_g = Σ J_i φ_i² / Σ J_i φ_i | ω_r² · (Σ_upstream J_i φ_i) / (φ_g − φ_{g+1}), the Holzer torque at the cut divided by the group twist | kinetic energy, strain energy and momentum of **one** mode r → f_r is exact | other modes and statics can be badly off (2-mass: static torque gain −86 %) |
| **fitted** | Σ J_i | least-squares fit so that the N−1 reduced frequencies equal the full modes dominated by the kept elements | the N−1 target frequencies exactly | needs the full model; can return non-physical rates (2-mass: 5506 instead of 1110 Nm/rad) |

**Why "modal" is energy-equivalent.** Each group is replaced by an inertia that, in the target mode, has the group's momentum and the group's kinetic energy. Each connection gets the shaft torque that the full chain has at the cut in that mode. The reduced system therefore satisfies its own eigen-equation with the same ω_r, kinetic energy and strain energy. This is Rayleigh's quotient applied group by group.

The cost is that the inertia that does not take part in mode r disappears. In the 2-mass model with the damper mode as target, the effective downstream inertia is 0.0021 kg m² instead of 27.2 kg m²: the vehicle is gone. The model is then right for the damper mode and wrong for everything quasi-static, such as tip-in and shuffle.

**Nonlinear kept elements.** These keep their law: the progressive damper with bump stop and friction, and RWD1 with its lash. If k_c differs from the element rate, the difference is a series compliance C = 1/k_c − 1/k_el. The piecewise-linear law is transformed exactly:
* twist breakpoints move by C·T;
* stage rates become 1/(1/k + C);
* the element's own twist is recovered as δ_el = δ_c − C·T (this is what is compared).

Approximations:
* Friction and viscous damping act on the whole connection.
* If C < 0 and a stop is stiffer than 1/|C|, the stop rate is kept unchanged (flagged in the notes).
* If C is so negative that a spring stage would need negative travel, the model is marked "not usable for transients". The 2-mass "fitted" model is an example.

**Excitation and damping in the reduced model.**
* The crank-pin torques of all pins inside a group are summed.
* Each connection keeps the damping c of its kept element. Damping inside the groups is lost, which matters little for the driveline modes.

## 3. Verification against the full chain (always run)
`run_reduction.py` checks every configuration and method in four steps:
1. **Modes.** Reduced and full modes are paired one-to-one using the mass-weighted MAC of the expanded reduced mode. "rigid", "centroid" and "fitted" expand with rigid groups; "modal" uses the target mode shape inside each group. The check reports frequency error, MAC and "KE in groups".
2. **Torque transfer (FRF).** This is the torque in the kept elements per 1 Nm of crank-pin torque, from 0.5 to 1500 Hz. The check reports the static gain error and the RMS error in dB over 1 to 300 Hz.
3. **Transients.** TipIn and Quickshift are run with the nonlinear damper, the RWD1 lash and the order ripple. The bump stop is removed, so the peak twist is the required damper travel, the same design quantity as in `run_damper_study.py`. The check reports peak travel, RMS twist error and CPU time.
4. **Cut quality.** The "KE in groups" value from step 1.

## 4. Results for this chain (inputs as of now)
Cut configurations (kept elements):
* **2-mass**: Primary_Damper
* **3-mass**: + RWD1
* **4-mass**: + Tyre_to_Ground
* **5-mass**: + Chain
* **7-mass**: the cut suggestion for modes below 1 kHz (+ Segment2, RotSD3)

The modal method always targets the damper mode M3 (102.3 Hz). Full chain reference values: required travel 8.61° (TipIn) and 10.25° (Quickshift), both without the bump stop. Details per mode are in `results/reduction/summary.md`.

**Largest frequency error on the modes the configuration can represent**

| config | KE in groups (worst mode) | rigid | centroid | modal | fitted |
|---|---:|---:|---:|---:|---:|
| 2-mass | 0.81 (M2), 0.14 (M3) | +71 % (M2) | −15 % (M2) | M3 exact, static gain −86 % | k = 5506 Nm/rad (non-physical) |
| 3-mass | 0.92 (M2) | +2.5 % | −23 % | +4.6 % | exact |
| 4-mass | 1.00 | +6.1 % | −4.6 % | +4.9 % | exact |
| 5-mass | 0.98 (M4) | +5.3 % | −1.7 % | +22 % (M4) | exact |
| 7-mass | 0.81 (M5, generator) | +32 % (M5) | −2.8 % | −23 % (M5) | exact |

**Error of the required damper travel** (TipIn / Quickshift; + means the reduced model is conservative)

| config | rigid | centroid | modal | fitted |
|---|---|---|---|---|
| 2-mass | −27 % / −34 % | +2 % / −11 % | −27 % / −32 % | not transferable |
| 3-mass | +7 % / +8 % | −12 % / −40 % | +4 % / +2 % | +5 % / +5 % |
| 4-mass | 0 % / +4 % | −5 % / −8 % | −1 % / +3 % | −5 % / −8 % |
| 5-mass | 0 % / +1 % | −1 % / −1 % | 0 % / +2 % | −1 % / −1 % |
| 7-mass | ≤ 1 % | ≤ 1 % | ≤ 1 % | ≤ 1 % |

What the tables show:
* **The cut set decides.** Once the cuts are at all soft elements (5-mass), every method is within 2 % on the damper travel. With the damper as the only cut (2-mass), every method fails, and some fail on the unsafe side (−34 %).
* **Matching frequencies does not guarantee matching loads.** The 4-mass "fitted" model has exact frequencies but underestimates the travel by up to 8 %.
* **The centroid method fails when a group contains a soft element.** In the 3-mass model the tyre sits inside the last group, and the travel is −40 % in the quickshift.
* **Rigid lumping is slightly conservative** for the travel and too stiff for frequencies (+1 to 6 %). It errs badly when a group is not stiff, as for the generator in the 7-mass model (+32 %).
* **Cross-check in Modelica:** the 5-mass centroid model in OpenModelica gives the same result as in Python (TipIn damper torque within 0.005 Nm). It runs 2.4 to 8.7 times faster than the full chain in OpenModelica (TipIn 0.96 s against 2.28 s, RunUp 1.70 s against 8.96 s).

## 5. Limitations (general)
1. **Frequency band.** A reduced model contains only N−1 modes. Everything above the first mode that deforms a group is missing. For example, the 5-mass model has no crank torsion (770 to 1300 Hz). Reduced driveline models therefore **cannot** be used for crank stresses or for orders that excite crank modes.
2. **Topology over method.** Every soft element that takes part in a mode of interest must be a cut. A single cut at the damper (2-mass) fails for every method:
   * The shuffle mode (27 Hz) has 19 % of its energy inside the groups (RWD1, tyre).
   * The damper mode (102 Hz) has 86 % of its energy inside them.
   * The required travel is underestimated by up to 34 % (rigid, modal).
3. **Groups must be internally stiff compared with their connections.** The centroid method is particularly sensitive to this. In the 3-mass model the last group contains Wheel and Generic joined by the soft tyre. Its inertia centroid lies far beyond the tyre, so the connection becomes far too soft (−23 % on the shuffle mode).
4. **One-mode methods.** "modal" is exact for one mode and distorts the others and the statics. "fitted" is exact for N−1 frequencies but not for mode shapes or statics. It needs the full model and can hide a wrong topology behind non-physical rates.
5. **Local contact quantities do not survive lumping.** The bump-stop impact torque depends on the inertia and stiffness right next to the contact. These values come from the earlier run with the 8° stop active (the reference values come from that run as well):

   | manoeuvre | full chain | 5-mass centroid | 5-mass rigid | 4-mass rigid | 4-mass centroid |
   |---|---:|---:|---:|---:|---:|
   | TipIn peak damper torque [Nm] | 358 | 354 | 481 | 622 | 275 |
   | Quickshift peak damper torque [Nm] | 481 | 483 | 799 | 1158 | 394 |

   Peak twists, the global quantities, agree much better than these local impact loads.
6. **Excitation phases inside a group are lost.** All crank pins sit in one group, so the per-cylinder phase pattern, which is what excites crank modes, cannot be represented. For driveline modes only the summed torque matters.
7. **Linear rates.** The reduction uses the stage-1 rate of the progressive damper for the linear parts (modes, FRF, centroid and fitted rates). At high load the damper runs in stage 2, and the transient check covers that.
8. **Speed-up depends on the tool.** In OpenModelica (DASSL) the reduced 5-mass model runs 2.4 to 8.7 times faster. In Python (Radau) there is practically no speed-up: the step size is set by the friction, the ripple and the contacts, and the cost per step is dominated by Python overhead, not by the number of inertias.

## 6. Recommendation
| purpose | model | why |
|---|---|---|
| Damper design, transient studies, quick Modelica sweeps | **5-mass centroid**: Primary_Damper, Chain, RWD1, Tyre | Modes up to 355 Hz within 1.7 %, travel within 1.4 %, bump-stop impact torque within 1 %. Runs 2.4 to 8.7 times faster in OpenModelica. `python export_modelica.py 5-mass centroid` |
| Hand calculations and intuition | **4-mass rigid** | Element rates unchanged, inertias simply summed. Travel is 0 to +4 % (conservative) and frequencies +1 to 6 %. |
| The damper mode alone (isolating high-frequency ripple) | **2-mass modal** | Exact 102 Hz, but nothing else: static gain and shuffle are wrong. |
| Crank torsion, crank stresses | **no reduced driveline model** | Use the full chain, or cut at Segment2 and the crank elements and check "KE in groups" ≥ 0.95 for the modes of interest. |

4-mass rigid values for hand calculations:
* G1 engine (End_Segment1 to Primary_Gear) = 0.01333 kg m²
* G2 clutch to sprocket hub = 0.00512 kg m²
* G3 wheel = 0.273 kg m²
* G4 vehicle = 26.9 kg m²
* k = 1110 (Primary_Damper), 773 (RWD1) and 857 (Tyre) Nm/rad

These give:
* the damper mode ≈ (1/2π)·√(1110·(1/0.01333 + 1/0.00512)) = 87 Hz with RWD1 disconnected (G1 and G2 free–free), and 103 Hz with RWD1 included;
* the shuffle ≈ 28 Hz;
* the tyre mode ≈ 8.6 Hz.

## 7. Usage
```python
import inputs
from drivetorsion import model, reduce as rd
full = model.build(inputs)
print(rd.suggest_cuts(full, 1000))                         # where to cut
dr, info = rd.reduce(full, ["Primary_Damper", "Chain", "RWD1", "Tyre_to_Ground"], "centroid",
                     pd=inputs.PRIMARY_DAMPER)
print(dr.J, dr.k, info["warnings"])
print(rd.verify_modal(full, dr, info))                      # (mode, f_red, full mode, f_full, err %, MAC, KE in groups)
# transient: transient.Simulator(dr, man, inputs, info["pd"]).run()
```
```bash
python export_modelica.py 5-mass centroid    # -> Models/V4_5mass_centroid.mo (diagram) + Data/Dampers/Baseline_5mass_centroid.mo (see MODELICA.md)
```
