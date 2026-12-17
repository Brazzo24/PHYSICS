# driveline-torsion

This is a 1D torsional driveline model with 23 inertias and 22 elements. The data comes from the sheet "1D-Torsional System" (Torsional Vibration Measurement AM63 2). All values are already reduced to crankshaft speed.

The project has these parts:

1. **Python, frequency domain**: natural frequencies, mode shapes, energy distribution (kinetic, strain and dissipated), damped modes, torque transmissibility (FRF) and a Campbell diagram.
2. **Python, transient**: manoeuvres with nonlinear elements, solved with scipy Radau and an analytic Jacobian. The Primary Damper is modelled with a progressive spring, a bump stop, viscous damping and a preloaded friction disc (Dahl model). RWD1 has lash and an end stop.
3. **Modelica, transient**: the library `modelica/DrivelineTorsion/` (MSL 4.0.0). It has the same element laws and the same manoeuvres. It agrees with Python to within 0.06 Nm. The driveline is a diagram (one block per inertia and element, values on the icons, click to edit); damper law, engine excitation and manoeuvres are records, the excitation is a text table. **See `MODELICA.md`.**
4. **Primary damper design study**: the spring scale and the friction torque are swept for the 100 % and 90 % engine. The study finds the lowest stiffness without bump-stop contact and shows the isolation trade-off.
5. **Reduced models (design helper)**: concentrated-inertia models obtained by cutting at chosen elements. There are four lumping methods (rigid, centroid, modal-energy, fitted) and a cut suggestion, and every model is verified against the full chain: modes, torque transfer and nonlinear transients. **See `REDUCTION.md`** for the options, explanations, limitations and results.
6. **Phasor / order-domain analysis**: steady-state response per engine order with the real per-cylinder excitation of crank-torsion-rootcause (same engine). Gives phase stars, order tracking, power flow and a modal split, in about 1 s, verified against the time domain. **See `PHASOR.md`.**

**Damper data correction (2026-12-16):** the primary damper's 77 / 37 Nm/deg, ±5° and 30 Nm are measured at the damper (basket, 0.48 × crank) and are now referred to the crank automatically (`inputs.py` section 0): 1016 / 488 Nm/rad. Damper mode 99 Hz; the upshift needs 4.9–5.3° at the damper, i.e. the 5° stop is reached; about 93 Nm/deg (drive) would give 10 % margin. See `UPSHIFT.md` (top).

**Explanation notebooks (2026-12-15):** `notebooks/` builds a feel for clutch slip, primary damper (spring + friction disc) and dog engagement with 2–4-inertia partial models and hand calculations checked against simulation, ending in a hand-calculation recipe for the upshift. **See `notebooks/README.md`.**

**Anti-hopping clutch and asymmetric damper (2026-12-15):** clutch 370 / 32 Nm at the clutch (178 / 15.4 Nm crank-referred), damper 77 / 37 Nm/deg (drive / coast), clutch slip on in all nonlinear manoeuvres. Upshift damper peak 2.4–3.1°; model output-shaft torque matches the measured 700 Nm. See `UPSHIFT.md` (top) and `notebooks/05_*`.

**Upshift model (2026-12-14):** `Upshift45` adds the real 4th -> 5th ratio change (dog out, free flight, dog in with free play) and clutch slip (`CLUTCH`, `GEARBOX`, `SHIFT` in `inputs.py`, primary ratio 0.48, gears 0.80 / 0.87). In an upshift the slipping clutch limits the primary damper torque to about TCap + 60…110 Nm; the clutch slip torque, not the cut duration, is the main parameter. **See `UPSHIFT.md`.**

**Baseline as of 2026-12-09:**
* Primary damper: 77 Nm/deg (drive; 37 Nm/deg coast since 2026-12-15), 30 Nm friction disc, bump stop ±5° — all **at the damper** (clutch basket, 0.48 × crank speed). In the crank-referred model: 1016 / 488 Nm/rad, 14.4 Nm, ±10.4° (corrected 2026-12-16; until then the damper data had been used as if crank-referred, i.e. 4.3× too stiff).
* Analysis range: 4000–20000 rpm.
* The transient models (Python and Modelica) now use the **real per-cylinder excitation** of crank-torsion-rootcause, the same as the phasor analysis: gas plus oscillating-mass order phasors up to order 6, interpolated at the actual crank speed, gas part scaled with load.
* Manoeuvres: tip-in and tip-out at 8000 rpm, quickshift at 16000 rpm, run-up 4000→20000 rpm.
* Results from before this change are in `results/_superseded_2026-12-08/`.
* The full analysis report (system, ranked problems, solution options) is the Claude Doc "Driveline Torsional Analysis – V4 Racing Engine"; `run_solutions.py` holds the crank-nose and damper-rate option studies behind it.

**Start here:** `WORKFLOW.md` is the standard checklist for variant studies (flywheel, gear ratio, damper, extra elements), and `GUIDE.md` tells you which approach (hand formula, reduced model, full linear or full nonlinear model) to use for which type of question, with checked accuracy figures.

`inputs.py` is the **only** data source. `export_modelica.py` writes the Modelica diagram models, data records and the excitation table from it.

```bash
python run_modal.py                 # ~3 s     -> results/modal/
python run_transient.py [names]     # Python, slow with the full excitation (TipIn ~3 min, RunUp much longer) -> results/transient/
python export_modelica.py           #          -> modelica/DrivelineTorsion/{Models,Data,Examples,Resources}, run_all.mos
cd modelica && omc run_all.mos > omc_log.txt && cd ..   # ~4 min (OpenModelica 1.27.2; RunUp 1.6 min)
python compare_modelica.py          #          -> results/compare/
python run_damper_study.py          # ~1.5 h on 2 cores (OpenModelica, full chain, 100 runs + extras) -> results/damper_study/
python run_damper_study.py --plot-only   # re-evaluate, e.g. after changing PRIMARY_DAMPER["phi_stop"]
python run_reduction.py             # ~35 min (cached) -> results/reduction/  (reduced models vs. full chain)
python export_modelica.py 5-mass centroid   # a reduced chain as a second diagram model + its damper record
python run_transient.py Upshift45   # ~4 min  upshift 4th->5th with clutch slip and dog engagement
python run_upshift_study.py         # ~15 min (OpenModelica, 49 runs) -> results/upshift/  (see UPSHIFT.md)
python run_solutions.py             # ~30 s  -> results/solutions/ (crank-nose countermeasures, damper rate vs ripple)
python run_phasor.py                # ~1 s (+ ~20 s time-domain check, cached) -> results/phasor/  (needs ../crank-torsion-rootcause)
```
The scripts need numpy, scipy and matplotlib, and the study also needs `omc` on the PATH. The large time-series CSVs and the OpenModelica build folder are not included in the delivered folder. The commands above regenerate them. The study caches its results in `results/damper_study/study.csv` and only runs missing cases.

## Files
| file | content |
|---|---|
| `inputs.py` | sheet data, damping ratios, nonlinear characteristics, `PRIMARY_DAMPER`, `ENGINE`, manoeuvres. Every `# EST` value is an assumption. |
| `drivetorsion/model.py` | builds the chain, the matrices M, K, C and `reduce_small_inertias` (the reduced chain used for transient runs) |
| `drivetorsion/modal.py` | undamped and damped modes, energy shares, FRF, order crossings |
| `drivetorsion/transient.py` | element laws, torque and speed programme, ODE with Jacobian |
| `modelica/DrivelineTorsion/` | Modelica library: diagram models in `Models` (generated), fixed `Components` with icons and `Functions`, records in `Data/{Dampers,Engines,Manoeuvres}`, excitation table in `Resources/Data`, `Examples` per manoeuvre plus `Examples.Variants`. See `MODELICA.md` |
| `drivetorsion/reduce.py` | reduced models: groups from cuts, methods `rigid / centroid / modal / fitted`, transfer of the nonlinear laws, `suggest_cuts`, verification (`verify_modal`) |
| `drivetorsion/phasor.py`, `run_phasor.py`, `PHASOR.md` | phasor solver, per-cylinder excitation (from crank-torsion-rootcause), power, phase star, modal split; study and documentation |
| `run_reduction.py`, `REDUCTION.md` | verification of all cut configurations and methods against the full chain, and the methodology document |
| `modelica/DrivelineTorsion/Models/V4_5mass_centroid.mo` | the recommended reduced model as a diagram (+ `Data/Dampers/Baseline_5mass_centroid.mo`) |
| `run_upshift_study.py`, `UPSHIFT.md` | upshift with real gear change and clutch slip: model, sensitivity (clutch slip torque, dog play, cut duration, rpm), comparison with the measured 700 Nm / slip |
| `run_damper_study.py` | the sweep (OpenModelica executables with `-override`, or `--backend python`), evaluation and figures |

## Transient model
**Primary damper** (`inputs.PRIMARY_DAMPER`, placeholder values until your data arrives):
```
T = sK * T_spring(delta)                                   progressive spring (table, linear extrapolation)
  + k_stop * (max(0, delta - phi_stop) + min(0, delta + phi_stop))     bump stop
  + c * d(delta)/dt                                        viscous ("damping of the springs etc.")
  + T_f,   dT_f/dt = (T_fric * ddelta - |ddelta| * T_f) / phi_presl     friction disc (Dahl), |T_f| <= T_fric
```
* Spring: stage 1 runs up to 4° at sK × 1110 Nm/rad, where 1110 Nm/rad is the sheet value. Stage 2 is twice stage 1.
* Bump stop: at ±8° with 1e5 Nm/rad.
* Friction disc: pre-sliding twist 0.05°.
* The spring table can be made asymmetric for drive and coast. To use your measured characteristic, replace `phi_pts` and `T_pts`.

**Manoeuvres** (`inputs.manoeuvres(ef)`):
* The engine torque is a piecewise-linear table. Drive torque is scaled by the engine factor `ef`; coast torque (−25 Nm) is not.
* Order ripple (orders 0.5 to 4, EST amplitudes) is added in proportion to load.
* A speed-controlled dyno on the last node follows an rpm table.

| name | what | engine speed |
|---|---|---|
| TipIn | −25 → T_max in 20 ms | 5000 rpm |
| TipOut | T_max → −25 Nm in 20 ms | 5000 rpm |
| Quickshift | ignition cut: T_max → −25 Nm for 40 ms, back to T_max in 15 ms | 9000 rpm |
| RunUp | full load, 3000 → 13000 rpm in 4 s | sweep |
| TipInLinear | linear reference (all elements linear, no ripple) | 5000 rpm |

The baseline T_max = 120 Nm is an EST value; the 90 % engine has 108 Nm.

**Reduced chain for transient runs.** The friction disc and the ripple excite the 17 to 108 kHz local modes of End_Segment1, Segment3-MainJournal1, MainJournal3-Segment4 and Segment5_End. Those modes forced step sizes of about 3 µs. Transient runs therefore merge these four inertias into their neighbours (`TRANSIENT_J_MIN = 6e-5`, springs in series), which leaves 19 nodes and 18 elements. All modes up to 5.7 kHz stay within 0.1 %. The modal analysis keeps the full chain.

**Python vs. OpenModelica** (`results/compare/comparison.md`): the largest torque difference over all manoeuvres is 0.06 Nm. OpenModelica (DASSL) runs 10 to 15 times faster: 2 to 9 s per manoeuvre against 28 to 140 s in Python. That speed is why the sweep uses the compiled OpenModelica executables.

## Primary damper study (`results/damper_study/`)
The sweep covers 13 spring scales (stage-1 rate 555 to 2500 Nm/rad) × 6 friction torques (0 to 40 Nm) × 2 engines × 4 manoeuvres, which is 624 runs. It runs **without the bump stop**, so the peak twist equals the travel the damper would need. The results therefore apply to any stop angle: change `phi_stop` and re-plot.

**Minimum stage-1 rate without bump-stop contact (stop at 8°, `summary.md`, `02_min_stiffness.png`)**

| T_fric [Nm] | 0 | 5 | 10 | 20 | 30 | 40 |
|---|---:|---:|---:|---:|---:|---:|
| engine 100 % [Nm/rad] | 1780 | 1705 | 1634 | 1519 | 1433 | 1362 |
| engine 90 % [Nm/rad] | 1598 | 1519 | 1431 | 1304 | 1220 | 1171 |

Findings, all based on the current EST inputs:
1. **Quickshift sets the limit almost everywhere** (`01_utilisation_map.png`, `03_twist_per_manoeuvre.png`). The cut drives the damper to the coast side, and re-applying the torque then overshoots on the drive side. If the quickshift case is left out, TipIn governs, and with 20 Nm friction it needs only 1148 Nm/rad (100 %) or 984 Nm/rad (90 %).
2. **The quickshift peak depends strongly on the cut duration** (`05_quickshift_cut_duration.png`). The required travel varies by a factor of about 2 with a period of about 37 ms, which is the period of the 27 Hz shuffle mode. Travel is worst at cuts of about 10 ms and 45 to 50 ms, and smallest at 25 to 30 ms and about 65 ms. To cover every cut duration from 20 to 80 ms (90 % engine, 20 Nm friction) needs **1528 Nm/rad** instead of 1304 Nm/rad. Calibrating the cut time and the torque ramp-in to the shuffle period is therefore as strong a lever as the spring rate.
3. **Friction lowers the required stiffness.** Going from 0 to 40 Nm cuts the required rate by about 25 %, because friction damps the rebound.
4. **The −10 % engine allows a 10 to 15 % lower rate.** The gain is more than the 10 % torque reduction when friction is present, because the friction torque stays the same while the engine torque drops.
5. **Isolation trade-off** (`04_isolation_runup.png`, `07_runup_vs_rpm.png`). Below about 5000 rpm, orders 1.5 and 2 cross the damper mode (105 to 120 Hz), and friction of 20 to 30 Nm roughly halves the dynamic Chain torque. Above 6000 rpm, friction locks the damper for small ripple amplitudes. The damper then behaves stiff, at about 440 Hz with 20 Nm, and the dynamic Chain torque rises from about 3 Nm (no friction) to 10 to 14 Nm (20 to 40 Nm). Within the swept range the spring rate itself barely changes isolation. **The friction torque, not the spring rate, is the main isolation parameter.** With these inputs a friction torque of about 20 Nm is a reasonable compromise.
6. **Design point used for the time series** (`06_design_point_timeseries.png`): 90 % engine, 1388 Nm/rad, 20 Nm friction. The bump stop is not touched, and the peak twist is 7.7° in the quickshift.

## Modelling assumptions (check these first)
1. **Damping is not in the sheet.** Each element gets c = 2ζ·√(k·J_eff). For stiff sections J_eff is local (`"L"`). For the soft elements Primary_Damper, RWD1 and Tyre it comes from the whole system (`"S"`).
2. **Placeholder inputs that drive the study, in order of influence:**
   * the quickshift cut (duration, torque during the cut, ramp-in time)
   * T_max and T_coast
   * the bump-stop angle (8°)
   * the spring progression
   * the pre-sliding twist of the friction disc (it decides when the disc locks, which matters for isolation)
   * the ripple amplitudes and phases (all in phase, EST)
3. The quickshift is modelled as a torque cut only. The gear ratio change, which in reduced coordinates is an inertia step, is not included.

## Modal results (full chain)
| mode | f [Hz] | ζ | governed by (strain energy) | moving mass (kinetic energy) |
|---:|---:|---:|---|---|
| 1 | 8.6 | 0.20 | Tyre_to_Ground 99 % | Wheel 91 % |
| 2 | 26.8 | 0.06 | RWD1 60 %, Primary_Damper 28 % | whole engine vs. wheel ("shuffle") |
| 3 | 102 | 0.17 | Primary_Damper 67 %, RWD1 30 % | clutch, gearbox shafts |
| 4 | 355 | 0.12 | Chain 78 % | Sprock_HUB 74 % |
| 5 | 771 | 0.01 | Segment2 46 % | Generator 62 % |
| 6 | 860 | 0.06 | RotSD3 66 % | SecondaryShaft 72 % |
| 7 | 1301 | 0.03 | crank (Segment2, webs, RotSD1/2) | Primary_Gear 40 % |

Mode 3 is the damper mode. Its frequency scales roughly with √(stage-1 rate) and moves to about 440 Hz when the friction disc locks.

## Next steps
* Insert the real damper characteristic, the bump-stop angle, the friction torque and the quickshift calibration. Then run `run_damper_study.py`; only the missing cases are run.
* Model the quickshift with the ratio change, and add clutch slip for launch and downshift.
* Feed in the excitation per cylinder with the real firing phases, using `crank-torsion-rootcause/torsion/excitation.py`.
