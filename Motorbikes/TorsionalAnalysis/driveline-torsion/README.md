# driveline-torsion

This is a 1D torsional driveline model with 23 inertias and 22 elements. The data comes from the sheet "1D-Torsional System" (Torsional Vibration Measurement AM63 2). The project has three parts:

1. **Python, frequency domain**: natural frequencies, mode shapes, energy distribution (kinetic, strain and dissipated), damped modes, torque transmissibility (FRF) and a Campbell diagram.
2. **Python, transient**: tip-in and tip-out manoeuvres with nonlinear soft elements (lash plus end stop), solved with an implicit solver (scipy Radau with an analytic Jacobian).
3. **Modelica, transient**: a self-contained package that does not need the MSL. It has the same element law and the same manoeuvres, and is cross-checked against Python.

`inputs.py` is the **only** data source. `export_modelica.py` writes the `.mo` file from it, so Python and Modelica always run on identical parameters.

```bash
python run_modal.py              # ~3 s   -> results/modal/
python run_transient.py          # ~20 s  -> results/transient/
python export_modelica.py        #        -> modelica/DrivelineTorsion.mo, run_all.mos
cd modelica && omc run_all.mos > omc_log.txt && cd ..     # ~12 s, OpenModelica 1.27.2
python compare_modelica.py       #        -> results/compare/
```
The scripts need numpy, scipy and matplotlib. The large time-series CSVs (`results/transient/*_python.csv` and `modelica/*_res.csv`, about 120 MB) are not included in the delivered folder. Running the commands above regenerates them.

## Files
| file | content |
|---|---|
| `inputs.py` | inertias and stiffnesses (from the sheet), damping ratios, speed ratios, nonlinear characteristics and manoeuvres. Every `# EST` value is an assumption. |
| `drivetorsion/model.py` | builds the reduced chain and the matrices M, K, C (incidence matrix B, twist = B·phi) |
| `drivetorsion/modal.py` | undamped modes, energy shares, damped state-space modes (matched by MAC), FRF, order crossings |
| `drivetorsion/transient.py` | element law, torque programme, ODE with Jacobian, solve_ivp |
| `drivetorsion/plots.py` | figures |
| `modelica/DrivelineTorsion.mo` | `Flange`, `Inertia`, `TorsionElement` (linear or lash+stop), `TorqueSource`, `Driveline`, and `Examples.TipIn / TipOut / TipInLinear / TipInRipple` (generated, do not edit) |

## Modelling assumptions (check these first)
1. **Reference shaft.** The sheet has no ratio column, so every value is taken as **already reduced to the crank** (`NODE_RATIO = 1`). The values of `Wheel` (0.273 kg m²) and `Generic` (26.9 kg m²) do not fit a crank reference for a road vehicle. `Generic` might be a dyno or roller inertia. If the values are physical values per shaft, fill in `NODE_RATIO` / `ELEMENT_RATIO`. The reduction J·n² and k·n² is then applied automatically, and the modes change with the gear.
2. **Damping is not in the sheet.** Each element gets c = 2ζ·√(k·J_eff). For stiff sections, J_eff comes from the two neighbouring inertias (`"L"`). For the soft elements Primary_Damper, RWD1 and Tyre, J_eff comes from all the inertia upstream and downstream (`"S"`), so their ζ is roughly the damping ratio of the mode they govern. The damped transmissibility peaks depend directly on these values. Fit ζ to the measurement.
3. **Nonlinear characteristics** apply to the transient model only. Primary_Damper has ±0.2° lash and a stop at ±8° (50·k). RWD1 has ±1° lash and a stop at ±12° (20·k). Both are placeholders (`nonlinear_characteristics.png`).
4. **Load.** The last node has a speed-controlled dyno: T = −(T0 + kp·(w − w0)), with kp = 100 N m s/rad. Engine torque is applied equally on the four crank pins. The ripple case adds orders 1, 1.5, 2, 3 and 4 in phase on all pins (EST amplitudes).
5. Every run starts with zero twist at 5000 rpm. T0 is ramped in over 0.2 s and the step is at t = 1.0 s, so the system has settled before the step.

## Results with the current inputs
**Modes** (`results/modal/summary.md`, `01_mode_shapes.png`, `02_energy_distribution.png`)

| mode | f [Hz] | ζ | governed by (strain energy) | moving mass (kinetic energy) |
|---:|---:|---:|---|---|
| 1 | 8.6 | 0.20 | Tyre_to_Ground 99 % | Wheel 91 % |
| 2 | 26.8 | 0.06 | RWD1 60 %, Primary_Damper 28 % | whole engine vs. wheel ("shuffle") |
| 3 | 102 | 0.17 | Primary_Damper 67 %, RWD1 30 % | clutch, gearbox shafts |
| 4 | 355 | 0.12 | Chain 78 % | Sprock_HUB 74 % |
| 5 | 771 | 0.01 | Segment2 46 % | Generator 62 % |
| 6 | 860 | 0.06 | RotSD3 66 % | SecondaryShaft 72 % |
| 7 | 1301 | 0.03 | crank (Segment2, webs, RotSD1/2) | Primary_Gear 40 % |
| 8 | 1932 | 0.02 | crank webs | Primary_Gear, journals |
| 9 | 2186 | 0.07 | Disc_Package 95 % | Clutch_PD, ClutchPackage |

* Modes 17 to 22 (17 to 108 kHz) are local modes of the very small inertias End_Segment1, Segment3-MainJournal1, MainJournal3-Segment4 and Segment5_End. They do not matter for the driveline, but they make the transient problem stiff, so an implicit solver is required. Merging those inertias into their neighbours would remove them.
* Sensitivity follows from the energy maps: d ln f / d ln k_e = SE_e/2 and d ln f / d ln J_i = −KE_i/2.
* Order crossings in the operating range: M5 (771 Hz) is crossed by orders 3.5 to 6 between 7,700 and 13,200 rpm. M6 (860 Hz) is crossed by orders 4 to 6 between 8,600 and 12,900 rpm. M7 (1301 Hz) is reached only by order 6 at 13,000 rpm.

**Transient** (`results/transient/`, `results/compare/`)
* Tip-in from −25 to +100 N m (20 ms ramp) rings at 26.6 Hz, which is mode 2 (modal value: 26.8 Hz). The Python and Modelica runs both reproduce it.
* With lash and stops, the peak torque on the tip-in is **287 N m** in Primary_Damper and **316 N m** in RWD1. With linear stiffness the peaks are 161 and 175 N m. The stop contacts produce the short spikes. The soft-element characteristic, not the linear k, sets the peak loads in transients.

**Python vs. OpenModelica** (`results/compare/comparison.md`)
* Over all four manoeuvres the largest torque difference is 0.22 N m, and the relative RMS difference is ≤ 1.2e-4.
* Simulation time is 0.7 to 3 s in OpenModelica versus 0.6 to 14 s in Python Radau. OpenModelica also needs about 1.5 s to translate and compile.

## Next steps
* Get the reference shaft and speed ratios right (assumption 1). It is the biggest open point.
* Fit ζ and the soft-element characteristics to the AM63 measurement.
* Add a clutch slip element for launch and downshift transients.
* Feed in the excitation per cylinder with the real firing phases, using `crank-torsion-rootcause/torsion/excitation.py`.
* Add a modal-reduction option that merges the tiny inertias.
