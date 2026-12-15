# Standard workflow for driveline variant studies

This covers questions of the type "what happens if we change X": flywheel inertia, gear ratio, primary-damper stiffness or friction, an additional soft element, or a damping device. It complements `GUIDE.md` (which model level for which question) and `REDUCTION.md` (reduced models).

---

## 0. Is the toolchain ready for the variant? (status 2026-12)

| variant type | modal (L4) | Python transient (L5) | Modelica / sweeps (L5s) | reduced models (L2/L3) | gap |
|---|---|---|---|---|---|
| **Primary damper** stiffness, progression, friction, stop | ✅ | ✅ | ✅ `run_damper_study.py` | ✅ | none |
| **Inertia** change (flywheel / generator, clutch, wheel) | ✅ edit `NODES` | ✅ | ⚠️ possible via `-override=<Block>.J=…` (e.g. `Generator.J`), but there is no generic sweep driver yet | ✅ | generic sweep driver (**U1**) |
| **Gear ratio** (primary, gearbox gear, final drive) | ⚠️ only by hand: the data is already reduced to the crank, and nothing records which gear it was reduced for | ⚠️ same | ⚠️ same | ✅ after reduction | **U2**: reference ratio and the set of nodes behind each ratio, so a ratio change rescales J and k by (i_ref/i_new)². A ratio change *during* a shift is not modelled. |
| **Extra soft element in series** (e.g. a second damper, a softer shaft) | ✅ new node + element in `NODES`/`ELEMENTS` | ✅ | ✅ (still a chain) | ✅ | Laws other than linear, lash and the primary-damper type need an element library (**U3**) |
| **Damping device in a branch** (tuned torsional vibration damper, viscous damper, centrifugal pendulum absorber, …) | ✅ (the matrices are built from a generic incidence matrix) | ✅ (generic incidence) | ❌ the export connects only i → i+1 | ❌ `reduce.py` assumes a chain | **U3** generic topology + element library in Modelica and in `reduce.py` |

**Conclusion.** The *approach* fits all of these requests:
* the linear energy maps for a quick answer and for sensitivities;
* reduced models with a cut check;
* a nonlinear transient model to confirm;
* OpenModelica sweeps for design maps;
* verification against the full chain at every step.

The *code* covers damper variants completely. Inertia and series-element variants work by editing inputs. Gear ratios and branched devices need the upgrades below.

| upgrade | content | estimated size |
|---|---|---|
| **U1 Case / sweep driver** | A `cases/<study>.py` file holds parameter deltas on the baseline (any J, k, ζ, damper or engine parameter, manoeuvre parameters). One driver applies them identically to Python and Modelica (`-override`, no recompilation), caches results, computes the standard metrics (step 6) and writes the standard figures. It generalises `run_damper_study.py`. | small to medium |
| **U2 Ratio bookkeeping** | `inputs.REFERENCE` records which gear the sheet is reduced for. Each ratio (primary, gear, final) gets the list of nodes and elements behind it, and a helper `with_ratios(...)` rescales them. Gear becomes a case parameter: one study per gear, or all gears in one sweep. | small |
| **U3 Topology + element library** | Elements may connect any two nodes or a node to ground. New element laws: viscous coupling, tuned torsional vibration damper (inertia + spring + damper branch), centrifugal pendulum absorber (order-tuned, amplitude-dependent), slipper / friction clutch. Modelica connects through index arrays; `reduce.py` handles branches (a branch is kept or lumped into its root). | medium |

---

## 1. Intake: define the question

- [ ] **Question in one sentence**, and the **quantity of interest**. Examples: damper travel, peak torque in element X, frequency of mode Y, dynamic chain torque over rpm.
- [ ] **Acceptance criterion**, e.g. no bump-stop contact with 10 % margin, peak chain torque below X Nm, damper mode below 90 Hz.
- [ ] **Variants and ranges.** For each one, state which inputs change, the physical value **and** the value reduced to the crank, and whether the change is a whole family (e.g. per gear).
- [ ] **Operating conditions.** Which gears, which engine (100 % or 90 %), which manoeuvres from the catalogue (step 5) plus any special ones (launch, downshift, landing, …).
- [ ] **Data status.** For every new value: measured, drawing/CAD, supplier, or `# EST`.
- [ ] Classify the question with `GUIDE.md` §1. This fixes the frequency band, whether the problem is nonlinear, and whether a sweep is needed. Choose the starting level (L0 to L5).

## 2. Baseline: freeze and reproduce

- [ ] Commit the inputs (git tag `baseline-<date>`) and record the inputs hash in the study folder.
- [ ] Re-run `run_modal.py`. The baseline frequencies must match the last report exactly. This is the regression check.
- [ ] If the code changed since the last study, also re-run one baseline transient (TipIn, OpenModelica). The damper travel must match the reference (8.61° without stop at the current inputs).

## 3. Implement the variant

- [ ] **Change only `inputs.py`, or a case file (U1).** Never edit the generated Modelica data files (copy them under a new name for Modelica-only variants, see `MODELICA.md`) or the result files.
- [ ] **Reduce to the crank consistently:** J·n², k·n², with n = ω_node/ω_crank. For a ratio change, rescale **all** nodes and elements behind the changed ratio (U2).
- [ ] **New element.** Define:
  - its topology (series = new node, or a split of an existing inertia; branch = U3);
  - its law (linear / lash / damper table / friction / device);
  - its damping, and the `"L"` or `"S"` reference for ζ;
  - which parameters are `# EST`.
- [ ] **Sanity checks.**
  - The static torque path is unchanged: torque gain to the wheel equals 1.
  - Total inertia changes only by the intended amount.
  - No negative or zero stiffness.
  - The number of rigid-body modes is still 1.

## 4. Linear screening (L4, minutes)

- [ ] Run `run_modal.py` for the baseline and every variant, or at least the extremes.
  - Compare frequencies, mode shapes, the strain-energy (SE) and kinetic-energy (KE) maps, and the Campbell diagram.
- [ ] Predict the changes with the **L0 energy rules** *before* the run:
  - stiffness change: f·√(1 + SE·Δk/k)
  - inertia change: f/√(1 + KE·ΔJ/J)

  Agreement within about 1 % confirms the variant is implemented correctly.
- [ ] Note **new or moved order crossings** in the operating range, and any **new modes**, which appear when an element is added.
- [ ] Decide whether the question is answered linearly (frequencies, small-amplitude response) or whether you continue to step 5.

## 5. Nonlinear time domain (L3 / L5)

- [ ] **Choose the model.** Use the full chain, or a reduced one only after `run_reduction.py` on the **variant**: KE in groups ≥ 0.95 for all relevant modes, and required travel within the tolerance.
- [ ] **Standard manoeuvre catalogue.** Always run these four, plus any extras the request needs:

  | manoeuvre | why |
  |---|---|
  | TipIn | drive-side peak with lash crossing |
  | TipOut | coast side |
  | Quickshift, **with a cut-duration sweep of 20 to 80 ms** | usually governs; timing-sensitive |
  | RunUp | resonances and isolation over rpm |
  | per request: launch / clutch engagement, downshift with blipper, wheel spin / landing | needs the clutch-slip model (not yet available) |

- [ ] **Standard metrics**, the same for every study so results can be compared:
  - damper travel on the drive and coast side (without stop) and the margin to the stop;
  - peak torque in Primary_Damper, Chain and RWD1;
  - number of stop contacts and lash crossings;
  - run-up dynamic Chain torque below 5000 rpm and above 6000 rpm;
  - for crank-relevant variants (e.g. flywheel): order amplitudes at the crank modes (link to `crank-torsion-rootcause`).
- [ ] **Sweeps.** Run them in OpenModelica, with caching. Start coarse, refine near the acceptance limit, and interpolate the limit (as for the minimum stiffness).

## 6. Verification (always, documented in the report)

- [ ] **L0 vs L4:** energy-rule prediction against the modal result (step 4).
- [ ] **Python vs OpenModelica:** baseline plus one variant, one manoeuvre. The difference should be below 0.5 Nm (it is 0.06 Nm today).
- [ ] **Reduced vs full** (if a reduced model is used): baseline plus the extreme variant, using `run_reduction.py` metrics.
- [ ] **Numerics:** repeat the worst case with the tolerance halved (rtol 1e-8). The peak should change by less than 0.5 %.
- [ ] **Physics:**
  - mean torques equal the engine torque in every element;
  - static twist equals the spring-table value;
  - energy plausibility: no growth without excitation.
- [ ] **Against measurement** where available (AM63 torsional measurement): frequencies and damping of the baseline. Refit ζ if needed, before drawing conclusions about variants.

## 7. Robustness against assumptions

- [ ] List the `# EST` inputs that drive the quantity of interest. For damper questions so far these were, in order: quickshift timing, T_max / T_coast, stop angle, ζ of the soft elements, friction pre-sliding twist, ripple amplitudes.
- [ ] Vary each one ±(its uncertainty), one at a time, on the recommended variant.
- [ ] Is the **conclusion** (the ranking of variants, the limit value) unchanged? If not, state the condition under which it holds, or request the data.

## 8. Report (standard template)

1. **Question and answer in two sentences**, with the recommended value and its margin.
2. **Variants and assumptions**, with the `# EST` list.
3. **Standard figures:**
   - frequency and energy map changes;
   - Campbell diagram;
   - design map or limit curve;
   - worst-case time history;
   - isolation over rpm.
4. **Verification evidence** (step 6) and robustness (step 7).
5. **Limitations and next steps.**
6. **Publish** the result as a project doc or report page, and note the inputs hash and study ID.

## 9. Archive

- [ ] Put the case file, `summary.md`, the figures and the cache under `results/<study-id>/`.
- [ ] Commit with the study ID. Large raw data (CSV, npz) is cached and stays out of git.
- [ ] Update `GUIDE.md` with any new accuracy figures or traps learned in the study.

---

## Variant-specific checklists

**Flywheel / inertia change**
- [ ] Which node? The sheet has no "Flywheel" node. Check whether the flywheel is lumped into Generator (node 2) or elsewhere.
- [ ] Check KE shares. An engine-side inertia mainly moves the shuffle and damper modes, and the crank modes 5 to 8.
- [ ] **Crank modes:** a flywheel change moves the 770 to 1930 Hz modes, which are relevant to the crank failure near the flywheel. Use the full chain plus `crank-torsion-rootcause`. Driveline reduction is not allowed here.
- [ ] In transients, larger engine inertia changes how much of a tip-in step goes into the driveline. Check the tip-in and quickshift travel.

**Gear ratio** (needs U2)
- [ ] Which gear is the sheet reduced for?
- [ ] Rescale all nodes and elements behind the changed ratio by (i_ref/i_new)², i.e. the reduced J and k scale with the square of the speed ratio.
- [ ] Run every gear, or at least the lowest and highest. The shuffle mode and the damper loads depend strongly on the gear (the vehicle inertia reduced to the crank changes by roughly 5 to 10 times between 1st and top gear).
- [ ] The ratio change during a shift (an inertia step in reduced coordinates) is not modelled yet. Treat the quickshift results as torque-cut-only.

**Primary damper** (fully supported)
- [ ] Spring table (drive and coast), stop angle and rate, friction torque, pre-sliding twist.
- [ ] `run_damper_study.py`, with a quickshift cut-duration sweep at the chosen design.
- [ ] Check isolation at high rpm when friction is added (the disc locking).

**Extra soft element** (series: supported; new laws: U3)
- [ ] Placement: between which two inertias? Split an inertia if needed, and document the split.
- [ ] Expect a new mode. Check its frequency against order crossings and its SE share.
- [ ] Update the cut set (`suggest_cuts`) and re-verify any reduced model.

**Damping device / absorber** (needs U3)
- [ ] Type and tuning target: a mode (tuned damper) or an engine order (centrifugal pendulum absorber).
- [ ] Is it amplitude-dependent (pendulum, friction)? If yes, the transient run-up decides; the FRF only gives a first tuning.
- [ ] Mount position: put it at a mode-shape antinode of the target mode (largest |φ|, from the mode-shape plot).
- [ ] Cost side: added inertia, and the shift of the other modes (KE rule).
