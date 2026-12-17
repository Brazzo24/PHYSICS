# Modelica library `DrivelineTorsion`

The driveline is a **diagram**: one block per inertia and per element, each with its value shown on the icon. Click a block in OMEdit or Dymola to see or change its parameters.

The damper law, the engine excitation and the manoeuvres are records reached through their blocks. The library needs the Modelica Standard Library 4.0.0, which ships with OpenModelica and Dymola.

![Layout of Models.V4Baseline (simplified preview; OMEdit and Dymola draw the real icons)](modelica/diagram_preview_V4Baseline.png)

## Open and run

* **OMEdit or Dymola:** open `modelica/DrivelineTorsion/package.mo`. Then:
  * open `Models.V4Baseline` in the diagram view to see the chain;
  * simulate `Examples.TipIn`, `Examples.Quickshift` and so on.
* **Command line:**
  ```bash
  cd modelica && omc run_all.mos > omc_log.txt    # all five manoeuvres, ~4 min
  ```

## Layout

```
modelica/DrivelineTorsion/
  Models/          V4Baseline.mo (19 inertias), V4_5mass_centroid.mo     diagrams, generated
  Examples/        one model per manoeuvre (generated) + Variants.mo (hand-written)
  Data/package.mo  record definitions: Damper, Engine, Manoeuvre                          fixed
  Data/Dampers/    Baseline.mo, Baseline_5mass_centroid.mo                                generated
  Data/Engines/    V4FiringA.mo (points to the excitation table)                          generated
  Data/Manoeuvres/ TipIn.mo, TipOut.mo, Quickshift.mo, RunUp.mo, TipInLinear.mo           generated
  Components.mo    Inertia, SpringDamper, LashElement, PrimaryDamper, Clutch, Gearbox, Engine, Dyno       fixed
  Functions.mo     interp, slope, cylTorques                                              fixed
  Resources/Data/  excitation_V4_firingA.txt                                              generated
```

## The diagram `Models.V4Baseline`

The chain runs in three framed rows, all values referred to crank speed:
* **Crankshaft:** Generator to MainJournal3;
* **Primary drive and clutch:** Primary to PrimaryShaft;
* **Gearbox and final drive:** SecondaryShaft to Generic (vehicle).

| block | class | shows | click to see / change |
|---|---|---|---|
| inertias | `Inertia` | `J` | `J`, `dAbs` |
| stiff sections, chain, tyre | `SpringDamper` | `k` | `k`, `d` |
| RWD1 | `LashElement` (red) | `k` | `k`, `d`, `lash`, `phiStop`, `kStop` |
| Disc_Package | `Clutch` | `TCap / -TCapCoast` | `k`, `d`, drive-side slip torque `TCap` (178 Nm = 370 Nm at the clutch), coast-side `TCapCoast` (15.4 Nm = 32 Nm anti-hopping threshold), `slip` (model switch `useClutchSlip`) |
| RotSD3 | `Gearbox` | `q` | `k`, `d`, ratios `qOld`/`qNew`, upshift timing `tDis`, `dtDis`, `tEng`, dog free play `gap` |
| Primary_Damper (asymmetric table: 77 / 37 Nm/deg drive / coast at the damper, stored crank-referred; `kLin` = drive rate for linear runs) | `PrimaryDamper` (red) | `n` (speed ratio) | record `damper` (spring table, `sK`, bump stop, friction disc; dropdown of all damper laws), `d` |
| engine | `Engine` | `ef` | record `data` (cylinders, orders, excitation file; dropdown), `ef`, `useRipple` |
| dyno | `Dyno` | `kp` | `kp`, `Jsum` |

Top-level parameters of the model:
* `man`: the manoeuvre, picked from a dropdown;
* `useNonlinear`: false switches off lash, bump stop and friction;
* `useClutchSlip`: true (default since 2026-12-15) lets the clutch slip at `TCap` / `TCapCoast`; false gives the linear disc package (used in `TipInLinear`);
* `w0`: the initial speed of all inertias.

The engine applies one torque per cylinder to its crank pin and reads the crank angle at CrankPin1. A blue signal line carries the mean torque to the dyno for the feed-forward.

Hovering over a block shows its description: original element name, the two nodes it connects, and the ζ used for its damping. The damping is `d = 2·ζ·sqrt(k·J_eff)`. If you change `k` by hand, scale `d` by `sqrt(k_new/k_old)` to keep ζ.

## Referred values and physical outputs

The whole model runs in crank-referred coordinates: a part at $n$ × crank speed enters with $J n^2$, $k n^2$,
$T n$, $\varphi / n$ (`inputs.py`, section 0). The damper record holds referred values; its comment lines give
the physical ones (77 / 37 Nm/deg, ±5°, 30 Nm at the damper). Two blocks also give physical outputs at their own
speed (parameter `ratio` = 0.48):

| block | variable | meaning |
|---|---|---|
| `Primary_Damper` | `deltaDamper`, `tauDamper`, `phiStopDamper` | twist, torque and bump stop **at the damper** |
| `Disc_Package` | `tauClutch`, `slipClutch` | torque and slip speed **at the clutch** |

Plot `Primary_Damper.deltaDamper` against `Primary_Damper.phiStopDamper` (5°) to check the stop.

## Making variants

`Examples/Variants.mo` shows each way:

1. **One block:**
   * click it in a duplicated or extended model;
   * or in text: `Examples.TipIn(Generator(J=0.0045))` (`Variants.TipInHeavyGenerator`).
2. **One record field:** `Quickshift(Primary_Damper(damper(sK=0.5)))`, `TipIn(engine(ef=0.9))`.
3. **Swap a record:**
   * use the dropdown in the block's dialog;
   * or `redeclare Data.Dampers.<other> damper`.
   * A new damper law is a copy of `Data/Dampers/Baseline.mo` under a new name, added to that folder's `package.order`.
4. **Change the structure** (add an absorber, a coupling, a branch): duplicate `Models.V4Baseline` under a new name and edit the diagram. Drag blocks from `Components` and connect the flanges.

## Sweeps with `-override` (no recompilation)

Build an executable once, then run it with overrides:
```bash
./DrivelineTorsion.Examples.Quickshift -override=Primary_Damper.damper.sK=0.5,Primary_Damper.damper.Tfric=15,Primary_Damper.damper.kStop=0,engine.ef=0.9
./DrivelineTorsion.Examples.Quickshift -override=Generator.J=0.0045,Chain.k=3000
./DrivelineTorsion.Examples.Quickshift -override=man.tT[5]=1.065,man.tT[6]=1.080      # longer ignition cut
./DrivelineTorsion.Examples.Upshift45 -override=Disc_Package.TCap=250,RotSD3.gap=0.45  # clutch slip torque, dog play (referred rad)
```
`run_damper_study.py` works this way. Result variables have block names: `Primary_Damper.delta`, `Chain.tau`, `Generator.w`, `engine.Teng`.

## The excitation table

The excitation table is a plain text file in the Modelica table format. It is read inside the `Engine` block by the MSL `CombiTable1Ds`, which interpolates linearly in rpm and holds the end values outside the grid. Its header says what the columns are:
* column 1 is rpm;
* then, for each cylinder and each order: Re G, Im G, Re M, Im M.

G is the gas phasor at full load, scaled by `Tprog/Tref`. M is the oscillating-mass phasor.

The table is never edited by hand: it comes from crank-torsion-rootcause through `export_modelica.py`.

## Where the data comes from

`inputs.py` is the master. `python export_modelica.py` rewrites the generated files: models, data records, examples and the excitation table. Each one says so in its first line.

Hand edits to a generated file are lost at the next export, so keep Modelica-only variants in a duplicated model or record under a new name.

`python export_modelica.py 5-mass centroid` adds the reduced chain as a second diagram (`Models.V4_5mass_centroid`) with its transformed damper law. In a reduced chain the damper block's twist includes the compliance of the lumped segments in series. The damper's own twist is `Primary_Damper.tau / 4412 Nm/rad`.

## Verification (2026-12-10)

* **Python vs Modelica:** after the switch to diagram models the difference is at most 0.06 Nm (`results/compare/comparison.md`).
* **Run time:** TipIn 47 s, Quickshift 53 s, RunUp 91 s.
* **Overrides:** `-override` with block names reproduces the damper sweep exactly: 8.12° and 6.13° travel at half rate for 40 ms and 20 ms cuts.
* **Earlier versions** (single-file package; table-record version) are in `modelica/_superseded_2026-12-10/`.
* **OpenModelica outside its own installer.** A plain copy of the MSL from GitHub cannot resolve `modelica://` file paths unless `ModelicaServices.ExternalReferences.loadResource` is patched. The symptom is "Not possible to open file …modelica://…". The MSL that comes with OpenModelica or Dymola works.
