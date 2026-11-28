# CamtrainLib: V-engine camtrain (two banks) on GearMeshBenchmark

## Open in OMEdit
1. File → Open: `GearMeshBenchmark.mo`
2. File → Open: `CamtrainLib/package.mo`
3. Simulate `CamtrainLib.Systems.L1_LeftBankDrive`, `L2_LeftBank` or `L3_FullCamtrain`. The experiment settings are stored in the models: 0.1 s = 10 crank revolutions at 6000 rpm, DASSL, tolerance 1e-7.

From Python: `mp.OMRunner(['GearMeshBenchmark.mo', 'CamtrainLib/package.mo'], 'CamtrainLib.Systems.L3_FullCamtrain')`. See `../postprocessing/Camtrain_Calibration_Levels.ipynb`.

## Structure
| File | Content |
|---|---|
| `Environment.mo` | `inner env`: crank speed, direction of rotation, global calibration factors |
| `Data.mo` | **all inputs**: record definitions and `Camtrain_Nominal`, which holds the drawing data |
| `Sources.mo` | `CrankDrive` (imposed crank angle, optional irregularity orders), `CamTorque` (mean + harmonics + table) |
| `Interfaces.mo` | `PartialShaftAssembly`: the contract every shaft assembly fulfils (`gearFrame`, `ratio`, `env`) |
| `Assemblies.mo` | `CrankGear`, `IdlerShaft` (step shaft and idler: gear on a bearing on a fixed pin, pin in Block/Case), `Camshaft` (gear end + lobes + torsion + journal bearing + cam torque), `MeshPair`, `Bank` |
| `Systems.mo` | calibration levels L1, L2, L3 |

Speed ratios are calculated from the tooth counts. Mesh geometry (centre distance, pitch radii, line of action) is calculated from the shaft positions. Each number exists only once.

## Data from the drawing
| Shaft | Y [mm] | Z [mm] | I [kg cm²] | n/n_crank | Teeth |
|---|---|---|---|---|---|
| Crankshaft | 0 | 0 | 69.470 | 1.000 | 24 |
| Step shaft L / R | -50.660 / 63.181 | 67.630 / 56.110 | 3.625 | 0.600 | 40 / 25 |
| Idler L / R | -111.097 / 110.164 | 121.258 / 121.847 | 3.435 | 0.2941 | 51 |
| Camshaft 1 L / R (driven by the idler) | ∓157.030 | 195.109 | 1.531 / 1.535 | 0.500 | 30 |
| Camshaft 2 L / R (driven by camshaft 1) | ∓199.588 | 146.151 | 1.533 / 1.532 | 0.500 | 30 |

Drawing Y → model x, drawing Z → model y. Both banks give identical centre distances (84.50 / 80.80 / 86.97 / 64.87 mm), so the coordinates are consistent. The operating modules are 2.641 / 2.126 / 2.147 / 2.162 mm.

**Placeholders to replace** (marked `PLACEHOLDER` in `Data.mo`):
* mesh stiffness, damping and backlash;
* shaft masses;
* pins, bearings and Block/Case tables;
* camshaft torsion and inertia split;
* cam torques;
* crank support and irregularity;
* the Level 1 equivalent drag on the idler.

## Changing inputs
* **Permanently:** edit `Data.Camtrain_Nominal`, or add a variant that states only the differences and select it in the system's `data` dropdown:
  `record Camtrain_MyVariant extends Camtrain_Nominal(bankL(idlerCam1(jn=0.08e-3))); end Camtrain_MyVariant;`
* **From Python, without recompiling:** any record field (`data.bankL.idlerCam1.jn`, `data.bankR.cam1.J`, `data.bankL.step.y`, `data.bankL.cam1.load.T_mean`, …) and any `env` setting.
* **Drawing check:** the `nCheck` fields hold the drawing speeds. If tooth counts and speeds disagree, the simulation stops with a message.

## Calibration knobs (`env`)
| Setting | Effect |
|---|---|
| `kMeshScale`, `cMeshScale` | all mesh stiffnesses / dampings |
| `kBearingScale` | all bearings with clearance |
| `playScale` | all backlashes and clearances (0 = closed: backlash = `jnClosed`, clearance 0) |
| `loadScale`, `harmonicScale` | all cam torques / only their fluctuating part |

**Modal analysis recipe:** `runner.modes(0.03, overrides={'env.playScale': 0, 'env.harmonicScale': 0})`. Each mesh then rests on its loaded flank, and the result does not depend on the linearisation time.
