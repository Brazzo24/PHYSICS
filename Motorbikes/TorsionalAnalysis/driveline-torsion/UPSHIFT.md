# Upshift with clutch slip and gear change

## Correction 2026-12-16: primary damper data referred to the crank

**What changed.** The damper data (77 / 37 Nm/deg, ±5° bump stop, 30 Nm friction) are measured **at the damper**,
which turns with the clutch basket at 0.48 × crank speed. The model is crank-referred. Until now these values
had been entered as if they were crank-referred. Correctly referred (k × n², T × n, angle / n, n = 0.48) they
are **1016 / 488 Nm/rad, 14.4 Nm and ±10.4°**: the damper was modelled 4.3× too stiff. The clutch values,
dog play and the 700 Nm were already referred correctly. `inputs.py` now takes the damper physically
(`PRIMARY_DAMPER_PHYS`) and refers it automatically. All results below report the damper **at the damper**.
The results of the sections further down (2026-12-15 and 2026-12-14) are superseded where they concern the damper.

**Modal.** Damper mode **99 Hz** (was 170 Hz), ζ 0.17; with the coast rate 81 Hz. Order 2 crosses it at
2980 rpm (coast 2420 rpm), below the 4000 rpm range; order 1.5 at 3970 rpm. The sheet's original damper value
(1110 Nm/rad, 102 Hz) was close to the corrected one.

**Results** (`results/upshift/`, sweeps without bump stop = travel needed; Python = OpenModelica within 0.06 Nm)

| | damper twist at the damper | comment |
|---|---|---|
| Upshift 4→5, clutch 178 / 15.4 Nm, all dog plays 0–15°, cuts 33–71 ms, 12,000–20,000 rpm | **4.9–5.3°** drive, ≥ −1.4° coast | **at or slightly beyond the 5° stop**; damper torque ≈ 435 Nm at the damper |
| Same, clutch never slips | 11–13° | the clutch slip still decides the damper load |
| Upshift, damper rate ×1.25 / ×1.5 / ×2 (96 / 116 / 154 Nm/deg) | 4.1–4.4° / 3.5–3.8° / 2.7–3.0° | **about 93 Nm/deg drive side for a 10 % margin** |
| Upshift, damper rate ×0.75 (58 Nm/deg) | 6.6–6.7° | |
| Tip-in 8000 rpm (with stop) | 4.69° | 6 % margin |
| Quickshift, cut only (with stop) | 5.02° | touches the stop |
| Full-load run-up | 2.3–4.1° | static 3.25° at 120 Nm, plus ripple near 4000 rpm |
| Tip-out | 3.45° / −1.0° | |

* The cut duration still hardly matters (4.9–5.3°); the drive-side slip torque of the clutch governs.
* The output-shaft torque is unchanged by the correction (480–680 Nm, 2 ms mean, against 700 Nm measured).
* **Crank nose (P1):** with the softer damper the 770 Hz crank-nose mode loses damping from the driveline
  (ζ 0.012 → 0.008); peak Segment2 torque 1500 Nm (was 1143 Nm). The isolating generator coupling still cuts it
  by 90–94 %.
* Hand rule (notebook 4) with the corrected damper: 6.2° for 178 Nm — an upper bound; the full model needs
  20 % less (the dog bounce chops the clutch pulse, the free flight takes part of the speed step).

---

## Update 2026-12-15: anti-hopping clutch and asymmetric damper

**New data**
* **Clutch:** 370 Nm drive-side capacity at the clutch; the anti-hopping (slipper) ramp opens from 32 Nm negative torque at the clutch. Crank-referred (× 0.48): **177.6 Nm drive, 15.4 Nm coast**.
* **Primary damper:** **77 Nm/deg drive, 37 Nm/deg coast**. Friction disc 30 Nm and bump stop ±5° are unchanged.

**Model changes**
* `Clutch` has `TCapCoast`; clutch slip is now on in all nonlinear manoeuvres (`useClutchSlip = true`).
* The damper table is bilinear. Modal analysis and linear runs keep the drive rate.
* Tip-in and tip-out use a closed-throttle drag of −13.8 Nm, just below the slipper threshold (EST: engine-brake control). The ignition-cut drag stays at −25 Nm.
* With −25 Nm closed-throttle drag the slipper would slip continuously, and the crank would fall away from the wheel speed by about 640 rpm per 0.1 s.
* Python and OpenModelica agree within 0.09 Nm on all six manoeuvres.

**Coast-side damper mode**
* (superseded 2026-12-16: 81 Hz coast / 99 Hz drive)
* Under steady drive the damper sits on the drive side, so this matters only around torque reversals.

**Results — superseded for the damper by the correction of 2026-12-16 above** (old results in `results/_superseded_2026-12-16/`)

| | damper drive peak | damper coast peak | comment |
|---|---|---|---|
| Upshift 4→5, 178 / 15.4 Nm, all dog plays 0–15°, cuts 33–71 ms, 12,000–20,000 rpm | **2.4–3.1°** | −0.4 to −1.0° | ≥ 1.9° to the stop; cut duration hardly matters (2.8–3.1°) |
| Same, clutch that never slips | 4.3–5.5° | down to −5.2° | both stops reached: the slip is what protects the damper |
| Tip-in 8000 rpm | 2.17° (was 2.63°) | −0.5° | the clutch slips briefly (+376 rpm) at 178 Nm |
| Tip-out | 1.76° | −0.5° | slipper opens briefly (−326 rpm) |
| Quickshift (cut only) | 2.77° (was 4.48°) | −1.24° | |
| Run-up, full load | 2.10° | — | clutch torque touches 178 Nm at the ripple peaks (4000–4500 and 10,500–16,750 rpm): micro-slip of tens of rpm |

**Checks against the measurements**
* **Output-shaft torque:** with the real slip torque the model gives **500–740 Nm (2 ms mean)** on the output shaft, matching the measured 700 Nm without any tuning. Unfiltered dog-impact peaks are 850–1750 Nm.
* **Slip:** +460 to +1800 rpm while the dog engages, and down to −960 rpm when the cut lasts beyond the synchronisation (the slipper lets the crank fall below the input shaft). The 3000 rpm you measured is still larger than a 4th→5th shift gives.

**Interpretation**
* The drive-side slip torque of 178 Nm keeps the upshift damper peak near 3°. That is the notebook 4 hand rule (2.7°), plus a little from the torque return with ripple.
* The soft coast side is safe because the slipper caps all coast torque at 15.4 Nm. Without it, a dog rebounding onto its coast flank drives the damper to −4° (notebook 5, partial model). In the full model at the base condition, both variants give almost the same result, because the coast flank is not hit hard there.
* The clutch's drive-side margin is thin: at full load the clutch torque reaches its capacity at the ripple peaks. Whether it really micro-slips depends on the clutch torque ripple, which rests on estimated damping.
* **New open input: the real engine drag** with closed throttle and with ignition cut. Once a slipper is in the model, it decides whether the engine runs away from the wheel.

---

## Original study (2026-12-14, clutch 290 Nm symmetric, damper symmetric)

The old `Quickshift` manoeuvre is an ignition cut on a rigid chain. `Upshift45` replaces it with the real sequence.

## The model

Two blocks were added. Both are in Python (`drivetorsion/transient.py`) and in the Modelica diagram (`Components.Clutch`, `Components.Gearbox`).

**Clutch (`Disc_Package`)**
* The disc package is stiff (k = 110,000 Nm/rad) up to the slip torque `TCap`, then slips. The law is a smoothed elasto-plastic one:
  ```
  dTc/dt = k·(ddelta − sqrt(ddelta² + w_eps²)·sign(Tc)·|Tc/TCap|^n),   n = 4
  ```
* Its damping acts only on the elastic deflection, not on the slip.
* `useClutchSlip = false` (all other manoeuvres) gives exactly the old linear element.

**Gearbox (`RotSD3`, between PrimaryShaft and SecondaryShaft)**
* It carries the old and the new gear, each with its own relative angle.
* The old dog's torque ramps out after the ignition cut. The new dog starts to engage after the free flight, with free play ±gap to either flank and the RotSD3 stiffness on contact.
* The new gear's speed ratio is q = 0.87/0.80 = 1.0875 relative to the 4th gear. The torque on the input side is q × output torque.
* Without a shift, the block behaves exactly like the old RotSD3 spring.

**Inputs** (`inputs.py`, section 8)

| quantity | value | source |
|---|---|---|
| primary ratio | 0.48 | data |
| 4th / 5th gear | 0.80 / 0.87 (output/input speed) | data |
| gear the sheet is referred to | 4th | EST |
| clutch slip torque `T_cap` | 290 Nm at the crank (700 Nm × 0.418) | first estimate |
| dog free play | ±10° at the output shaft | EST |
| ignition cut | 40 ms | measured range 33–71 ms |
| old dog out | 5–10 ms after the cut | EST |
| new dog free | from 15 ms | EST |

**Unit conversion.** Output-shaft torque (physical) = referred torque / 0.384. Slip = crank speed − input-shaft speed, with the input shaft normalised to crank speed, exactly like the measured channel.

**Verification**
* Python and OpenModelica agree within 0.02 Nm on the upshift (`results/compare/comparison.md`).
* The tip-in with the new blocks is identical to before: 2.6277° damper twist.

## What happens in an upshift

`results/upshift/01_upshift_timeseries.png` shows the sequence for 16,000 rpm, 40 ms cut, ±10° dog play.

1. **0–10 ms.** The ignition cut unloads the gearbox and the 4th-gear dog slides out. Crank, clutch and input shaft now coast together; the engine drag slows them.
2. **About 20 ms.** The 5th-gear dog closes its free play and hits on the drive flank. The input shaft is forced towards the 5th-gear speed (8 % lower).
   * **The clutch slips**, so only the input shaft and clutch hub take the impact.
   * The crank side is pulled down through the primary damper with at most the slip torque.
3. **20–60 ms.** With free play, the dog bounces. The crank, still unfired, undershoots, and the dog touches the coast flank.
4. **When the torque comes back** (40 + 15 ms), the crank accelerates freely through the free play. The **second hit** on the drive flank is the larger one: this is where the damper reaches its peak (60–78 ms) and the clutch slips again.
   * Without dog free play there is no second hit. The peak then comes from the sync at about 21 ms.

## Sensitivity (`results/upshift/02_upshift_sensitivity.png`, `summary.md`)

| what changes | damper peak | comment |
|---|---|---|
| clutch slip torque 200 → 290 → 350 Nm | 3.1–3.4° → 3.9–4.4° → 4.2–5.2° | **dominant**; damper torque ≈ TCap + 60…110 Nm |
| clutch never slips | 5.4° (bump stop) | damper torque up to 1300 Nm |
| dog free play 0 … ±15° | ±0.5° at 290 Nm | decides *when* the peak comes (sync vs. second hit); pushes into the stop at TCap ≥ 350 |
| ignition cut 33 … 71 ms | 3.8–4.5° | **small**, because the slipping clutch decouples the crank from the shuffle mode |
| shift speed 12,000 … 20,000 rpm | 4.0–4.4° | small |

Findings:

1. **The clutch is a torque limiter for the primary damper.** In an upshift the damper torque follows the clutch slip torque, not the engine or the shift timing. The upshift travel is about (TCap + 60…110 Nm) / damper rate. **The clutch slip torque is therefore the design input for the damper.** A clutch that holds more (stronger springs, assist ramp) moves the damper towards the stop.
2. **The cut-only quickshift overstated the role of the cut duration.**
   * The old model showed a factor of 2 between cut durations (2.4–5.2°) because the whole chain rang in the 30 Hz shuffle mode.
   * With the clutch slipping, the spread drops to 3.8–4.5°.
   * The old minimum rate of 3948 Nm/rad (cut-only, all cut durations) should be replaced by the upshift-based value once TCap is known.
3. **What the 700 Nm says about TCap.**
   * The model's output-shaft torque has short dog-impact spikes, 1000–1500 Nm at about 1 kHz.
   * Averaged over 2 ms (a ~250 Hz sensor or logger bandwidth), the peaks are 570–780 Nm for TCap 200, 620–920 Nm for TCap 250, and 660–1030 Nm for TCap 290.
   * The measured 700 Nm therefore points to **TCap ≈ 200–250 Nm at the crank** (420–520 Nm at the clutch), if the logger bandwidth is about 250 Hz. That gives 3.1–3.8° in this upshift, 1.2–1.9° from the stop.
   * The torque-sensor bandwidth and sample rate decide this.
4. **Slip in 4th → 5th.**
   * The ratio step is 8 %, so the speed step is 1300 rpm at 16,000 rpm.
   * The model shows 250–1900 rpm peak slip (more than the step when the dog bounces).
   * **3000 rpm cannot come from 4th → 5th.** It needs a lower-gear shift (a 15–19 % step), or a slipper clutch letting the crank fall below the input shaft.

## Next steps

* **Ratios of the other gears** and which shift showed 3000 rpm: the lower gears have bigger steps and longer slip.
* **Torque-sensor sample rate / filter:** this decides how the 700 Nm maps to TCap.
* **Clutch data** if available: spring preload, μ, friction faces, mean radius, assist ramp angle. These give TCap directly, without the inference above.
* **A screenshot of one shift** (crank and input-shaft speed, output torque) would calibrate dog free play and the free-flight time.
* **Then:** a damper-rate sweep with this upshift (rate × TCap) to replace the minimum rate from the cut-only model.
