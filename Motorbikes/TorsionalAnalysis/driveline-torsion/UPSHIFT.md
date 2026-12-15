# Upshift with clutch slip and gear change (2026-12-14)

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
