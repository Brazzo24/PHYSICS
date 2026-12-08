# Phasor (order-domain) analysis

`drivetorsion/phasor.py` holds the method and `run_phasor.py` runs the study. Results are in `results/phasor/` (`summary.md`, figures and the time-domain check). The full analysis takes about 1 s. The time-domain verification adds about 20 s the first time and is cached after that.

## Method
At a steady engine speed Ω, every engine order k is one harmonic at ω = kΩ. Every quantity is then one complex number (a phasor) per order, with x(t) = Re(X e^{jωt}).

| quantity | phasor | phase relation |
|---|---|---|
| node angle | X = Z(ω)⁻¹ F, with Z = K − ω²M + jωC | – |
| velocity / acceleration | jωX / −ω²X | +90° / 180° ahead of the angle |
| element twist / torque | D = BX, T = (k + jωc)·D | loss angle atan(ωc/k) |
| mean input power per node | ½ Re(F · conj(V)) | > 0: the excitation feeds vibration energy in |
| mean dissipated power per element | ½ ω² c \|D\|² | Σ input = Σ dissipated (check) |
| modal force ("phase star") | Σ_cyl φ_r(cyl) · A_cyl,k · e^{−jkθ_fire} | firing order × mode shape |

**Excitation.** The gas torque and oscillating-mass torque per cylinder, with their order spectrum, come from **crank-torsion-rootcause** (same engine, same pressure model). The settings are:
* firing variant "A" (`inputs.FIRING`): fire angles A1 315°, B1 695°, A2 495°, B2 155°;
* cylinders on the crank pins A1→CrankPin1, B1→CrankPin2, A2→CrankPin3, B2→CrankPin4 (`inputs.CYLINDER_NODES`, EST);
* orders 0.5 to 12, speeds 3000 to 21000 rpm.

The analysis is linear: the damper at its stage-1 rate, the friction disc slipping freely, no lash.

**Phase-star efficiency** η = |Σ φ_c e^{−jkθ_c}| / Σ|φ_c| depends only on the firing order and the mode shape:
* η = 0 means the cylinders cancel;
* η = 1 means they all act in phase.

It tells you which Campbell crossings can be excited at all, before any amplitude is computed.

## Verification
| check | result |
|---|---|
| phasor solver vs `modal.frf` | 3e-11 |
| energy balance: input power = dissipated power, all speeds and orders | 4e-14 |
| time domain: linear transient at constant speed with the same excitation, FFT over whole cycles | 10,000 rpm: all significant orders within 1.8 % / 2.7°. 6000 rpm: +2 to 5 % |
| modal superposition with diagonal damping vs exact solve | 3 % (non-proportional damping) |

The 6000 rpm difference is **physical, not numerical**. The transient applies combustion synchronously with the *actual* crank angle, and the crank's cyclic irregularity (±0.7° at 6000 rpm, ±0.2° at 10,000 rpm) modulates the excitation into neighbouring orders. A constant-speed phasor model cannot contain this, so expect a few percent at low speed and less at high speed.

Because of the 3 % modal-superposition difference, amplitudes always come from the exact solve. The modal split is used only for interpretation.

## Results (current inputs; damping values are EST)
1. **The crank-nose mode M5 (771 Hz) dominates everything at the crank nose.** In this mode the generator oscillates on Segment2 against the crank (`04_phasor_diagrams.png`).
   * **Order 3 at 15,400 rpm** gives 1200 Nm torque amplitude in Segment2 and Half_MainJournal1. With all orders superposed that is 1470 Nm, half peak-to-peak.
   * The next crossings: order 3.5 at 13,200 rpm (860 Nm), order 4 at 11,560 rpm (680 Nm), order 5.5 at 8400 rpm (465 Nm), order 2.5 at 18,500 rpm (450 Nm).
   * Order 2 (mostly oscillating-mass torque) rises steeply toward 21,000 rpm (1400 Nm at 21,000 rpm). It approaches M5 from below, since the crossing would be at 23,100 rpm.
   * This is the same mechanism as the crank-failure hypothesis (3rd order × crank mode near the flywheel/generator end). With this sheet the crossing sits at 15,400 rpm, inside the high-duty region of the rootcause duty cycle.
   * **The absolute amplitudes scale with 1/ζ.** M5 has ζ = 0.009 here, from the EST element damping. Calibrate ζ to the AM63 measurement before using the numbers quantitatively.
2. **Which orders cancel** (`01_phase_star_map.png`).
   * **Driveline modes M1 to M3**, where the crank moves as a rigid body, see only the firing order: orders 2 (η = 0.94) and 4 (0.77) excite them fully, while **orders 1, 3, 5, 7, 9 and 11 cancel completely** (η ≤ 0.01). The damper resonance (102 Hz) × order 1 at 6100 rpm is therefore harmless with firing "A".
   * **Crank mode M5**: orders 1 (0.77), 2 (0.86), 3 (0.68), 4 (0.72) and 5.5 (0.78) are effective. Orders 0.5 (0.13) and 2.5 (0.25) largely cancel.
   * **Changing the firing order or the cylinder mapping changes this map.** It is the cheapest tool for judging a firing-order variant.
3. **The driveline is well isolated in the operating range.** These are linear values with the friction disc slipping:
   * Primary_Damper ≤ 40 Nm half peak-to-peak, Chain ≤ 14 Nm, RWD1 ≤ 7 Nm, between 8000 and 20,000 rpm.
   * The largest driveline ripple occurs **below 5000 rpm** from orders 0.5 and 1: Primary_Damper up to 120 Nm, RWD1 up to 120 Nm at about 3200 rpm, near the shuffle and damper modes.
   * The chain mode × order 2 crossing (10,600 rpm) shows up only as about 5 Nm in the chain. Concern #2 from the design-target list is therefore small *as long as the damper isolates*. With a locked friction disc the transient run-up showed 10 to 14 Nm (see `run_damper_study.py`).
4. **Power flow** (`05_power_flow.png`).
   * Total vibration power dissipated in the chain: up to about 1.5 kW at the 15,400 rpm crossing.
   * In the linear model the **largest energy sink is the primary damper's viscous damping**, even for the crank-nose resonances. So the damper's damping assumption also sets the crank-mode amplitudes, which is another reason to calibrate damping.
   * At high speed some cylinders take energy *out* of the vibration (negative input power, A1 above about 14,000 rpm). This is a phase effect that only the phasor view shows.

## Limits
* **Steady state at constant speed only.** Run-ups are fine as quasi-steady sweeps. Transients (tip-in, quickshift) stay in the time domain.
* **Linear.** Friction-disc locking, lash and the progressive spring are not included. The extension is describing functions (not yet implemented); check them against the transient model.
* **Cyclic irregularity is not included.** It causes a few percent at low speed (see Verification).
* **Amplitudes at resonance scale with 1/ζ, and every ζ is EST.** The phase-star map and the crossing *ranking* do not depend on ζ; the absolute torques do.
* **Mapping and firing are EST.** Changing the cylinder-to-pin mapping or the firing variant can swap which orders are dangerous.

## Use
```bash
python run_phasor.py
```
```python
from drivetorsion import model, phasor as ph
import inputs, numpy as np
dl = model.build(inputs)
exc = ph.engine_excitation(inputs, dl, np.arange(3000, 21001, 25.), inputs.PHASOR_ORDERS)
res = ph.solve(dl, exc)                      # res.X, res.T, res.V, res.Acc, res.P_in, res.P_diss
```
