NAME = "01_two_inertias_and_a_spring"

CELLS = [
("md", r"""
# 01 — Two inertias and a spring: torque, inertia and energy

The primary damper, the clutch and the dogs all reduce, for a first understanding, to the same building block:
**two inertias joined by a spring**. This notebook builds the hand rules for that block and checks every one
against a simulation. It also answers the question behind the series: *can I reason with energy, torque and
inertia by hand, and when does it go wrong?*

| section | question | hand tool |
|---|---|---|
| A | How much torque does the spring carry? | Newton: the torque that accelerates what is behind it |
| B | How fast does it ring? | reduced inertia $J_{red}$ |
| C | When is a load "sudden"? | dynamic load factor vs. rise time / period |
| D | Can I get the peak from energy? | work–energy, **with momentum** |

All numbers are the real chain lumped into a few inertias, from `inputs.py`, so every result can be compared
with the full model. Time ~30 min.

**Units: everything is referred to the crank.** A part turning at $n$ times crank speed enters with
$J n^2$, $k n^2$, torque $T n$ and angle $\varphi/n$. The primary damper sits in the clutch basket
($n$ = 0.48): its 77 Nm/deg at the damper are $77 \cdot 0.48^2$ = 17.7 Nm/deg = 1016 Nm/rad at the crank,
and its ±5° bump stop is ±10.4° in crank degrees. Where a damper twist matters, the notebooks convert it back
to the damper (× 0.48).
"""),
("code", r"""
import numpy as np
import matplotlib.pyplot as plt
import drivelab as dl
dl.style()

v = dl.values_from_full_model()
J_E = v["J_E"]                          # crank + generator + primary gear (everything before the damper)
J_D = v["J_B"] + v["J_I"] + v["J_O"]    # basket + clutch pack/input shaft + output shaft (behind the damper)
k = v["k_PD"]                           # primary damper rate
print(f"J_E = {J_E*1e4:.1f} kg cm²   J_D = {J_D*1e4:.1f} kg cm²   k = {k:.0f} Nm/rad ({k*np.pi/180:.0f} Nm/deg)")
"""),
("md", r"""
**Why only these two?** Behind the output shaft sit the chain and sprocket hub, then the rear-wheel damper
RWD1 (773 Nm/rad), the wheel and the vehicle. For a first look we let the damper mode "see" only $J_E$ against
$J_D$. Section B shows that this is rough here: RWD1 is not much softer than the primary damper
(773 against 1016 Nm/rad), and one extra spring fixes it. (The chain itself, 4970 Nm/rad, is stiff compared
with these small inertias; its own mode is at 354 Hz.) Slow manoeuvres are different: there the vehicle is connected, which we
use in section A.

## A — How much torque does the spring carry?

Apply a constant torque $T$ to $J_E$ and let the chain run free. After the transient both inertias accelerate
together with $\alpha = T/(J_E+J_D)$. Cut free $J_D$: the only torque on it is the spring torque, so

$$ T_{spring} = J_D\,\alpha = T\,\frac{J_D}{J_E+J_D}. $$

**Rule 1: an element carries the torque needed to accelerate everything behind it** (plus whatever resists
behind it). It is *not* simply "the engine torque".
"""),
("code", r"""
T = 120.0
ch = dl.Chain()
ch.inertia("E", J_E); ch.inertia("D", J_D)
ch.spring("PD", "E", "D", k, c=1.0)          # a little damping so the transient dies out
ch.torque("E", T)
r = ch.simulate(0.15)
hand = T * J_D / (J_E + J_D)
plt.plot(r.t*1e3, r.tau("PD"), label="simulation")
plt.axhline(hand, ls="--", color="k", label=f"hand: T·J_D/(J_E+J_D) = {hand:.1f} Nm")
plt.axhline(2*hand, ls=":", color="r", label="2 × hand (first peak without damping, see C)")
plt.xlabel("time [ms]"); plt.ylabel("damper torque [Nm]"); plt.legend(); plt.title("120 Nm on the engine side, chain free")
plt.show()
print(f"settled: {r.tau('PD')[-1]:.2f} Nm  vs hand {hand:.2f} Nm")
"""),
("md", r"""
(The damping used here, ζ ≈ 0.26, keeps the first peak below the 2× of an undamped system; section C explains the 2×.)

With the chain free (clutch open, or the dogs out during a shift) the damper carries only 28 % of the engine
torque. In normal driving the vehicle sits behind the damper: its inertia is so large that
$J_D/(J_E+J_D)\to 1$ and the damper carries the full engine torque, minus the small part that accelerates
$J_E$ itself. The same rule gives both cases; only "what is behind" changes.

This is the first tool for the upshift: **as long as the clutch slips, what is behind the damper is only the
basket**. Notebooks 3 and 4 build on that.

## B — How fast does it ring? Reduced inertia

Relative motion of two free inertias obeys

$$ J_{red}\,\ddot\delta + k\,\delta = T\,\frac{J_D}{J_E+J_D},\qquad J_{red} = \frac{J_E J_D}{J_E+J_D},
\qquad f_n = \frac{1}{2\pi}\sqrt{\frac{k}{J_{red}}}. $$

$J_{red}$ is always smaller than the smaller of the two: the light side dominates. Here it is $J_D$.
"""),
("code", r"""
J_red = J_E * J_D / (J_E + J_D)
f_n = np.sqrt(k / J_red) / (2 * np.pi)
ch = dl.Chain()
ch.inertia("E", J_E); ch.inertia("D", J_D)
ch.spring("PD", "E", "D", k)
r = ch.simulate(0.03, phi0={"E": np.radians(1.0)})
zc = r.t[1:][np.diff(np.sign(r.delta("PD"))) != 0]
f_sim = 1 / (2 * np.mean(np.diff(zc)))
print(f"J_red = {J_red*1e4:.2f} kg cm²   hand f_n = {f_n:.1f} Hz   simulation {f_sim:.1f} Hz   (full chain: 99 Hz)")
# the same two inertias, with the rear-wheel damper RWD1 (773 Nm/rad) from J_D to the vehicle (standing still)
M_ = np.diag([J_E, J_D]); K_ = np.array([[k, -k], [-k, k + 773.0]])
f2 = np.sort(np.sqrt(np.linalg.eigvals(np.linalg.solve(M_, K_)).real)) / (2 * np.pi)
print(f"with RWD1 to ground: {f2[0]:.1f} Hz (shuffle; full chain 26.5 Hz) and {f2[1]:.1f} Hz (damper; full chain 99 Hz)")
"""),
("md", r"""
The two-inertia model gives 83 Hz against 99 Hz in the full chain. Here the "vehicle stands still behind a
soft RWD1" assumption is too crude, because RWD1 is nearly as stiff as the damper. Adding RWD1 as one spring to
ground gives 100 Hz, and the shuffle mode (27 Hz) appears for free. **Lumping works as long as the parts you
merge move almost rigidly, and the springs you drop are much softer than the one you study, in the mode you
care about** (`REDUCTION.md` has the details).

## C — When is a load "sudden"? The dynamic load factor

A torque step of size $T_{qs}$ (the quasi-static spring torque from A) makes the spring overshoot to
**twice** that value. A ramp of duration $t_r$ is gentler. For an undamped oscillator with period
$T_n = 1/f_n$ the peak is

$$ \mathrm{DLF} = \frac{T_{peak}}{T_{qs}} = 1 + \frac{|\sin(\pi t_r/T_n)|}{\pi t_r/T_n}. $$

- $t_r \ll T_n$: it is a step, DLF = 2.
- $t_r \gg T_n$: quasi-static, DLF → 1.
- In between the DLF drops to exactly 1 whenever the ramp lasts a whole number of periods: the ramp's
  start and end kicks cancel.
"""),
("code", r"""
Tn = 1 / f_n
ratios = np.linspace(0.02, 4, 200)
dlf = 1 + np.abs(np.sin(np.pi * ratios)) / (np.pi * ratios)
sims = []
for x in [0.05, 0.3, 0.5, 0.8, 1.0, 1.5, 2.2, 3.0]:
    tr = x * Tn
    ch = dl.Chain()
    ch.inertia("E", J_E); ch.inertia("D", J_D)
    ch.spring("PD", "E", "D", k)
    ch.torque("E", lambda t, tr=tr: T * min(1.0, t / tr), breaks=[tr])
    r = ch.simulate(tr + 3 * Tn, dt=1e-5)
    sims.append((x, r.tau("PD").max() / hand))
plt.plot(ratios, dlf, label="hand formula")
plt.plot(*zip(*sims), "o", label="simulation")
for lab, tr in [("quickshift cut ramp 5 ms", 0.005), ("torque return 15 ms", 0.015), ("tip-in 20 ms", 0.020)]:
    plt.axvline(tr / Tn, color="0.6", ls=":"); plt.text(tr / Tn, 1.9, lab, rotation=90, va="top", fontsize=8)
plt.xlabel("rise time / period of the damper mode  t_r / T_n"); plt.ylabel("peak / quasi-static")
plt.legend(); plt.title(f"Dynamic load factor (T_n = {Tn*1e3:.2f} ms)"); plt.show()
"""),
("md", r"""
For the damper mode ($T_n$ ≈ 12 ms in the two-mass model, 10 ms in the full chain) the engine-torque ramps of
our manoeuvres (5–20 ms) are only 0.4–1.7 periods long. The 5 ms torque drop of an ignition cut is almost a
step (DLF ≈ 1.7); the 15–20 ms ramps still give about 1.2. **A dog hitting, or a clutch that suddenly grabs,
takes well under a millisecond: that is a true step, DLF ≈ 2.** With this soft damper both the throttle and
the shift load it dynamically.

## D — Can I get the peak from energy?

The work–energy theorem is always true. Whether it *gives you the answer* depends on whether you know where
the energy goes. Two cases.

### D1 — Step torque: energy works, if you use the right torque

For a constant torque applied suddenly with no losses, the work done equals the spring energy at the peak
(the relative velocity is zero there):

$$ T_{qs}\,\delta_{max} = \tfrac12 k\,\delta_{max}^2 \;\Rightarrow\; \delta_{max} = \frac{2\,T_{qs}}{k}. $$

That *is* the DLF of 2. The trap: with two free inertias, $T_{qs}$ is the share from A, $T\,J_D/(J_E+J_D)$,
**not** the engine torque $T$. Using $T$ overestimates the twist by a factor of $(J_E+J_D)/J_D$ = 3.6 here.
Part of the engine's work goes into accelerating both inertias together, and that energy never reaches the spring.
"""),
("code", r"""
ch = dl.Chain()
ch.inertia("E", J_E); ch.inertia("D", J_D)
ch.spring("PD", "E", "D", k)
ch.torque("E", T)
r = ch.simulate(0.01, dt=1e-5)
print(f"simulated peak twist              {r.deg('PD').max():.3f} deg")
print(f"energy with the share T·J_D/(J_E+J_D)  {np.degrees(2*hand/k):.3f} deg   <- correct")
print(f"energy with the full engine torque T   {np.degrees(2*T/k):.3f} deg   <- the common mistake")
E = r.energy
i = np.argmax(r.deg("PD"))
print(f"at the peak: work in {E['work in'][i]:.3f} J = kinetic {E['kinetic'][i]:.3f} J + spring {E['stored'][i]:.3f} J")
"""),
("md", r"""
### D2 — Impact: only the *relative* kinetic energy is available

Two inertias with a speed difference $\Delta\omega$ meet through a spring: a dog engaging, or a clutch grabbing
without slip. At maximum compression both turn at the same speed, and **momentum conservation fixes that
speed**. Only the energy of the relative motion can go into the spring:

$$ \tfrac12 k\,\delta_{max}^2 = \tfrac12 J_{red}\,\Delta\omega^2 \;\Rightarrow\;
T_{max} = k\,\delta_{max} = \Delta\omega\,\sqrt{k\,J_{red}}. $$

The common mistake is $\tfrac12 J_1\Delta\omega^2$, the full kinetic energy of one side. When the other side
is huge (the vehicle) both agree; when they are similar it overestimates.

**Example: the 5th-gear dog hits.** In 5th the input shaft may only turn at $1/1.0875$ of its old speed, so it is
8 % too fast. At 16,000 rpm (crank-referred) that is $\Delta\omega$ ≈ 135 rad/s (1290 rpm). The output side (vehicle) is effectively infinite.
How large is $J_{red}$? It depends on **what is rigidly attached to the input shaft at that moment**:
"""),
("code", r"""
dw = (1 - 1 / v["q_step"]) * 16000 * np.pi / 30      # input shaft must drop to 1/1.0875 of its speed
k_dog = v["k_dog"]
cases = {"clutch slips: input shaft + clutch hub only": v["J_I"],
         "clutch holds: + basket + whole engine side": v["J_I"] + v["J_B"] + J_E}
r_out = v["primary_ratio"] * v["ratios"][4]
for lab, Jr in cases.items():
    Tmax = dw * np.sqrt(k_dog * Jr)
    ch = dl.Chain()
    ch.inertia("in", Jr, w0=dw); ch.ground("vehicle", 0.0)
    ch.spring("dog", "in", "vehicle", k_dog)
    r = ch.simulate(0.003, dt=2e-6)
    print(f"{lab:45s} hand {Tmax:6.0f} Nm  sim {r.tau('dog').max():6.0f} Nm  (crank-referred; "
          f"output shaft {Tmax / r_out:5.0f} Nm)")
"""),
("md", r"""
If the clutch held, the dog would have to stop the whole crank side at once: about 2800 Nm at the crank, or
7300 Nm on the output shaft. A slipping clutch leaves only the input shaft and hub to stop, about 870 Nm
(2300 Nm on the output shaft, before any sensor filtering). **The clutch decides what the impact "sees".**
That is the core of the upshift story; notebook 3 looks at the slipping clutch itself.

### D3 — When energy alone cannot answer

Energy gives a peak only if you know **how much energy reaches the element**. That fails when:

- **momentum ties part of the energy** to the common motion (D1, D2). Handle it with $J_{red}$ or the torque
  share.
- **friction dissipates an amount that depends on the path** (friction disc, clutch slip). You need the force
  history, i.e. Newton (notebooks 2 and 3).
- **timing matters**: a second impact, a ramp that cancels its own kick (C), a short slip acting like an
  impulse (notebook 4).

So your approach is right, with one addition: **work with torque and momentum first** (who accelerates whom,
which speeds must become equal), then **use energy for the peak**, and include every place energy can go.
The energy account in `drivelab` always closes, so you can check each hand balance against it:
"""),
("code", r"""
ch = dl.Chain()
ch.inertia("in", v["J_I"], w0=dw); ch.ground("vehicle", 0.0)
ch.spring("dog", "in", "vehicle", k_dog, c=0.5)
r = ch.simulate(0.02, dt=2e-6)
E = r.energy
plt.stackplot(r.t*1e3, E["kinetic"], E["stored"], E["dissipated"], labels=["kinetic", "spring", "dissipated"])
plt.xlabel("time [ms]"); plt.ylabel("energy [J]"); plt.legend(loc="upper right")
plt.title("Dog impact (clutch slipping): every joule accounted for"); plt.show()
print(f"largest balance error {abs(E['balance error']).max():.1e} J of {E['kinetic'][0]:.2f} J")
"""),
("md", r"""
## Take-aways

1. **Element torque = the torque that accelerates everything behind it** (plus any resistance behind it).
   The damper carries the full engine torque only because the vehicle is behind it.
2. **$J_{red} = J_1J_2/(J_1+J_2)$** sets the frequency of two-mass systems and the energy available in an
   impact. The lighter side dominates.
3. **Rise time relative to the period decides the overshoot.** Up to 2× for a step; about 1 when the rise
   takes longer than the period. For the soft primary damper (~10 ms period) even the engine-torque ramps
   are fairly sudden; impacts and grabbing clutches are steps.
4. **Energy works when the losses and the momentum split are known.** Then it gives the peak in one line:
   $\delta_{max} = 2T_{qs}/k$ for a step, $T_{max} = \Delta\omega\sqrt{kJ_{red}}$ for an impact.

## Exercises

1. Apply 120 Nm with the vehicle attached through the chain spring (4970 Nm/rad, vehicle as `ground`). How
   much does the damper carry after the transient? Why is it slightly less than 120 Nm?
2. Repeat C with a 5 ms ramp. Where does the quickshift's torque drop sit on the DLF curve, and what does
   that mean for the old cut-only quickshift model?
3. Halve the damper rate. How do $f_n$, the step twist and the impact torque change? (Watch: twist ∝ 1/k,
   impact torque ∝ √k.)
"""),
]
