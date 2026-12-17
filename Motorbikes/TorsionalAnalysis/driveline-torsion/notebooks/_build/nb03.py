NAME = "03_clutch_slip_torque_limiter"

CELLS = [
("md", r"""
# 03 — Clutch slip: a torque limiter

A multi-plate clutch transmits torque by friction. While it **sticks**, it behaves like a (stiff) spring.
While it **slips**, the torque across it is fixed by the clamping force: $T = T_c\,\mathrm{sign}(\Delta\omega)$,
whatever the inertias or the speeds. That makes the slipping clutch the easiest element to calculate by hand,
and it is why it protects everything behind it.

| section | question | hand tool |
|---|---|---|
| A | How long does it slip, and how hot does it get? | momentum + energy: $t_{sync}$, $Q = \tfrac12 J_{red}\Delta\omega^2$ |
| B | What if the engine keeps pushing? | Newton on each side |
| C | When does a stuck clutch break loose? | required torque vs. $T_c$ |
| D | What does slip do to an impact? | the dog hit with and without slip |

$T_c$ here is the slip torque referred to the crank: the real clutch holds 370 Nm at the clutch, i.e.
**178 Nm crank-referred** (× 0.48), and opens at 15.4 Nm on the coast side (notebook 5). The examples sweep
around it. Time ~25 min.
"""),
("code", r"""
import numpy as np
import matplotlib.pyplot as plt
import drivelab as dl
dl.style()

v = dl.values_from_full_model()
J_C = v["J_E"] + v["J_B"]          # crank side of the clutch: engine side + basket
J_I = v["J_I"]                     # input side: clutch pack + input shaft
RPM = dl.RPM
print(f"crank side J_C = {J_C*1e4:.1f} kg cm²,  input side J_I = {J_I*1e4:.1f} kg cm²")
"""),
("md", r"""
## A — Two inertias, one clutch: slip time and heat

Side 1 turns at $\omega_1$, side 2 at $\omega_2 < \omega_1$; the clutch closes at $t=0$. During slip each side
sees the constant torque $T_c$:

$$ \dot\omega_1 = -\frac{T_c}{J_1},\quad \dot\omega_2 = +\frac{T_c}{J_2}
\;\Rightarrow\; \frac{d\Delta\omega}{dt} = -\frac{T_c}{J_{red}}, \qquad
t_{sync} = \frac{J_{red}\,\Delta\omega}{T_c}. $$

**Momentum** fixes the final common speed: $\omega_f = (J_1\omega_1 + J_2\omega_2)/(J_1+J_2)$. The kinetic
energy lost, which is the clutch heat, is then

$$ Q = \tfrac12 J_1\omega_1^2 + \tfrac12 J_2\omega_2^2 - \tfrac12 (J_1+J_2)\,\omega_f^2
= \tfrac12\,J_{red}\,\Delta\omega^2 . $$

The heat **does not depend on $T_c$**: a weak clutch slips longer at lower torque and ends up with the same
heat. $T_c$ sets only how *fast*, and that decides the torques everywhere else.
"""),
("code", r"""
J1, J2, dw = J_C, J_I, 135.0
J_red = J1 * J2 / (J1 + J2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for Tc, col in [(100.0, "C0"), (250.0, "C1"), (500.0, "C2")]:
    ch = dl.Chain()
    ch.inertia("1", J1, w0=dw); ch.inertia("2", J2, w0=0.0)
    ch.clutch("cl", "1", "2", Tc=Tc, k=v["k_disc"], c=1.0)
    r = ch.simulate(0.008, dt=5e-6)
    ax[0].plot(r.t*1e3, r.rpm("1"), color=col, label=f"T_c = {Tc:g} Nm: side 1")
    ax[0].plot(r.t*1e3, r.rpm("2"), color=col, ls="--", label="side 2")
    ax[0].axvline(J_red*dw/Tc*1e3, color=col, lw=0.6, ls=":")
    ax[1].bar(f"{Tc:g} Nm", r.energy["dissipated cl"][-1], color=col)
ax[1].axhline(0.5*J_red*dw**2, color="k", ls="--", label="½ J_red Δω²")
ax[0].set_xlabel("time [ms]"); ax[0].set_ylabel("speed [rpm]"); ax[0].legend(fontsize=7, ncol=2)
ax[0].set_title("dotted: hand t_sync = J_red Δω / T_c")
ax[1].set_ylabel("clutch heat [J]"); ax[1].legend(); ax[1].set_title("heat is the same for every T_c")
plt.tight_layout(); plt.show()
"""),
("md", r"""
The heat is shared unevenly between the sides only in *where* it comes from: the light side changes speed a
lot, the heavy side a little. The basis of the calculation is always **momentum (final speed) first, then
energy (heat)**. Energy alone could not tell you the final speed.

## B — Slip with the engine still pushing

Now let engine torque $T_e$ act on side 1 while the clutch slips. The clearest example is a launch: side 2 is
the vehicle (so large that it hardly changes speed), side 1 is the crank side, which must come down by
$\Delta\omega$. Newton on side 1:

$$ J_1\dot\omega_1 = T_e - T_c \;\Rightarrow\; t_{sync} = \frac{J_1\,\Delta\omega}{T_c - T_e}, \qquad
Q = T_c\cdot\tfrac12\,\Delta\omega\, t_{sync} = \tfrac12 J_1\Delta\omega^2\,\frac{T_c}{T_c - T_e}. $$

The heat now exceeds $\tfrac12 J_{red}\Delta\omega^2$ ($J_{red}=J_1$ here), because the engine's work during
slip also ends up in the clutch. As $T_e$ approaches $T_c$, slip goes on and on: a clutch that cannot hold the
engine. In an upshift the ignition is cut, so $T_e$ is small (engine drag even helps). But if the cut ends
before the crank has synchronised, this formula applies.
"""),
("code", r"""
Tc, dw1 = 250.0, 135.0
for Te in [-25.0, 0.0, 60.0, 120.0, 200.0]:
    ch = dl.Chain()
    ch.inertia("crank", J_C, w0=dw1); ch.ground("vehicle", 0.0)
    ch.clutch("cl", "crank", "vehicle", Tc=Tc, k=v["k_disc"], c=1.0)
    ch.torque("crank", Te)
    r = ch.simulate(0.12, dt=1e-5)
    i = np.argmax(r.w("crank") < 0.5)
    t_hand = J_C * dw1 / (Tc - Te)
    print(f"T_e = {Te:5.0f} Nm   t_sync sim {r.t[i]*1e3:5.1f} ms  hand {t_hand*1e3:5.1f} ms   "
          f"heat sim {r.energy['dissipated cl'][i]:6.1f} J  hand {0.5*J_C*dw1**2*Tc/(Tc-Te):6.1f} J")
"""),
("md", r"""
## C — When does a stuck clutch break loose?

A stuck clutch makes both sides one body. With external torques $T_1$ on side 1 and $T_2$ on side 2, both
accelerate with $(T_1+T_2)/(J_1+J_2)$, and the clutch must carry what side 2 needs beyond its own torque:

$$ T_{req} = J_2\,\frac{T_1+T_2}{J_1+J_2} - T_2 = \frac{J_2T_1 - J_1T_2}{J_1+J_2}. $$

It slips when $|T_{req}| > T_c$. Two cases matter here:

- **Engine torque on the crank side, nothing on the input side** ($T_2=0$): the clutch carries
  $T_1\,J_2/(J_1+J_2)$. This is rule 1 of notebook 1 again; with the vehicle behind (side 2 huge) it carries
  the full engine torque. A clutch with $T_c$ above the peak engine torque holds.
- **A large torque on the input side** ($T_2$, e.g. a dog hitting): the clutch must pass $T_2\,J_1/(J_1+J_2)$
  to the crank side. With the heavy crank side, that is almost all of $T_2$. Any dog impact larger than about
  $T_c$ therefore makes the clutch slip, which is exactly what protects the crank side.
"""),
("code", r"""
print(f"share of an input-side torque the clutch must pass: J_1/(J_1+J_2) = {J1/(J1+J2):.2f}")
print(f"-> slips for input-side torques above {Tc*(J1+J2)/J1:.0f} Nm (T_c = {Tc:g} Nm)")
print(f"engine side: clutch carries {J2/(J1+J2):.2f} x T_1 with the input free, 1.00 x T_1 with the vehicle behind")
"""),
("md", r"""
## D — The dog impact with and without slip

Now the upshift situation (notebook 1, D2) with the clutch in it. The new dog connects the input shaft to the
vehicle (a ground turning at the new, 8 % lower speed). The crank side sits behind the clutch.

- **Rigid clutch:** the dog must stop the whole crank side at once, $T_{dog} = \Delta\omega\sqrt{k_{dog}(J_I + J_C)}$.
- **Slipping clutch:** the dog stops the input shaft ($\Delta\omega\sqrt{k_{dog}J_I}$). The crank side follows
  through the clutch at constant $T_c$, over $t_{sync} = J_C\Delta\omega/T_c$, and the clutch takes
  $Q = \tfrac12 J_C\Delta\omega^2$ (the vehicle side is infinite, so $J_{red}=J_C$).
"""),
("code", r"""
w_old = 16000 / RPM
w_new = w_old / v["q_step"]
dwi = w_old - w_new
k_dog = v["k_dog"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
rows = []
for Tc, col in [(150.0, "C0"), (250.0, "C1"), (350.0, "C2"), (1e5, "k")]:
    ch = dl.Chain()
    ch.inertia("crank", J_C, w0=w_old); ch.inertia("input", J_I, w0=w_old); ch.ground("vehicle", w_new)
    ch.clutch("cl", "crank", "input", Tc=Tc, k=v["k_disc"], c=0.8)
    ch.dog("dog", "input", "vehicle", k_dog, c=0.1)
    r = ch.simulate(0.03, dt=5e-6)
    lab = "no slip" if Tc > 1e4 else f"T_c = {Tc:g} Nm"
    ax[0].plot(r.t*1e3, r.rpm("crank"), color=col, label=lab)
    ax[1].plot(r.t*1e3, r.tau("cl"), color=col, label=lab)
    ax[2].plot(r.t*1e3, r.tau("dog"), color=col, label=lab, lw=0.8)
    rows.append((lab, r.tau("dog").max(), r.tau("cl").max(), r.energy["dissipated cl"][-1]))
ax[0].plot(r.t*1e3, r.rpm("vehicle"), "k:", lw=0.8, label="new gear speed")
ax[0].set_ylabel("crank speed [rpm]"); ax[1].set_ylabel("clutch torque [Nm]"); ax[2].set_ylabel("dog torque [Nm]")
for a in ax: a.set_xlabel("time [ms]")
ax[0].legend(fontsize=8); plt.suptitle("5th-gear dog engages at 16,000 rpm (crank-referred), engine cut"); plt.tight_layout(); plt.show()
print(f"hand: dog peak, slipping {dwi*np.sqrt(k_dog*J_I):.0f} Nm;  rigid {dwi*np.sqrt(k_dog*(J_I+J_C)):.0f} Nm;  "
      f"clutch heat ½ J_C Δω² = {0.5*J_C*dwi**2:.0f} J")
for lab, td, tc, q in rows:
    print(f"{lab:14s} dog peak {td:6.0f} Nm   clutch peak {tc:6.0f} Nm   clutch heat {q:6.1f} J")
"""),
("md", r"""
- With slip, the **dog peak drops from about 2600 to 950–1050 Nm**. That is the hand value for the input shaft
  alone (870 Nm) plus roughly half of $T_c$, because the clutch keeps pushing the input shaft into the dog
  while it slips. Without slip the hand value (2800 Nm) is a little high, because the disc package acts in
  series with the dog.
- The **crank side receives at most $T_c$**, for a time $J_C\Delta\omega/T_c$: 5–13 ms here. Notebook 4 shows
  what the primary damper makes of that.
- The **clutch heat is about the same, 140 J per shift, for every slipping clutch** (hand: 130 J; the ringing
  input shaft adds a little extra slip). The rigid clutch heats nothing; the energy rings in the dog instead.
- After synchronisation the clutch sticks again, and crank side plus input shaft ring together on the dog
  stiffness (~210 Hz). In the full model the damper sits in that path; notebook 4 adds it.

## Take-aways

1. **While slipping, the clutch torque is $T_c$, full stop.** No dynamics needed for the torque, only for the
   duration.
2. **Momentum first, energy second:** final speed from momentum, $t_{sync} = J_{red}\Delta\omega/T_c$, heat
   $Q = \tfrac12 J_{red}\Delta\omega^2$, independent of $T_c$ (without engine torque).
3. **A stuck clutch breaks loose when the torque needed to keep both sides together exceeds $T_c$:**
   $T_{req} = (J_2T_1 - J_1T_2)/(J_1+J_2)$.
4. **In an upshift the clutch decouples the crank side from the dog impact** and feeds it a rectangular
   torque pulse of height $T_c$ and length $J_C\Delta\omega/T_c$.

## Exercises

1. Repeat D with 3000 rpm of speed step (a lower-gear shift). What changes: heat, slip time, dog peak, clutch
   torque? Which of these could load the primary damper more?
2. In B, find $T_e$ for which the slip time doubles. What does that say about a clutch with $T_c$ only 1.2×
   the peak engine torque?
3. Give the vehicle a finite inertia (`inertia` instead of `ground`, e.g. 26.9 kg m²) and check that nothing
   changes. Why?
"""),
]
