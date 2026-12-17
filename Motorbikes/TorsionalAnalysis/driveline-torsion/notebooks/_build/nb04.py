NAME = "04_upshift_partial_model_and_hand_recipe"

CELLS = [
("md", r"""
# 04 — The upshift in a four-inertia model, and a hand-calculation recipe

Notebooks 1–3 built three rules: what an element carries, what friction does, and what a slipping clutch does.
Here they come together in the smallest model that still shows the upshift:

```
 engine side J_E ──[primary damper k, T_f]── basket J_B ──[clutch T_c]── input shaft J_I ──[dog, free play]── vehicle
   (crank, generator,                                                                          (ground at the new
    primary gear)                                                                               gear's speed)
```

| section | question |
|---|---|
| A | What happens, step by step? |
| B | How much does the damper twist while the clutch slips? (hand rule) |
| C | When does the clutch not slip at all? (the regime map) |
| D | Why the second hit, when torque returns through the dog free play, can be the worst |
| E | Where do the 130 J go? (energy account) |
| F | How close is this to the full model? |
| G | **The hand-calculation recipe** |

Time ~45 min.
"""),
("code", r"""
import os
import numpy as np
import matplotlib.pyplot as plt
import drivelab as dl
dl.style()

v = dl.values_from_full_model()
J_E, J_B, J_I = v["J_E"], v["J_B"], v["J_I"]
J_C = J_E + J_B
k, Tf, c_pd = v["k_PD"], v["T_fric"], v["c_PD"]
k_dog, q = v["k_dog"], v["q_step"]
TC0 = v["T_cap"]                                      # real drive-side slip torque, 178 Nm crank-referred
RPM = dl.RPM
N = v["n_PD"]                                         # damper speed / crank speed
STOP = np.degrees(v["phi_stop"]) * N                  # bump stop AT THE DAMPER (5 deg); twists below are at the damper
R_OUT = v["primary_ratio"] * v["ratios"][4]          # crank -> output shaft speed in 4th
GAP_REF = 1 / R_OUT                                  # 1 deg at the output shaft = GAP_REF deg at the crank

def upshift(Tc, dw_rpm=None, rpm=16000.0, gap_out_deg=0.0, t_ret=0.06, Te=-25.0, Tm=120.0,
            t_end=0.1, stop=False, w0_all=None):
    # Partial upshift model. dw_rpm: speed difference the clutch side still has when the dog meets
    # (default: the full 4th -> 5th step). gap_out_deg: dog free play to the drive flank, deg at the output shaft.
    # Engine: drag Te (ignition cut) until t_ret, then ramps to Tm in 15 ms.
    w_old = rpm / RPM
    w_new = w_old / q if dw_rpm is None else w_old - dw_rpm / RPM
    w0 = w_old if w0_all is None else w0_all
    ch = dl.Chain()
    ch.inertia("engine", J_E, w0=w0); ch.inertia("basket", J_B, w0=w0); ch.inertia("input", J_I, w0=w0)
    ch.ground("vehicle", w_new)
    ch.damper("PD", "engine", "basket", k, Tf=Tf, c=c_pd, phi_stop=v["phi_stop"] if stop else None)
    ch.clutch("clutch", "basket", "input", Tc=Tc, k=v["k_disc"], c=0.8)
    ch.dog("dog", "input", "vehicle", k_dog, c=0.1, gap=np.radians(gap_out_deg) * GAP_REF)
    f = lambda t: Te if t < t_ret else min(Tm, Te + (Tm - Te) * (t - t_ret) / 0.015)
    ch.torque("engine", f, breaks=[t_ret, t_ret + 0.015])
    return ch.simulate(t_end, dt=1e-5)

print(f"J_E {J_E*1e4:.1f}, J_B {J_B*1e4:.1f}, J_I {J_I*1e4:.1f} kg cm²;  speed step 4th->5th: "
      f"{16000*(1-1/q):.0f} rpm at 16,000 rpm")
"""),
("md", r"""
## A — One upshift, step by step

Start at the moment the 4th-gear dog is out: ignition cut (engine drag −25 Nm), everything at 16,000 rpm. The
5th-gear dog has no free play here, so it bites at once. Clutch slip torque 178 Nm (the real value), torque
back at 60 ms. Damper twist is shown **at the damper** (crank-referred twist × 0.48), against the ±5° stop.
"""),
("code", r"""
r = upshift(TC0)
t = r.t * 1e3
fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for n, ls in [("engine", "-"), ("basket", "--"), ("input", ":")]:
    ax[0].plot(t, r.rpm(n), ls, label=n)
ax[0].plot(t, r.rpm("vehicle"), "k-", lw=0.6, label="new gear speed")
ax[0].set_ylabel("speed [rpm]"); ax[0].legend(ncol=4, fontsize=8)
ax[1].plot(t, r.tau("clutch"), label="clutch"); ax[1].plot(t, r.tau("PD"), label="primary damper")
ax[1].plot(t, r.tau("dog"), label="dog", lw=0.7, alpha=0.7)
ax[1].set_ylabel("torque [Nm, crank-referred]"); ax[1].legend(fontsize=8); ax[1].set_ylim(-400, 1100)
ax[2].plot(t, r.deg("PD") * N); ax[2].axhline(STOP, color="r", ls="--", lw=0.8, label="bump stop")
ax[2].set_ylabel("damper twist at the damper [deg]"); ax[2].set_xlabel("time [ms]"); ax[2].legend(fontsize=8)
for a in ax:
    a.axvspan(0, J_C * (16000*(1-1/q)/RPM) / TC0 * 1e3, color="C1", alpha=0.08)
plt.suptitle(f"Upshift 4th→5th, T_c = {TC0:.0f} Nm (shaded: slip phase from the hand formula)"); plt.tight_layout(); plt.show()
"""),
("md", r"""
Reading the plot from the top:

1. **Dog bites.** The input shaft is forced to the new speed within a fraction of a millisecond (dog peak ~1000
   Nm, notebook 3). The clutch starts to slip at once.
2. **Slip phase (shaded, 10.9 ms).** The clutch pulls the basket down with exactly 178 Nm. The basket in turn
   pulls the engine side down **through the primary damper**: the damper carries the deceleration torque of
   the engine side, in the *drive* direction, although the ignition is off.
3. **Sync.** Engine side and input shaft meet at the new speed and the clutch sticks. The engine side, still
   swinging on the soft damper, runs back through it to about −4°: a slow (~80 Hz) ringing of the crank side
   on the damper and the dog stiffness.
4. **Torque returns** (60 ms) and loads the damper the ordinary way (notebook 1, rule 1).

The damper peak occurs in the slip phase. Section B computes it by hand.

## B — Damper twist during slip: the hand rule

**What is behind the damper during slip?** Only the basket, because the slipping clutch passes a fixed torque
and no inertia. So the damper sees a *different, faster mode* than in normal driving: engine side against
basket.

$$ J_{red,slip} = \frac{J_EJ_B}{J_E+J_B},\qquad f_{slip} = \frac{1}{2\pi}\sqrt{\frac{k}{J_{red,slip}}},\qquad
\zeta_{slip} = \frac{c}{2\sqrt{k J_{red,slip}}}. $$

**Quasi-static damper torque** (rule 1: both sides decelerate together, the clutch pulls with $T_c$, the
engine drags with $T_e$):

$$ T_{qs} = \frac{T_c\,J_E + T_e\,J_B}{J_E+J_B} \approx 0.93\,T_c . $$

**Dynamics.** The clutch torque appears as a step, and the slip lasts $t_s = J_C\,\Delta\omega/T_c$, longer
than half a period. So it is a step response (notebook 1, DLF up to 2), reduced by the viscous
overshoot $e^{-\pi\zeta/\sqrt{1-\zeta^2}}$ and by the friction disc (notebook 2, subtract $T_f$):

$$ \boxed{\;\delta_{max} \approx \frac{(T_{qs} - T_f)\,\bigl(1 + e^{-\pi\zeta/\sqrt{1-\zeta^2}}\bigr)}{k}\;} $$

Note what is **not** in it: the speed difference. A larger shift step (3000 rpm) makes the slip longer and the
clutch hotter, but does not twist the damper further.
"""),
("code", r"""
jr = J_E * J_B / J_C
Tn = 2 * np.pi * np.sqrt(jr / k)
zeta = c_pd / (2 * np.sqrt(k * jr))
ov = np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))
print(f"slip mode {1/Tn:.0f} Hz (T_n = {Tn*1e3:.2f} ms), zeta {zeta:.2f}, overshoot {ov:.2f}")

def hand_twist(Tc, Te=-25.0):
    Tqs = (Tc * J_E + Te * J_B) / J_C
    return np.degrees(max(0.0, Tqs - Tf) * (1 + ov) / k) * N      # at the damper

TCS = [80.0, 100.0, 130.0, 150.0, 177.6, 220.0]
res = {}
for dw_rpm in [1290.0, 3000.0]:
    res[dw_rpm] = [(upshift(Tc, dw_rpm=dw_rpm, t_end=0.05).deg("PD") * N).max() for Tc in TCS]
plt.plot(TCS, [hand_twist(Tc) for Tc in TCS], "k-", label="hand rule")
for dw_rpm, mk in [(1290.0, "o"), (3000.0, "s")]:
    plt.plot(TCS, res[dw_rpm], mk, label=f"simulation, {dw_rpm:.0f} rpm speed step")
plt.axhline(STOP, color="r", ls="--", lw=0.8, label="bump stop ±5°")
plt.xlabel("clutch slip torque T_c [Nm, crank-referred]"); plt.ylabel("peak damper twist at the damper [deg]")
plt.legend(); plt.title("Damper twist during clutch slip"); plt.show()
for Tc, a, b in zip(TCS, res[1290.0], res[3000.0]):
    print(f"T_c {Tc:4.0f} Nm   hand {hand_twist(Tc):.2f}°   sim {a:.2f}° (1290 rpm)  {b:.2f}° (3000 rpm)")
"""),
("md", r"""
The speed step really does not matter. **This is the formula behind "the clutch is a torque limiter for the
damper".** With the real, soft damper, however, the hand rule is an **upper bound**: the simulation stays
20–25 % below it.

Why: the rule assumes the clutch pulls with a constant $T_c$ for at least half a period of the slip mode,
here 3 ms. In that time the input shaft, bouncing on the dog (no free play in this run), swings back up to the
basket's speed, and the clutch briefly stops slipping. That chops the pulse. A stiffer damper, with a shorter
period, peaks before the bounce, and the rule is then close.

To keep the 5° stop, read off the curve: $T_c$ should stay below about 145 Nm by the hand rule, or about
185 Nm by the simulation. **The real clutch (178 Nm) sits right at the limit of this damper.**

Inverted, it gives the **minimum damper rate for a known clutch** (the twist must stay below $\varphi_{stop}$
with a margin $m$):

$$ k_{min} = \frac{(T_{qs}-T_f)(1+e^{-\pi\zeta/\sqrt{1-\zeta^2}})}{m\,\varphi_{stop}}\quad
\text{(ζ depends on } k\text{, so iterate once)} . $$

## C — When the clutch does not slip: the regime map

If the clutch side has only a small speed difference left when the dog bites, the dog impact is too weak to
break the clutch loose (notebook 3, C). Then the whole crank side is stopped through the dog, the damper sees
an **impact**, and its twist grows with the speed difference instead of with $T_c$.

This matters for the real shift, where the engine drag has already slowed the crank during the dogs' free
flight. The map below shows both regimes.
"""),
("code", r"""
DWS = [100.0, 200.0, 300.0, 450.0, 600.0, 900.0, 1290.0, 2000.0]
fig, ax = plt.subplots(figsize=(9, 5))
for Tc, col in [(100.0, "C0"), (TC0, "C1"), (250.0, "C2"), (1e5, "k")]:
    tw = [(upshift(Tc, dw_rpm=d, t_end=0.04).deg("PD") * N).max() for d in DWS]
    lab = "clutch never slips" if Tc > 1e4 else f"T_c = {Tc:g} Nm"
    ax.plot(DWS, tw, "o-", color=col, label=lab)
    if Tc < 1e4:
        ax.axhline(hand_twist(Tc), color=col, ls=":", lw=1)
        dw_star = Tc * (J_C + J_I) / J_C / np.sqrt(k_dog * J_I) * RPM   # dog impact just breaks the clutch loose
        ax.axvline(dw_star, color=col, ls="--", lw=0.6)
ax.axhline(STOP, color="r", ls="--", lw=0.8)
ax.set_xscale("log"); ax.set_xlabel("speed difference left when the dog bites [rpm, crank]")
ax.set_ylabel("peak damper twist at the damper [deg]")
ax.set_title("dotted: hand rule (clutch limit); dashed: dog impact just breaks the clutch loose")
ax.legend(); plt.show()
"""),
("md", r"""
Read it like this:

- **Left part (small speed difference):** all curves lie on the black "never slips" curve. The clutch holds,
  the impact sets the twist, and it grows with the speed difference.
- **Right part:** each curve flattens at its own clutch limit (dotted line). Adding speed difference only adds
  slip time and heat.
- **The knee** sits roughly where the dog impact on the input shaft alone,
  $\Delta\omega\sqrt{k_{dog}J_I}$, exceeds what the clutch can pass, about $T_c (J_C+J_I)/J_C$ (dashed lines).

**Damper peak ≈ the smaller of the impact limit and the clutch limit.** A strong clutch is safe only if the
speed difference at dog contact is small; a weak clutch protects the damper whatever the speed difference.

## D — The second hit: torque returning through the dog free play

The dogs have free play. After synchronisation the dog may sit anywhere in its window, often on the coast
flank because the ignition is still cut. When the torque returns, the whole crank side (clutch stuck)
accelerates through the free play $s$ before the drive flank bites. Energy gives the speed difference at
contact, as long as you take the right inertia (everything that moves, $J_C+J_I$):

$$ T_e\,s = \tfrac12 (J_C + J_I)\,\Delta\omega_2^2 \;\Rightarrow\;
\Delta\omega_2 = \sqrt{\frac{2\,T_e\,s}{J_C+J_I}} . $$

For a free play of 20° at the output shaft (a full ±10° window), 52° at the crank (0.91 rad), and 120 Nm:
$\Delta\omega_2$ ≈ 117 rad/s ≈ **1120 rpm, as large as the shift step itself**. The second hit then lands on the
regime map as a full new event, and the engine torque adds to it. In the full model this is where the damper
peak sits (60–78 ms).

Below: everything synchronised, the engine torque back at 120 Nm, the dog at distance $s$ from its drive flank.
"""),
("code", r"""
w = 16000 / RPM
rows = []
for s_out in [0.0, 2.5, 5.0, 10.0, 15.0, 20.0]:
    s = np.radians(s_out) * GAP_REF
    rr = upshift(TC0, dw_rpm=0.0, gap_out_deg=s_out, t_ret=0.0, Te=120.0, Tm=120.0, t_end=0.06, w0_all=w)
    on = np.abs(rr.tau("dog")) > 1.0
    i = np.argmax(on) if on.any() else -1
    dw_sim = (rr.w("input")[i] - rr.w("vehicle")[i]) * RPM if on.any() else 0.0
    dw_hand = np.sqrt(2 * 120.0 * s / (J_C + J_I)) * RPM
    rows.append((s_out, dw_hand, dw_sim, (rr.deg("PD") * N).max()))
for s_out, dh, ds, tw in rows:
    print(f"free play to the drive flank {s_out:4.1f} deg (output)  speed diff at contact: hand {dh:5.0f} rpm, "
          f"sim {ds:5.0f} rpm   peak damper twist {tw:.2f} deg")
"""),
("md", r"""
The energy estimate of the speed difference matches the simulation to a few rpm. The twist grows with the free
play, from 4.7° to 5.9° at the damper, and **passes the 5° stop beyond about 12° of free play**. The upper
bound is the hand rule of B with the engine pushing ($T_e$ = +120 Nm instead of −25 Nm drag):
`hand_twist(TC0, Te=120)` = 6.7°. With the engine torque on top, the second hit is the larger event. Hence, in the full model, dog play pushes the damper into the stop at higher $T_c$, and
the peak occurs when the torque returns.

Two practical consequences: **the torque-return ramp** (slower = less speed difference built up in the free
play), and **the moment the torque returns** (before or after the dog has settled on its drive flank) are as
important as the cut duration.

## E — Where does the energy go?

The energy account of the run in A, from the moment the dog bites until the crank side has synchronised
(before the torque returns). Kinetic energy is counted relative to the new gear speed, so "work in" is
what the vehicle (ground) absorbs or delivers.
"""),
("code", r"""
E = r.energy
i_end = np.searchsorted(r.t, 0.03)
w_v = r.w("vehicle")
ke_rel = 0.5 * (J_E * (r.w("engine") - w_v)**2 + J_B * (r.w("basket") - w_v)**2 + J_I * (r.w("input") - w_v)**2)
items = {
    "relative kinetic energy at the start  ½ J_C Δω² + ...": ke_rel[0],
    "clutch heat": E["dissipated clutch"][i_end],
    "primary damper (friction disc + viscous)": E["dissipated PD"][i_end],
    "dog (impact damping)": E["dissipated dog"][i_end],
    "still oscillating at 30 ms (kinetic + springs)": ke_rel[i_end] + E["stored"][i_end],
}
for kname, val in items.items():
    print(f"{kname:55s} {val:7.1f} J")
dw0 = 16000 * (1 - 1 / q) / RPM
print(f"hand: clutch heat ½·J_C·Δω² = {0.5*J_C*dw0**2:.1f} J;  with the −25 Nm drag helping (notebook 3, B): "
      f"½·J_C·Δω²·T_c/(T_c−T_e) = {0.5*J_C*dw0**2*TC0/(TC0+25):.1f} J")
print("(the engine drag and the vehicle's reaction exchange the rest; the full account closes to "
      f"{abs(E['balance error']).max():.1e} J)")
"""),
("md", r"""
About three quarters of the energy ends up as clutch heat, close to notebook 3's formula once the engine drag
is included (it helps to slow the crank, so the clutch has less to do). The primary damper takes about 18 J,
an eighth, mostly in its friction disc: **the damper does not absorb the shift, it only has to survive the clutch
torque.** That is why the damper design follows the clutch slip torque.

## F — How close is this to the full model?

The full model (`run_upshift_study.py`) adds:
- the old dog unloading;
- the free flight with engine drag, which reduces the speed difference at contact;
- the flexible crank;
- the engine ripple;
- dog bounce.

Below are its damper peaks next to the two hand limits.
"""),
("code", r"""
p = os.path.join("..", "results", "upshift", "study.csv")
if os.path.exists(p):
    import csv
    rows = [r_ for r_ in csv.DictReader(open(p)) if r_["set"] == "A" and float(r_["TCap"]) < 1e3]
    full = {}
    for r_ in rows:
        full.setdefault(float(r_["gap"]), {})[float(r_["TCap"])] = float(r_["dmax"])
    tcs = sorted(full[0.0])
    plt.plot(tcs, [hand_twist(T) for T in tcs], "k-", lw=2, label="hand rule (clutch limit)")
    for g_, col in zip(sorted(full), ["C2", "C0", "C1", "C3"]):
        plt.plot(tcs, [full[g_][T] for T in tcs], "o--", color=col, label=f"full model, dog play ±{g_:g}°")
    plt.axhline(STOP, color="r", ls="--", lw=0.8)
    plt.xlabel("clutch slip torque T_c [Nm]"); plt.ylabel("peak damper twist at the damper [deg]"); plt.legend(fontsize=8)
    plt.title("Full model (16,000 rpm, 40 ms cut) vs. hand rule"); plt.show()
else:
    print("results/upshift/study.csv not found - run run_upshift_study.py in the parent folder first")
"""),
("md", r"""
The full model has the anti-hopping clutch (coast side 15.4 Nm), the asymmetric damper (77 / 37 Nm/deg at the
damper) and runs here without the bump stop, so its twist is the travel the damper would need.

- **The full model stays about 20 % below the hand rule at every slip torque and every dog play.** The free
  flight has already taken part of the speed difference, and the bouncing input shaft chops the slip pulse
  (B). The hand rule is a safe upper bound.
- **At the real value (178 Nm) the full model needs 4.9–5.2°: right at the 5° stop.** It crosses 5° at about
  175 Nm. Dog play changes this by less than 0.3°.
- So with this clutch, the 77 Nm/deg damper has no margin in an upshift. Inverting the hand rule, or the
  full-model sweep (`UPSHIFT.md`), gives the rate needed: about 93 Nm/deg for a 10 % margin.

So the hand rule gives the **slip-phase load**. The regime map tells you whether the slip phase happens at
all, and the torque return (notebook 1's ramp DLF) sets a floor below it. That is the level of understanding a hand calculation can deliver. The details (bounce, ripple,
crank flexibility) are what the full model is for.

## G — The hand-calculation recipe

Your instinct, energy plus torque plus inertia, is right. The order matters, and so does including every
place energy can go:

0. **Refer everything to one speed** (here the crank): $J n^2$, $k n^2$, $T n$, $\varphi/n$, and convert
   the answer back where you compare it with a part's limit (the damper's ±5° are at the basket).
1. **Split the event into phases** (dogs out → free flight → dog contact → slip → stick → torque return).
   For each phase write down which elements are **slipping** (fixed torque, no inertia passes) and which are
   **stuck** (rigid or a spring).
2. **Momentum first.** Which speeds must become equal, and what is the common speed? → $\Delta\omega$,
   $J_{red}$, the final speed.
3. **Torques from Newton (rule 1).** An element carries what accelerates the inertia behind it. A slipping
   clutch carries $T_c$, full stop.
4. **Time scales.** Compare the load's rise time and duration with the period of the mode *of that phase*
   (here: the 165 Hz slip mode, not the 99 Hz driving mode). Step → DLF up to 2 (minus damping); short pulse
   → impulse; slow ramp → quasi-static.
5. **Friction.** Subtract $T_f$ from the driving torque for a one-way swing; check lock-up for small
   oscillations ($A$ vs. $T_f$).
6. **Energy for peaks and heat**, with the right inertia:
   - impact: $T = \Delta\omega\sqrt{kJ_{red}}$;
   - step: $\delta = 2(T_{qs}-T_f)/k$;
   - clutch heat: $\tfrac12 J_{red}\Delta\omega^2$, more if the engine pushes during slip;
   - free play: $T_e\,s = \tfrac12 J\Delta\omega^2$.
7. **Take the smaller of the competing limits** (clutch limit vs. impact limit), then **check one case with a
   simulation**. `drivelab` closes the energy account, so every term of your hand balance can be compared.

**Typical traps:**
- using the engine torque instead of the share an element really carries;
- using $\tfrac12 J_1\Delta\omega^2$ instead of $\tfrac12 J_{red}\Delta\omega^2$;
- forgetting friction work;
- using the driving-mode frequency for a phase in which the clutch slips;
- assuming a friction damper's ζ is constant.

## Exercises

1. Use the inverted rule in B to find the minimum damper rate for $T_c$ = 150, 178 and 200 Nm with 10 %
   margin to the stop (remember: the rule is an upper bound with this damper). Check one with `upshift(..., stop=True)`.
2. Halve the torque-return ramp time in `upshift` (edit the 0.015). How does the second hit in D change?
3. Give the basket more inertia (e.g. ×3). What happens to the slip mode, the overshoot and the damper twist?
   Why could a heavier basket be *good* for the damper?
4. Move the friction disc's effect: set $T_f$ = 0 and 60 Nm in B. Compare with notebook 2's isolation result:
   which way would you change $T_f$ for the upshift, and which way for high-rpm isolation?
"""),
]
