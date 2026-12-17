NAME = "05_asymmetric_damper_and_anti_hopping_clutch"

CELLS = [
("md", r"""
# 05 — Asymmetric damper and anti-hopping clutch

Two new data points (2026-12-15) change the picture of notebooks 1–4:

- The **primary damper is asymmetric**: 77 Nm/deg on the drive side, 37 Nm/deg on the coast side (engine
  braking). Friction disc 30 Nm and bump stop ±5° unchanged.
- The **clutch is an anti-hopping (slipper) clutch**. On the drive side it holds about 370 Nm at the clutch;
  on the coast side a ramp opens it from 32 Nm. Referred to the crank (primary ratio 0.48): **178 Nm drive,
  15.4 Nm coast**.

| section | question | hand tool |
|---|---|---|
| A | How does a spring with two rates oscillate? | half periods, harmonic-mean frequency, amplitude ratio √(k_d/k_c) |
| B | Which side does a load step see? | notebook 2 rule per side |
| C | What does the slipper do in coast? | torque limit 15.4 Nm, engine falls away at (|T_drag| − T_cc)/J |
| D | The upshift with both | the coast side is protected; the drive side follows the clutch limit |

Time ~30 min.
"""),
("code", r"""
import numpy as np
import matplotlib.pyplot as plt
import drivelab as dl
dl.style()

v = dl.values_from_full_model()
J_E, J_B, J_I, J_O = v["J_E"], v["J_B"], v["J_I"], v["J_O"]
J_D, J_C = J_B + J_I + J_O, J_E + J_B
k_d = v["k_PD"]                      # drive side: 77 Nm/deg at the damper = 1016 Nm/rad crank-referred
k_c = v["k_PD_coast"]                # coast side: 37 Nm/deg at the damper = 488 Nm/rad crank-referred
n_PD = N = v["n_PD"]                 # damper speed / crank speed: angles x N are AT THE DAMPER
Tf, c_pd = v["T_fric"], v["c_PD"]
Tc_d, Tc_c = 370.0 * v["primary_ratio"], 32.0 * v["primary_ratio"]
RPM = dl.RPM
print(f"damper: {k_d:.0f} / {k_c:.0f} Nm/rad (drive / coast);  clutch: {Tc_d:.1f} / {Tc_c:.1f} Nm crank-referred")
"""),
("md", r"""
## A — A spring with two rates

Let the damper swing freely around zero twist. Each half swing is a pure oscillation on one rate, so it lasts
half a period of that rate:

$$ T_{bi} = \tfrac12 T_d + \tfrac12 T_c \;\Rightarrow\;
f_{bi} = \frac{2 f_d f_c}{f_d + f_c}, \qquad f_{d,c} = \frac{1}{2\pi}\sqrt{\frac{k_{d,c}}{J_{red}}} . $$

Energy is conserved through zero (the spring is empty there), so $\tfrac12 k_d a_d^2 = \tfrac12 k_c a_c^2$ and

$$ \frac{a_c}{a_d} = \sqrt{\frac{k_d}{k_c}} = 1.44 . $$

**The oscillation leans to the soft side**: the mean twist is no longer zero, and the motion contains every
harmonic of $f_{bi}$, not just one frequency.

On the bike this only applies when the torque crosses zero (tip-in, tip-out, ignition cut). Under steady drive
the damper sits preloaded on the drive side and small oscillations see only 77 Nm/deg, so the modal analysis
with the drive rate stays valid there.
"""),
("code", r"""
J_red = J_E * J_D / (J_E + J_D)
f_d, f_c = [np.sqrt(kk / J_red) / (2*np.pi) for kk in (k_d, k_c)]
f_bi = 2 * f_d * f_c / (f_d + f_c)
ch = dl.Chain()
ch.inertia("E", J_E); ch.inertia("D", J_D)
ch.damper("PD", "E", "D", k_d, k_coast=k_c)
r = ch.simulate(0.03, dt=5e-6, phi0={"E": np.radians(2.0)})
d = r.deg("PD") * N
up = r.t[1:][(d[:-1] < 0) & (d[1:] >= 0)]
print(f"f_drive {f_d:.0f} Hz, f_coast {f_c:.0f} Hz -> hand f_bi {f_bi:.0f} Hz, simulation {1/np.mean(np.diff(up)):.0f} Hz")
print(f"amplitudes: drive {d.max():.2f} deg, coast {d.min():.2f} deg, ratio {-d.min()/d.max():.2f} (hand {np.sqrt(k_d/k_c):.2f});"
      f" mean twist {np.mean(d):.2f} deg")
plt.plot(r.t*1e3, d, label="two rates 77 / 37 Nm/deg")
ch2 = dl.Chain(); ch2.inertia("E", J_E); ch2.inertia("D", J_D); ch2.spring("PD", "E", "D", k_d)
plt.plot(r.t*1e3, ch2.simulate(0.03, dt=5e-6, phi0={"E": np.radians(2.0)}).deg("PD") * N, alpha=0.6, label="symmetric 77 Nm/deg")
plt.axhline(0, color="k", lw=0.5); plt.xlabel("time [ms]"); plt.ylabel("damper twist at the damper [deg]"); plt.legend()
plt.title("Free swing from 2° (no damping)"); plt.show()
print("full chain, modal: damper mode 99 Hz with the drive rate, 81 Hz with the coast rate;"
      " order-2 crossing 2980 rpm (drive) / 2420 rpm (coast) - both below the 4000 rpm range")
"""),
("md", r"""
## B — Load steps per side

Notebook 2's rule holds per side (twists shown at the damper): a step that drives the damper into the coast side twists it by
$2(T_{qs}-T_f)/k_c$, about **twice** as far as the same step on the drive side. A coast step therefore uses up
the ±5° much sooner, unless something limits the coast torque. That something is the slipper clutch.
"""),
("code", r"""
T = 80.0
for lab, sign, kk in [("drive step +80 Nm", 1, k_d), ("coast step -80 Nm", -1, k_c)]:
    ch = dl.Chain(); ch.inertia("E", J_E); ch.ground("wheel", 0.0)
    ch.damper("PD", "E", "wheel", k_d, Tf=Tf, k_coast=k_c, phi_presl=np.radians(0.005))
    ch.torque("E", sign * T)
    r = ch.simulate(0.02, dt=5e-6)
    peak = (r.deg("PD") * N).max() if sign > 0 else (r.deg("PD") * N).min()
    print(f"{lab}: sim {peak:+.2f} deg   hand ±2(T - T_f)/k = {sign*np.degrees(2*(T - Tf)/kk)*N:+.2f} deg (at the damper)")
"""),
("md", r"""
## C — The anti-hopping clutch in coast

On the coast side the slipper passes at most $T_{cc}$ = 15.4 Nm (crank-referred). Two consequences:

1. **The damper's coast load is capped.** Whatever the wheel does, the damper carries at most the slipper
   torque plus what accelerates the engine side, about $T_{cc}$ quasi-statically. That is 0.9° at the damper on
   the 37 Nm/deg side, and up to about twice that dynamically.
2. **If the engine drag exceeds the threshold, the engine falls away from the wheel.** With the clutch
   slipping on the coast side, Newton on the crank side gives

$$ \dot\omega_{crank} = -\frac{|T_{drag}| - T_{cc}}{J_C} . $$

With the model's estimated drag of −25 Nm (crank) that is −670 rad/s², about 640 rpm lost per 0.1 s. On the bike, the
engine-brake control (throttle opening during closed-throttle deceleration) usually keeps the drag close
to the threshold. **The real engine drag is therefore an important input** once a slipper is in the model.
"""),
("code", r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for lab, Tcc in [("slipper 15.4 Nm", Tc_c), ("no slipper", Tc_d)]:
    ch = dl.Chain()
    ch.inertia("engine", J_E, w0=8000/RPM); ch.inertia("basket", J_B, w0=8000/RPM); ch.ground("input", 8000/RPM)
    ch.damper("PD", "engine", "basket", k_d, Tf=Tf, c=c_pd, k_coast=k_c)
    ch.clutch("clutch", "basket", "input", Tc=Tc_d, Tc_coast=Tcc, k=v["k_disc"], c=0.8)
    ch.torque("engine", lambda t: 120.0 if t < 0.02 else max(-25.0, 120.0 - 145.0*(t - 0.02)/0.02), breaks=[0.02, 0.04])
    r = ch.simulate(0.25, dt=2e-5, x0={"clutch": 120.0 * J_B / J_C + 120 * 0}, phi0={"engine": 120.0 / k_d})
    ax[0].plot(r.t*1e3, r.rpm("engine") - 8000, label=lab)
    ax[1].plot(r.t*1e3, r.deg("PD") * N, label=lab)
    m_ = r.t > 0.04
    print(f"{lab:16s} damper twist after the tip-out: min {(r.deg('PD')[m_] * N).min():+.2f} deg, "
          f"end {(r.deg('PD') * N)[-1]:+.2f} deg (at the damper);  crank - wheel at the end {r.rpm('engine')[-1] - 8000:+.0f} rpm")
t = np.linspace(0.04, 0.25, 50)
ax[0].plot(t*1e3, -(25.0 - Tc_c) / J_C * (t - 0.04) * RPM, "k--", lw=0.8, label="hand: −(|T_drag| − T_cc)/J_C · t")
ax[0].set_ylabel("crank − wheel-synchronous speed [rpm]"); ax[0].legend(fontsize=8)
ax[1].set_ylabel("damper twist at the damper [deg]"); ax[1].legend(fontsize=8)
for a in ax: a.set_xlabel("time [ms]")
plt.suptitle("Tip-out at 8000 rpm: 120 Nm -> -25 Nm drag in 20 ms"); plt.tight_layout(); plt.show()
"""),
("md", r"""
In this tip-out, without the slipper the damper settles on the soft coast side at about −1.6° (at the damper):
the 25 Nm engine drag now goes through the 37 Nm/deg side. With the slipper it stays at −0.3°, because the
clutch opens at 15.4 Nm. The price is the **speed**: the engine falls away from the wheel, about 1400 rpm in
0.2 s, exactly as fast as the hand formula says.

## D — The upshift with both features

The partial model of notebook 4 with the new clutch (178 / 15.4 Nm) and the asymmetric damper, with and
without dog free play.
"""),
("code", r"""
q, GAP_REF = v["q_step"], 1 / (v["primary_ratio"] * v["ratios"][4])

def upshift(Tcc, kcoast, gap_out=0.0, t_ret=0.04, t_end=0.12):
    w_old = 16000 / RPM; w_new = w_old / q
    ch = dl.Chain()
    for n_, J in (("engine", J_E), ("basket", J_B), ("input", J_I)):
        ch.inertia(n_, J, w0=w_old)
    ch.ground("vehicle", w_new)
    ch.damper("PD", "engine", "basket", k_d, Tf=Tf, c=c_pd, k_coast=kcoast)
    ch.clutch("clutch", "basket", "input", Tc=Tc_d, Tc_coast=Tcc, k=v["k_disc"], c=0.8)
    ch.dog("dog", "input", "vehicle", v["k_dog"], c=0.1, gap=np.radians(gap_out) * GAP_REF)
    f = lambda t: -25.0 if t < t_ret else min(120.0, -25.0 + 145.0 * (t - t_ret) / 0.015)
    ch.torque("engine", f, breaks=[t_ret, t_ret + 0.015])
    return ch.simulate(t_end, dt=1e-5)

cases = [("symmetric clutch, damper 77/37", Tc_d, k_c), ("anti-hopping clutch, damper 77/37", Tc_c, k_c)]
fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
rows = []
for j, gap in enumerate([0.0, 10.0]):
    for (lab, Tcc, kk), col in zip(cases, ["C3", "C0"]):
        r = upshift(Tcc, kk, gap_out=gap)
        slip = r.rpm("basket") - r.rpm("input")
        ax[0, j].plot(r.t*1e3, slip, color=col, lw=0.8, label=lab)
        ax[1, j].plot(r.t*1e3, r.deg("PD") * N, color=col, label=lab)
        rows.append((gap, lab, (r.deg("PD") * N).max(), (r.deg("PD") * N).min(), slip.max(), slip.min()))
    ax[0, j].set_title(f"dog free play ±{gap:g}° (output shaft)")
    ax[1, j].axhline(5, color="k", ls="--", lw=0.6); ax[1, j].axhline(-5, color="k", ls="--", lw=0.6)
    ax[1, j].set_xlabel("time after the ignition cut [ms]")
ax[0, 0].set_ylabel("clutch slip: basket − input [rpm]"); ax[1, 0].set_ylabel("damper twist at the damper [deg]")
ax[0, 0].legend(fontsize=8); plt.tight_layout(); plt.show()
hand = np.degrees(((Tc_d * J_E - 25 * J_B) / J_C - Tf) * (1 + 0.55) / k_d) * N     # at the damper
print(f"hand rule of notebook 4 for the drive side at T_c = {Tc_d:.0f} Nm: {hand:.2f} deg")
for gap, lab, dmax, dmin, smax, smin in rows:
    print(f"play ±{gap:4.1f}°  {lab:36s} damper {dmax:+.2f} / {dmin:+.2f} deg   slip {smax:+5.0f} / {smin:+5.0f} rpm")
"""),
("md", r"""
- **Drive side:** hardly changed by the slipper. The peak follows notebook 4's clutch limit with 178 Nm: 4.8°
  at the damper without dog play, 5.8° with ±10° play, i.e. **at or beyond the 5° stop** (no stop in this
  model; hand upper bound 6.2°).
- **Coast side:** without the slipper, the soft 37 Nm/deg side swings to −5.8° (no dog play) and −7.2° with dog
  play, **beyond the stop on the coast side**: the dog rebounding onto its coast flank drives the crank side
  backwards through the soft side. **With the slipper the coast swing stays within −0.9°**: the clutch simply
  opens.
- **Slip:** with the slipper the crank falls *below* the input shaft during the remaining cut (negative slip,
  up to about −1200 rpm with dog play). The measured speed difference between crank and input shaft can
  therefore have both signs, and its size depends on how long the cut continues after the dog has engaged.

**What the asymmetry means for the design.** The soft coast side is only safe *because* the slipper caps the
coast torque. The pair belongs together: if the anti-hopping threshold rises, or the engine-brake torque
control changes, the coast side becomes a design case. The drive side is still governed by the clutch's
drive-side slip torque (notebook 4).

## Take-aways

1. A two-rate spring oscillates at the harmonic mean of the two frequencies and leans to the soft side by
   $\sqrt{k_d/k_c}$ = 1.44. Under steady drive only the drive rate matters.
2. A load step into the coast side twists about twice as far as into the drive side.
3. The anti-hopping clutch caps every coast torque at 15.4 Nm (crank-referred). It protects the soft coast
   side, and it lets the engine fall away from the wheel whenever engine drag exceeds the threshold.
4. In the upshift the slipper removes the coast-side swing and creates negative slip after synchronisation;
   the drive-side peak still follows the drive-side slip torque.

## Exercises

1. Raise the coast threshold to 60 Nm (clutch) = 29 Nm (crank) in D. When does the coast side reach the stop?
2. In C, set the engine drag to exactly the threshold. What happens to the speed and the damper?
3. Modal question: at which rpm does order 1.5 cross the coast-side damper mode (81 Hz in the full chain)? Is that inside the
   operating range, and when would the damper actually sit on the coast side there?
"""),
]
