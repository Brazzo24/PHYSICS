NAME = "02_primary_damper_spring_and_friction"

CELLS = [
("md", r"""
# 02 — The primary damper: spring and friction disc

The primary damper is a spring $k$ with a preloaded friction disc in parallel. The disc slides at a torque
$T_f$; below that it sticks. That one nonlinearity gives the damper two personalities:

- under **large** motions friction removes a fixed amount of energy per swing, which is very effective;
- under **small** motions it does not move at all, so the damper **locks** and stops isolating.

| section | question | hand tool |
|---|---|---|
| A | What does the friction disc look like on a test rig? | hysteresis loop, energy per cycle $4T_f\varphi_a$ |
| B | How far does a torque step twist the damper? | work–energy including friction work |
| C | How fast does an oscillation die out? | Coulomb decay: a fixed loss per cycle, then the damper sticks |
| D | Why does friction worsen isolation at high rpm? | lock-up threshold, transmissibility |
| E | Can I use a damping ratio for it? | equivalent viscous damping (amplitude dependent) |

Same numbers as the full model: 77 Nm/deg and 30 Nm **at the damper**, which are 1016 Nm/rad and 14.4 Nm
**referred to the crank** (notebook 1, units). Angles here are crank-referred unless marked "at the damper"
(× 0.48). Time ~30 min.
"""),
("code", r"""
import numpy as np
import matplotlib.pyplot as plt
import drivelab as dl
dl.style()

v = dl.values_from_full_model()
J_E, J_D = v["J_E"], v["J_B"] + v["J_I"] + v["J_O"]
k, Tf = v["k_PD"], v["T_fric"]
J_red = J_E * J_D / (J_E + J_D)
f_n = np.sqrt(k / J_red) / (2 * np.pi)
print(f"k = {k:.0f} Nm/rad, T_f = {Tf:.0f} Nm, damper mode {f_n:.0f} Hz;  T_f/k = {np.degrees(Tf/k):.2f} deg")
"""),
("md", r"""
## A — The damper on a test rig: the hysteresis loop

Twist the damper sinusoidally, $\delta = \varphi_a\sin\omega t$, and record the torque. While it slides, the
friction disc adds $\pm T_f$ to the spring torque $k\delta$. At each reversal the disc first sticks: the
torque changes by $2T_f$ before it slides again. The loop is a parallelogram with area, i.e. energy per cycle,

$$ W_{cycle} = 4\,T_f\,\varphi_a . $$

In the model the disc is not perfectly rigid while it sticks: it has a pre-sliding twist of 0.05° at the damper,
0.10° at the crank (`phi_presl`). That gives the steep flanks of the loop and keeps the equations smooth.
"""),
("code", r"""
fr = 50.0
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for amp_deg in [0.25, 1.0, 2.0]:
    a = np.radians(amp_deg)
    ch = dl.Chain()
    ch.ground("rig", lambda t, a=a: a * 2*np.pi*fr * np.cos(2*np.pi*fr*t)); ch.ground("fixed", 0.0)
    ch.damper("PD", "rig", "fixed", k, Tf=Tf)
    r = ch.simulate(2 / fr, dt=1e-5)
    m = r.t >= 1 / fr
    ax[0].plot(r.deg("PD")[m], r.tau("PD")[m], label=f"±{amp_deg:g}°")
    W = r.energy["dissipated PD"]
    W_cycle = W[-1] - W[np.argmax(m)]
    ax[1].bar(f"±{amp_deg:g}°", W_cycle, color="C0"); ax[1].plot(f"±{amp_deg:g}°", 4 * Tf * a, "k_", ms=30)
ax[0].set_xlabel("twist [deg]"); ax[0].set_ylabel("damper torque [Nm]"); ax[0].legend(); ax[0].set_title("hysteresis loops")
ax[1].set_ylabel("energy per cycle [J]"); ax[1].set_title("simulated (bars) vs 4·T_f·φ_a (black)")
plt.tight_layout(); plt.show()
"""),
("md", r"""
The energy per cycle grows only **linearly** with amplitude (viscous damping grows with the square).
Relative to the spring energy $\tfrac12 k\varphi_a^2$, friction is therefore strong for small motions and weak
for large ones. Sections C–E follow from this.

## B — A torque step with friction: energy still works

Take the two-inertia damper of notebook 1 and apply a sudden torque. The quasi-static share is
$T_{qs} = T\,J_D/(J_E+J_D)$. Up to the first peak the disc slides in one direction, so its work is simply
$T_f\,\delta$, and the work–energy balance at the peak (relative velocity zero) gives

$$ T_{qs}\,\delta_{max} = \tfrac12 k\,\delta_{max}^2 + T_f\,\delta_{max}
\;\Rightarrow\; \delta_{max} = \frac{2\,(T_{qs} - T_f)}{k}. $$

**Friction subtracts directly from the torque**, and the twist is twice what is left. If $T_{qs} < T_f$
the damper does not move at all.
"""),
("code", r"""
T = 200.0
T_qs = T * J_D / (J_E + J_D)
rows = []
for tf in [0.0, 15.0, 30.0, 45.0]:
    ch = dl.Chain()
    ch.inertia("E", J_E); ch.inertia("D", J_D)
    ch.damper("PD", "E", "D", k, Tf=tf)
    ch.torque("E", T)
    r = ch.simulate(0.012, dt=5e-6)
    hand = np.degrees(2 * max(0, T_qs - tf) / k)
    rows.append((tf, r.deg("PD").max(), hand))
    plt.plot(r.t * 1e3, r.deg("PD"), label=f"T_f = {tf:g} Nm")
plt.xlabel("time [ms]"); plt.ylabel("damper twist [deg]"); plt.legend()
plt.title(f"Torque step {T:g} Nm on the engine side, chain free (T_qs = {T_qs:.1f} Nm)"); plt.show()
for tf, s, h in rows:
    print(f"T_f = {tf:4.0f} Nm   peak twist sim {s:.3f} deg   hand 2(T_qs - T_f)/k = {h:.3f} deg")
"""),
("md", r"""
The hand formula is exact for an ideal disc. The small excess at large $T_f$ (1.32° against 1.18° at 45 Nm)
comes from the disc's pre-sliding twist of 0.10° (crank) in the model: the disc reaches its full torque only after that
twist, so it matters when the net twist is only a few tenths of a degree.

Notice also **where the curves settle**: not at $T_{qs}/k$ but anywhere within $\pm T_f/k$ of it. Friction
leaves the damper stuck at an offset. On the bike the next disturbance shakes it loose; on paper, remember
that **the twist after a transient is not unique** with a friction damper.

## C — How fast does an oscillation die out?

Release the damper from an initial twist $\delta_0$ (no external torque). Each half swing, friction removes
$T_f\cdot$(distance travelled), so the amplitude drops by the **same amount** every half cycle:

$$ \Delta\delta_{half} = \frac{2T_f}{k}, \qquad \Delta\delta_{cycle} = \frac{4T_f}{k}
= 4\cdot 0.81° = 3.25°\ \text{(crank; 1.56° at the damper)}. $$

The decay is a straight line (viscous damping decays exponentially). The motion stops for good as soon as the
spring can no longer overcome the disc: $|\delta| < T_f/k$ = 0.81° (0.39° at the damper).
"""),
("code", r"""
d0 = np.radians(10.0)          # crank degrees (4.8 deg at the damper)
ch = dl.Chain()
ch.inertia("E", J_E); ch.inertia("D", J_D)
ch.damper("PD", "E", "D", k, Tf=Tf)
r = ch.simulate(0.05, dt=5e-6, phi0={"E": d0})
c_eq = 1.4    # viscous damper with roughly the same decay at large amplitude, for comparison
ch2 = dl.Chain()
ch2.inertia("E", J_E); ch2.inertia("D", J_D)
ch2.spring("PD", "E", "D", k, c=c_eq)
r2 = ch2.simulate(0.05, dt=5e-6, phi0={"E": d0})
plt.plot(r.t*1e3, r.deg("PD"), label="friction disc (30 Nm at the damper)")
plt.plot(r2.t*1e3, r2.deg("PD"), label=f"viscous c = {c_eq} Nms/rad", alpha=0.7)
env = np.degrees(d0) - np.degrees(4*Tf/k) * r.t * f_n
plt.plot(r.t*1e3, np.maximum(env, np.degrees(Tf/k)), "k--", lw=0.8, label="hand: −4T_f/k per cycle")
plt.axhspan(-np.degrees(Tf/k), np.degrees(Tf/k), color="0.85", label="sticking band ±T_f/k")
plt.xlabel("time [ms]"); plt.ylabel("twist [deg, crank]"); plt.legend(); plt.title("Free decay from 10° (crank) = 4.8° at the damper"); plt.show()
"""),
("md", r"""
Friction stops a 10° swing (crank) within about three cycles, but the last fraction of a degree never decays: it
freezes. Viscous damping never quite stops, but it keeps working at small amplitudes.

## D — Why friction worsens isolation at high rpm

Now the steady-state picture. The engine side carries an order ripple $A\sin\omega t$. The damper is meant to
isolate it: above the damper resonance, a soft spring passes on only a small part of the ripple.

**Locked damper.** While the disc sticks, engine side and basket move as one rigid body. The damper then
carries the ripple share needed to accelerate what is behind it (notebook 1, rule 1):
$A\,J_D/(J_E+J_D)$ = 28 % of $A$. The disc only slides if that exceeds $T_f$:

$$ A_{lock} = T_f\,\frac{J_E+J_D}{J_D} \approx 3.6\,T_f \approx 52\ \mathrm{Nm}\ \text{(for 14.4 Nm crank-referred = 30 Nm at the damper)}. $$

**Free spring, no friction.** At frequency ratio $r = f/f_n > 1$ the share drops to
$\dfrac{J_D}{J_E+J_D}\cdot\dfrac{1}{r^2-1}$.

So **below $A_{lock}$ the friction disc short-circuits the spring**. That is the high-rpm effect from the
damper study: a stronger friction disc means more chain ripple at higher rpm.

The simulation below uses order 2 at 5000 rpm (167 Hz, $r$ ≈ 2). Behind the basket sits the rear-wheel
damper RWD1 (773 Nm/rad) to the vehicle; its mode (62 Hz) is far below 333 Hz, so it is left out here. Only the
ripple matters for the disc, so there is no mean torque. For this
section the disc gets a 10× smaller pre-sliding twist, so that "stuck" really means rigid (see the note after
the figure).
"""),
("code", r"""
f = 2 * 5000 / 60
r_f = f / f_n
amps = [10, 30, 60, 100, 150, 250, 400]
res = {}
for tf in [0.0, Tf / 2, Tf, 2 * Tf]:        # crank-referred (0, 15, 30, 60 Nm at the damper)
    out = []
    for A in amps:
        ch = dl.Chain()
        ch.inertia("E", J_E); ch.inertia("D", J_D)
        ch.damper("PD", "E", "D", k, Tf=tf, c=v["c_PD"], phi_presl=np.radians(0.005))
        ch.torque("E", lambda t, A=A: A * np.sin(2*np.pi*f*t))
        rr = ch.simulate(0.15, dt=2e-5)
        m = rr.t > 0.10
        tq = rr.tau("PD")[m]
        out.append(0.5 * (tq.max() - tq.min()) / A)
    res[tf] = out
for tf, out in res.items():
    plt.semilogx(amps, out, "o-", label=f"T_f = {tf:.1f} Nm crank ({tf / v['n_PD']:.0f} Nm at the damper)")
share = J_D / (J_E + J_D)
plt.axhline(share, color="k", ls="--", lw=0.8); plt.text(400, share + 0.004, "locked (rigid): J_D/(J_E+J_D)", fontsize=8, ha="right")
plt.axhline(share / (r_f**2 - 1), color="k", ls=":", lw=0.8); plt.text(400, share/(r_f**2-1) - 0.012, "free spring, no friction (hand)", fontsize=8, ha="right")
for tf in [Tf / 2, Tf, 2 * Tf]:
    plt.axvline(tf / share, color="0.7", lw=0.6)
plt.xlabel("engine ripple amplitude A at order 2 [Nm]"); plt.ylabel("damper torque amplitude / A")
plt.title(f"Isolation at {f:.0f} Hz (r = {r_f:.2f}); thin lines: A_lock = T_f (J_E+J_D)/J_D"); plt.legend(); plt.show()
"""),
("md", r"""
Below $A_{lock}$ the damper behaves like a rigid coupling; well above it, it approaches the frictionless
spring.

**A note on "stuck".** A real disc is not infinitely stiff while it sticks. In the full model its stick
stiffness is $T_f/\varphi_{presl}$ = 14.4 Nm / 0.10° ≈ 7900 Nm/rad (crank), eight times the spring. A locked
damper then has its own "locked mode" at $\frac{1}{2\pi}\sqrt{(k + T_f/\varphi_{presl})/J_{red}}$ ≈ 250 Hz. If an
engine order sits near that mode, the locked damper can even *amplify*. That is one more reason to know the
real stick stiffness of the disc pack. In between it is a mix. Wherever the ripple share reaching the damper stays below the disc torque, the 30 Nm
disc keeps the damper locked. **The friction torque, not the spring rate, decides
isolation at small amplitudes.** A smaller preload, or a disc that only engages after a small free angle,
avoids this.

## E — Can I use a damping ratio? Only per amplitude

Matching the energy per cycle of A to a viscous damper, $\pi c_{eq}\,\omega\,\varphi_a^2 = 4T_f\varphi_a$,
gives

$$ c_{eq} = \frac{4T_f}{\pi\,\omega\,\varphi_a}, \qquad
\zeta_{eq} = \frac{c_{eq}}{2\sqrt{k J_{red}}} = \frac{2 T_f}{\pi\,k\,\varphi_a}\quad(\omega = \omega_n). $$

The damping ratio of a friction damper is **inversely proportional to the amplitude**. A ζ for the friction
disc makes sense only with an amplitude next to it. The modal analysis of the full model uses only the
viscous part, which is right for small amplitudes *while the disc is sliding*, not when it is locked.
"""),
("code", r"""
for a_deg in [0.25, 0.5, 1.0, 2.0, 4.0]:
    z = 2 * Tf / (np.pi * k * np.radians(a_deg))
    print(f"amplitude {a_deg:4.2f} deg   zeta_eq = {z:5.2f}" + ("   (> 1: does not oscillate, it sticks)" if z > 1 else ""))
print(f"viscous part of the damper in the model: zeta = {v['c_PD'] / (2*np.sqrt(k*J_red)):.2f}")
"""),
("md", r"""
## Take-aways

1. A friction disc removes $4T_f\varphi_a$ per cycle. That is powerful for large swings and nothing at all
   below $T_f/k$ (0.81° crank = 0.39° at the damper), where the damper sticks.
2. **Step twist with friction: $\delta_{max} = 2(T_{qs}-T_f)/k$.** Energy still works, as long as the
   friction work is included.
3. After a transient the damper may stay anywhere within $\pm T_f/k$ of the equilibrium.
4. **Lock-up:** a ripple whose damper share is below $T_f$ does not move the disc, and the damper isolates
   nothing. With these inertias that happens below $A \approx 3.6\,T_f$.
5. A friction damping ratio only means something together with an amplitude: $\zeta_{eq} \propto T_f/(k\varphi_a)$.

## Exercises

1. In B, make the step a 20 ms ramp (as in the tip-in). Does $2(T_{qs}-T_f)/k$ still hold? Which part of
   notebook 1 tells you the new answer?
2. In D, change the frequency to order 2 at 2500 rpm (83 Hz, at resonance). What does friction do now:
   does it help or hurt?
3. Model a disc with a free angle: replace it by a lash element in series with the friction. (Hint: two
   elements and an extra small inertia in `drivelab`.) Where does the lock-up go?
"""),
]
