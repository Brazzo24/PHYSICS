"""Aerodynamics in the weave / wobble / capsize model.

Effects are switched on one at a time so each mechanism can be seen on its own:
  drag+drive      body drag at a high CoP balanced by rear drive force (follower-type
                  terms of both, plus the lateral component of drag with sideslip)
  load transfer   steady wheel loads change with speed -> tyres re-linearised
  winglets        body-fixed (rolling) down-force at the front of the fairing
  side force      body side-force derivative CyA (UNKNOWN for this bike - swept)
All aero numbers are representative estimates (notebooks 01/02), not measured data."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from weave import *
from weave import plots
from weave.aero import AeroModel, linearize_aero

FIG = os.path.join(HERE, "..", "figures"); os.makedirs(FIG, exist_ok=True)
DATA = os.path.join(HERE, "..", "data", "winglet_aero_map_box.csv")
bike = from_legacy()
KMH = 3.6

def cfg(winglet_ClA=0.0, CyA=0.0, lt=True, drive=True, body_CdA=0.30, **kw):
    return AeroModel.motogp_like(bike, winglet_ClA=winglet_ClA, body_CyA=CyA, body_CdA=body_CdA,
                                 load_transfer=lt, drive_balance=drive, **kw)

variants = {
    "no aero (baseline)":            None,
    "drag + drive only":             cfg(lt=False),
    "drag + drive + load transfer":  cfg(),
    "+ front winglets ClA 0.07":     cfg(winglet_ClA=0.07),
    "+ winglets, no load transfer":  cfg(winglet_ClA=0.07, lt=False),
    "+ side force CyA 0.6":          cfg(winglet_ClA=0.07, CyA=0.6),
    "winglets only (no drag)":       cfg(winglet_ClA=0.07, body_CdA=0.0),
}
lbs = {k: (linearize(bike) if a is None else linearize_aero(bike, a)) for k, a in variants.items()}

# ---- 1. table: isolated effects -------------------------------------------
print("Wheel loads (front/rear, N), full aero with winglets:")
a = variants["+ front winglets ClA 0.07"]
for u in (0, 150, 250, 330):
    f, r = a.wheel_loads(bike, u / KMH); print(f"  {u:3d} km/h: {f:6.0f} / {r:6.0f}")
print()
hdr = f"{'variant':32s}" + "".join(f" | {s:>3d} km/h: weave ζ  wobble ζ  capsize" for s in (150, 250, 330))
print(hdr); print("-" * len(hdr))
rows = {}
for k, lb in lbs.items():
    line = f"{k:32s}"
    for s in (150, 250, 330):
        m = modes_at(lb, s / KMH)
        rows[(k, s)] = m
        line += f" |          {m['weave'].damping:7.4f}  {m['wobble'].damping:8.4f}  {m['capsize'].growth:+7.3f}"
    print(line)

# ---- 2. modes vs speed ----------------------------------------------------
speeds = np.linspace(8.0, 95.0, 88)
show = ["no aero (baseline)", "drag + drive + load transfer", "+ front winglets ClA 0.07", "+ side force CyA 0.6"]
sweeps = {k: speed_sweep(lbs[k], speeds) for k in show}
plots.modes_vs_speed(sweeps, os.path.join(FIG, "06_aero_modes_vs_speed.png"),
                     "Aerodynamics in the weave model (legacy sportbike, MotoGP-like aero package)")

# ---- 3. sensitivities at 250 and 330 km/h ------------------------------------
def zetas(aero, s):
    m = modes_at(linearize_aero(bike, aero), s / KMH)
    return m["weave"].damping, m["wobble"].damping

sens = {
    "winglet down-force area ClA [m²]": (np.linspace(0, 0.15, 7), lambda x: cfg(winglet_ClA=x)),
    "drag CoP height above ground [m]": (np.linspace(0.45, 0.95, 6), lambda x: cfg(winglet_ClA=0.07, cop_height=x)),
    "body side-force derivative CyA [m²/rad]": (np.linspace(0, 1.2, 7), lambda x: cfg(winglet_ClA=0.07, CyA=x)),
    "side-force CoP x from rear axle [m] (CyA 0.6)": (np.linspace(0.3, 1.2, 7), lambda x: cfg(winglet_ClA=0.07, CyA=0.6, cop_x=x)),
}
plots.style()
fig, axs = plt.subplots(2, 4, figsize=(15, 6.4), sharex="col")
for c, (lab, (xs, mk)) in enumerate(sens.items()):
    for i, s in enumerate((250, 330)):
        z = np.array([zetas(mk(x), s) for x in xs])
        for r, mode in enumerate(("weave", "wobble")):
            axs[r, c].plot(xs, z[:, r], color=plots.SERIES[i], ls=plots.DASHES[i], marker="o", ms=4,
                           label=f"{s} km/h")
            axs[r, c].set_title(f"{mode} damping ratio")
    axs[1, c].set_xlabel(lab)
    print(f"sensitivity {lab}: done")
axs[0, 0].legend()
fig.suptitle("Aero sensitivities (other parameters at the '+ front winglets' defaults)", x=0.01, ha="left",
             fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "06_aero_sensitivity.png")); plt.close(fig)

# ---- 4. the VLM-map winglet pair (notebook 02) -------------------------------
el = AeroModel.winglets_from_map(DATA, bike)
a_map = AeroModel([cfg().elements[0], el])
m = modes_at(linearize_aero(bike, a_map), 250 / KMH)
print(f"\nVLM-map winglet pair (ClA {el.ClA:.4f}, CdA {el.CdA:.4f}) @250 km/h: "
      f"weave ζ {m['weave'].damping:.4f}, wobble ζ {m['wobble'].damping:.4f}")
print("figures -> figures/06_aero_modes_vs_speed.png, figures/06_aero_sensitivity.png")
