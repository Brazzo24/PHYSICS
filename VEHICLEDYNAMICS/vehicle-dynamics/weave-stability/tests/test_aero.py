"""Tests for weave.aero (run: python tests/test_aero.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dataclasses import replace
import numpy as np
from weave import from_legacy, linearize, Body, inertia_tensor
from weave.aero import (AeroModel, AeroElement, linearize_aero, aero_generalized_forces, RHO)
from weave.params import G

BIKE = from_legacy()
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "winglet_aero_map_box.csv")


def test_no_aero_reproduces_base():
    lb0, lb = linearize(BIKE), linearize_aero(BIKE, AeroModel([]))
    for u in (10.0, 40.0, 80.0):
        e0 = np.sort_complex(lb0.eigenvalues(u)); e = np.sort_complex(lb.eigenvalues(u))
        assert np.abs(e - e0).max() < 1e-9


def test_world_fixed_downforce_equals_point_weight():
    """A down-force fixed to the WORLD vertical is conservative and must add exactly the
    gravity stiffness of a point mass m = L/g at the CoP (no inertia)."""
    pos, u, ClA = (1.1, 0.0, 0.35), 50.0, 0.08
    L = 0.5 * RHO * ClA * u * u
    aero = AeroModel([AeroElement("w", pos, ClA=ClA)], drive_balance=False, load_transfer=False)
    _, Jq, _ = aero_generalized_forces(BIKE, aero, u, world_fixed_down=True)
    m = L / G
    heavy = replace(BIKE, bodies=list(BIKE.bodies) + [Body("pt", m, pos, inertia_tensor(0, 0, 0))])
    dK = linearize(heavy).MCK(0.0)[2] - linearize(BIKE).MCK(0.0)[2]
    assert np.allclose(-Jq, dK, atol=1e-8 * np.abs(dK).max() + 1e-12), (-Jq, dK)


def test_follower_differs_from_world_fixed():
    """Body-fixed (rotating) down-force must NOT act like weight in roll."""
    aero = AeroModel([AeroElement("w", (1.2, 0, 0.4), ClA=0.1)], drive_balance=False, load_transfer=False)
    _, Jb, _ = aero_generalized_forces(BIKE, aero, 60.0)
    _, Jw, _ = aero_generalized_forces(BIKE, aero, 60.0, world_fixed_down=True)
    assert abs(Jb[2, 2] - Jw[2, 2]) > 1.0          # roll stiffness differs


def test_invariance_and_equilibrium_with_full_aero():
    aero = AeroModel.motogp_like(BIKE, body_CyA=0.6)
    lb = linearize_aero(BIKE, aero)
    for u in (20.0, 60.0, 95.0):
        _, _, closure = lb.state_space(u)
        assert closure < 1e-7, closure
        assert np.abs(lb.residual_force(u)).max() < 1e-9


def test_speed_scaling():
    """Aero stiffness ~ u^2 and damping ~ u (no other speed dependence)."""
    aero = AeroModel.motogp_like(BIKE, body_CyA=0.6)
    _, J1, D1 = aero_generalized_forces(BIKE, aero, 30.0)
    _, J2, D2 = aero_generalized_forces(BIKE, aero, 60.0)
    assert np.allclose(J2, 4 * J1, rtol=1e-9, atol=1e-9) and np.allclose(D2, 2 * D1, rtol=1e-9, atol=1e-9)


def test_wheel_loads_balance():
    aero = AeroModel.motogp_like(BIKE)
    u = 80.0
    Ff, Fr = aero.wheel_loads(BIKE, u)
    L = 0.5 * RHO * u * u * sum(e.ClA for e in aero.elements)
    assert abs(Ff + Fr - (BIKE.total_mass() * G + L)) < 1e-6


def test_map_element():
    el = AeroModel.winglets_from_map(DATA, BIKE)
    assert 0.02 < el.ClA < 0.025 and 0.001 < el.CdA < 0.003


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("ok", k)
    print(f"{n} aero tests passed")
