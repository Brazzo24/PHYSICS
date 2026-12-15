"""Hand formulas the notebooks rely on, checked against drivelab simulations.  python -m pytest -q"""
import numpy as np
import drivelab as dl

J1, J2, K = 0.0133, 0.005, 4412.0


def jred(a, b):
    return a * b / (a + b)


def test_two_inertia_frequency():
    ch = dl.Chain()
    ch.inertia("a", J1); ch.inertia("b", J2)
    ch.spring("s", "a", "b", K)
    r = ch.simulate(0.05, phi0={"a": 0.01})
    d = r.delta("s")
    zc = r.t[1:][np.diff(np.sign(d)) != 0]
    f_sim = 1.0 / (2 * np.mean(np.diff(zc)))
    f_hand = np.sqrt(K / jred(J1, J2)) / (2 * np.pi)
    assert abs(f_sim / f_hand - 1) < 2e-3
    assert abs(r.energy["balance error"]).max() < 1e-3 * r.energy["stored"].max()


def test_torque_split():
    ch = dl.Chain()
    ch.inertia("a", J1); ch.inertia("b", J2)
    ch.spring("s", "a", "b", K, c=2.0)
    ch.torque("a", 100.0)
    r = ch.simulate(0.3)
    assert abs(r.tau("s")[-1] - 100.0 * J2 / (J1 + J2)) < 0.1


def test_step_dlf_two():
    ch = dl.Chain()
    ch.inertia("a", J1); ch.ground("g")
    ch.spring("s", "a", "g", K)
    ch.torque("a", 100.0)
    r = ch.simulate(0.03)
    assert abs(r.delta("s").max() / (2 * 100.0 / K) - 1) < 1e-3


def test_step_with_friction():
    T, Tf = 100.0, 30.0
    ch = dl.Chain()
    ch.inertia("a", J1); ch.ground("g")
    ch.damper("d", "a", "g", K, Tf=Tf, phi_presl=np.radians(0.005))
    ch.torque("a", T)
    r = ch.simulate(0.012)
    assert abs(r.delta("d").max() / (2 * (T - Tf) / K) - 1) < 0.01
    assert abs(r.energy["balance error"]).max() < 1e-3 * r.energy["dissipated"].max()


def test_clutch_sync_time_and_heat():
    dw, Tc = 100.0, 250.0
    ch = dl.Chain()
    ch.inertia("a", J1, w0=dw); ch.inertia("b", J2, w0=0.0)
    ch.clutch("c", "a", "b", Tc=Tc, k=1e6, c=5.0)     # c: the disc ringing after sync dies out
    r = ch.simulate(0.03)
    slip = r.w("a") - r.w("b")
    t_sync = r.t[np.argmax(slip < 0.5)]
    assert abs(t_sync / (jred(J1, J2) * dw / Tc) - 1) < 0.02
    heat = r.energy["dissipated c"][-1]                  # slip heat + damped ringing of the disc
    assert abs(heat / (0.5 * jred(J1, J2) * dw**2) - 1) < 0.005
    assert abs(r.energy["balance error"]).max() < 1e-3 * heat
