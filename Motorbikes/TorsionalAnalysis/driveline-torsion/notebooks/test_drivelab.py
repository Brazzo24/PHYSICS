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


def test_bilinear_frequency():
    kc = 0.48 * K
    ch = dl.Chain()
    ch.inertia("a", J1); ch.inertia("b", J2)
    ch.damper("s", "a", "b", K, k_coast=kc)
    r = ch.simulate(0.05, phi0={"a": 0.01})
    d = r.delta("s")
    up = r.t[1:][(d[:-1] < 0) & (d[1:] >= 0)]
    f_sim = 1.0 / np.mean(np.diff(up))
    f1, f2 = np.sqrt(K / jred(J1, J2)) / (2 * np.pi), np.sqrt(kc / jred(J1, J2)) / (2 * np.pi)
    assert abs(f_sim / (2 * f1 * f2 / (f1 + f2)) - 1) < 3e-3
    assert abs(d.min() / d.max() + np.sqrt(K / kc)) < 1e-2      # coast swing larger by sqrt(k/k_coast)


def test_slipper_coast_capacity():
    ch = dl.Chain()
    ch.inertia("a", J1, w0=0.0); ch.ground("g", 0.0)
    ch.clutch("c", "a", "g", Tc=200.0, Tc_coast=15.0, k=1e6)
    ch.torque("a", -40.0)
    r = ch.simulate(0.05)
    assert abs(r.tau("c")[-1] + 15.0) < 0.2
    assert abs((r.w("a")[-1] - r.w("a")[len(r.t) // 2]) / (r.t[-1] - r.t[len(r.t) // 2]) / (-25.0 / J1) - 1) < 0.02
