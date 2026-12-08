"""Frequency-domain analysis: eigenmodes, energy distribution, damping, FRF, Campbell."""
import numpy as np
from scipy import linalg


def normal_modes(dl):
    """Undamped modes. Returns f [Hz] (n,), Phi (n x n) mass-normalised (columns), rigid mode first."""
    M, K, _ = dl.matrices()
    lam, Phi = linalg.eigh(K, M)
    lam = np.clip(lam, 0.0, None)
    f = np.sqrt(lam) / (2 * np.pi)
    # sign convention: largest component positive
    for r in range(Phi.shape[1]):
        i = np.argmax(np.abs(Phi[:, r]))
        Phi[:, r] *= np.sign(Phi[i, r])
    return f, Phi


def energy_distribution(dl, Phi):
    """Per mode: kinetic-energy share per inertia, strain-energy share per element,
    dissipation share per damper (incl. node dampers as extra rows)."""
    B = dl.incidence()
    D = B @ Phi                                   # element twist per mode (m x n)
    ke = dl.J[:, None] * Phi**2
    se = dl.k[:, None] * D**2
    de = np.vstack([dl.c[:, None] * D**2, dl.c_node[:, None] * Phi**2])
    with np.errstate(invalid="ignore", divide="ignore"):
        ke /= ke.sum(0, keepdims=True)
        se /= se.sum(0, keepdims=True)
        de /= de.sum(0, keepdims=True)
    return ke, se, de


def modal_damping_estimate(dl, f, Phi):
    """zeta_r ~ phi_r^T C phi_r / (2 omega_r) (mass-normalised modes, off-diagonal coupling neglected)."""
    _, _, C = dl.matrices()
    w = 2 * np.pi * f
    cr = np.einsum("ir,ij,jr->r", Phi, C, Phi)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(w > 0, cr / (2 * w), np.nan)


def damped_modes(dl, Phi):
    """Complex eigenvalues of the state-space system, matched to the undamped modes by MAC.
    Returns fd [Hz] (damped natural freq), fn [Hz] (|lambda|/2pi), zeta, for each undamped mode."""
    M, K, C = dl.matrices()
    n = dl.n
    Minv = np.diag(1.0 / np.diag(M))
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ K, -Minv @ C]])
    lam, V = linalg.eig(A)
    X = V[:n, :]
    sel = np.where(np.imag(lam) > 1e-6)[0]
    out = np.full((n, 3), np.nan)
    used = set()
    for r in range(1, n):                          # skip rigid mode
        best, bv = None, -1
        for s in sel:
            if s in used:
                continue
            x = X[:, s]
            mac = np.abs(np.vdot(Phi[:, r], x))**2 / (np.vdot(Phi[:, r], Phi[:, r]).real * np.vdot(x, x).real)
            if mac > bv:
                best, bv = s, mac
        if best is not None and bv > 0.5:
            used.add(best)
            l = lam[best]
            out[r] = [abs(l.imag) / 2 / np.pi, abs(l) / 2 / np.pi, -l.real / abs(l)]
    return out[:, 0], out[:, 1], out[:, 2]


def excitation_vector(dl, exc_nodes):
    F = np.zeros(dl.n)
    F[np.asarray(exc_nodes) - 1] = 1.0 / len(exc_nodes)   # 1 Nm total, shared
    return F


def frf(dl, freqs, F):
    """Harmonic response to torque vector F (amplitude). Returns node angles (nf x n) and
    element torques (nf x m) as complex amplitudes [rad/Nm], [Nm/Nm]."""
    M, K, C = dl.matrices()
    B = dl.incidence()
    phi = np.empty((len(freqs), dl.n), complex)
    tq = np.empty((len(freqs), dl.m), complex)
    for i, fr in enumerate(freqs):
        w = 2 * np.pi * fr
        x = linalg.solve(K - w**2 * M + 1j * w * C, F)
        phi[i] = x
        tq[i] = (dl.k + 1j * w * dl.c) * (B @ x)
    return phi, tq


def frequency_grid(f_modes, fmin=0.5, fmax=2500.0, n=3000):
    """Log grid refined around the natural frequencies (for clean resonance peaks)."""
    g = list(np.geomspace(fmin, fmax, n))
    for fr in f_modes:
        if fmin < fr < fmax:
            g += list(fr * np.linspace(0.9, 1.1, 201))
    return np.unique(g)


def campbell_crossings(f, orders, rpm_max):
    """rpm at which order k hits mode r:  rpm = 60 f / k (only < rpm_max)."""
    rows = []
    for r, fr in enumerate(f):
        if r == 0:
            continue
        for k in orders:
            rpm = 60 * fr / k
            if rpm <= rpm_max:
                rows.append((r, fr, k, rpm))
    return rows
