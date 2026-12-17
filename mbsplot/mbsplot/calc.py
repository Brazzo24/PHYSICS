"""Statistics, spectra and calculated channels. Works on plain arrays; safe for variable-step output."""
from __future__ import annotations

import ast

import numpy as np

# ----------------------------------------------------------------------------- sampling helpers


def is_rising(x) -> bool:
    return len(x) > 1 and bool((np.diff(x) >= 0).all()) and x[-1] > x[0]


def is_uniform(x, tol=0.05) -> bool:
    d = np.diff(x)
    return len(d) > 0 and d.min() > 0 and (d.max() - d.min()) <= tol * d.mean()


def _clean(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def _unique(x, y):
    """Drop repeated x values (solver events write the same time twice); the last one wins."""
    keep = np.append(np.diff(x) > 0, True)
    return x[keep], y[keep]


def _need_rising(x):
    if not is_rising(x):
        raise ValueError("this needs an x channel that increases steadily (e.g. time)")


def resample(x, y):
    """Uniform grid for filters and FFT. Returned unchanged if already uniform."""
    x, y = _clean(x, y)
    _need_rising(x)
    x, y = _unique(x, y)
    if len(x) < 8:
        raise ValueError("too few samples")
    if is_uniform(x, 0.001):
        return x, y
    n = int(np.clip((x[-1] - x[0]) / np.median(np.diff(x)) + 1, len(x), 4 * len(x)))
    xu = np.linspace(x[0], x[-1], n)
    return xu, np.interp(xu, x, y)


def freq_axis(x_unit: str) -> tuple[float, str]:
    """(factor, unit) that turns cycles per x-unit into Hz, or into orders for an angle axis."""
    return {"s": (1.0, "Hz"), "ms": (1e3, "Hz"), "us": (1e6, "Hz"), "µs": (1e6, "Hz"),
            "deg": (360.0, "order"), "°": (360.0, "order"), "rad": (2 * np.pi, "order"),
            }.get(x_unit, (1.0, f"1/{x_unit}" if x_unit else "1/sample"))


# ----------------------------------------------------------------------------- statistics
STAT_KEYS = ["mean", "rms", "rms_ac", "min", "max", "pp", "integral"]


def window(x, y, rng=None):
    """Cut to rng; for rising x the values at both edges are interpolated."""
    x, y = _clean(x, y)
    if rng is None:
        return x, y
    lo, hi = min(rng), max(rng)
    m = (x >= lo) & (x <= hi)
    if not is_rising(x) or is_uniform(x):
        return x[m], y[m]
    xs, ys = x[m], y[m]
    if x[0] < lo < x[-1] and (not len(xs) or xs[0] > lo):
        xs, ys = np.r_[lo, xs], np.r_[np.interp(lo, x, y), ys]
    if x[0] < hi < x[-1] and (not len(xs) or xs[-1] < hi):
        xs, ys = np.r_[xs, hi], np.r_[ys, np.interp(hi, x, y)]
    return xs, ys


def stats(x, y, rng=None) -> dict:
    """mean, rms, rms_ac (= standard deviation), min, max, pp, integral, n, basis.

    Uniform sampling: plain sample statistics, same as pandas (std with ddof=0).
    Variable step:    integrals over x, so that densely stepped phases do not dominate.
    Non-rising x:     plain sample statistics, integral = nan.
    """
    x, y = window(x, y, rng)
    if len(y) == 0:
        return {**{k: np.nan for k in STAT_KEYS}, "n": 0, "basis": "no data"}
    rising = is_rising(x)
    dx = np.diff(x)
    if rising and not is_uniform(x):
        T = x[-1] - x[0]
        a, b = y[:-1], y[1:]
        mean = float(np.sum((a + b) / 2 * dx) / T)
        ac = float(np.sum(((a - mean) ** 2 + (a - mean) * (b - mean) + (b - mean) ** 2) / 3 * dx) / T)
        basis = "x-weighted"
    else:
        mean, ac, basis = float(y.mean()), float(y.var()), "samples"
    integral = float(np.sum((y[:-1] + y[1:]) / 2 * dx)) if rising else np.nan
    return dict(mean=mean, rms=float(np.sqrt(mean ** 2 + ac)), rms_ac=float(np.sqrt(ac)), min=float(y.min()),
                max=float(y.max()), pp=float(y.max() - y.min()), integral=integral, n=len(y), basis=basis)


def value_at(x, y, x0) -> float:
    x, y = _clean(x, y)
    if not len(x):
        return np.nan
    if is_rising(x):
        return float(np.interp(x0, x, y, left=np.nan, right=np.nan))
    return float(y[np.argmin(np.abs(x - x0))])


def spectrum(x, y, rng=None, x_unit="s"):
    """Single-sided amplitude spectrum (peak amplitude, Hann window, mean removed). Returns f, amp, f_unit."""
    xu, yu = resample(*window(x, y, rng))
    n = len(yu)
    w = np.hanning(n + 1)[:-1]
    amp = np.abs(np.fft.rfft((yu - yu.mean()) * w)) * 2 / w.sum()
    fac, unit = freq_axis(x_unit)
    return np.fft.rfftfreq(n, (xu[-1] - xu[0]) / (n - 1)) * fac, amp, unit


# ----------------------------------------------------------------------------- calculated channels
def derivative(x, y):
    x0 = np.asarray(x, float)
    xc, yc = _clean(x, y)
    _need_rising(xc)
    xc, yc = _unique(xc, yc)
    return np.interp(x0, xc, np.gradient(yc, xc))


def cumulative(x, y):
    xc, yc = _clean(x, y)
    _need_rising(xc)
    c = np.r_[0.0, np.cumsum((yc[:-1] + yc[1:]) / 2 * np.diff(xc))]
    return np.interp(np.asarray(x, float), xc, c)


def butter(x, y, fc, kind, x_unit="s", order=4):
    """Zero-phase Butterworth (forward and backward); -6 dB at fc. fc in Hz, or orders for an angle axis."""
    from scipy.signal import butter as design, sosfiltfilt
    xu, yu = resample(x, y)
    fs = (len(xu) - 1) / (xu[-1] - xu[0]) * freq_axis(x_unit)[0]
    if not 0 < fc < fs / 2:
        raise ValueError(f"cut-off must be between 0 and {fs / 2:.4g} {freq_axis(x_unit)[1]} (half the sampling rate)")
    sos = design(order, fc, kind, fs=fs, output="sos")
    return np.interp(np.asarray(x, float), xu, sosfiltfilt(sos, yu, padlen=min(len(yu) - 1, int(3 * fs / fc) + 30)))


def moving_mean(x, y, width):
    """Centred moving average over `width` (in x units); the window is shortened at both ends."""
    if width <= 0:
        raise ValueError("width must be positive")
    xc, yc = _clean(x, y)
    _need_rising(xc)
    c = np.r_[0.0, np.cumsum((yc[:-1] + yc[1:]) / 2 * np.diff(xc))]
    x0 = np.asarray(x, float)
    lo, hi = np.clip(x0 - width / 2, xc[0], xc[-1]), np.clip(x0 + width / 2, xc[0], xc[-1])
    return (np.interp(hi, xc, c) - np.interp(lo, xc, c)) / (hi - lo)


CONVERSIONS = {
    "rad/s": [("rpm", 30 / np.pi), ("deg/s", 180 / np.pi)], "rpm": [("rad/s", np.pi / 30), ("Hz", 1 / 60)],
    "rad": [("deg", 180 / np.pi)], "deg": [("rad", np.pi / 180)],
    "ms": [("s", 1e-3)], "s": [("ms", 1e3)], "µs": [("ms", 1e-3)], "us": [("ms", 1e-3)],
    "MPa": [("bar", 10.0), ("Pa", 1e6)], "bar": [("MPa", 0.1), ("Pa", 1e5)], "Pa": [("bar", 1e-5), ("MPa", 1e-6)],
    "m": [("mm", 1e3)], "mm": [("m", 1e-3), ("µm", 1e3)], "µm": [("mm", 1e-3)],
    "N": [("kN", 1e-3)], "kN": [("N", 1e3)], "m/s": [("km/h", 3.6)], "km/h": [("m/s", 1 / 3.6)],
    "W": [("kW", 1e-3)], "kW": [("W", 1e3)], "N.m": [("kN.m", 1e-3)],
}

_FUNCS = {n: getattr(np, n) for n in
          "sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh exp log log10 sqrt sign maximum minimum "
          "where clip unwrap deg2rad rad2deg floor hypot".split()}
_FUNCS.update(abs=np.abs, min=np.nanmin, max=np.nanmax, mean=np.nanmean)
_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Constant,
          ast.operator, ast.unaryop, ast.cmpop)


def evaluate(expr: str, variables: dict | None = None):
    """Evaluate arithmetic only: numbers, the given variables and the functions above. No attribute access."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        raise ValueError(f"cannot read the formula: {expr!r}") from None
    names = {**_FUNCS, "pi": np.pi, **(variables or {})}
    for node in ast.walk(tree):
        if not isinstance(node, _NODES) or isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError(f"not allowed in a formula: {type(node).__name__}")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS):
            raise ValueError("unknown function in the formula")
        if isinstance(node, ast.Name) and node.id not in names:
            raise ValueError(f"unknown name in the formula: {node.id}")
    with np.errstate(all="ignore"):
        return eval(compile(tree, "<formula>", "eval"), {"__builtins__": {}}, names)


def apply(op: str, x, y, x_unit="", **p):
    """One-input operations used by the Calculate menu."""
    if op == "derivative":
        return derivative(x, y)
    if op == "integral":
        return cumulative(x, y)
    if op == "detrend":
        return y - stats(x, y)["mean"]
    if op == "abs":
        return np.abs(y)
    if op in ("lowpass", "highpass"):
        return butter(x, y, p["value"], op, x_unit)
    if op == "moving_mean":
        return moving_mean(x, y, p["value"])
    if op == "moving_rms":
        return np.sqrt(np.maximum(moving_mean(x, np.square(y), p["value"]), 0))
    if op == "convert":
        return y * p["value"]
    raise ValueError(op)
