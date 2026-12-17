import numpy as np
import pandas as pd
import pytest

from mbsplot import load
from mbsplot import calc
from mbsplot.data import split_unit, tree_path


def write(tmp_path, text, name="a.csv", enc="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(enc))
    return p


# ---------------------------------------------------------------- text files
def test_plain_csv(tmp_path):
    d, = load(write(tmp_path, "time,Force [N],tau_MPa\n0,1,2\n0.1,3,4\n0.2,5,6\n"))
    assert list(d.channels) == ["time", "Force", "tau_MPa"]
    assert (d.unit("time"), d.unit("Force"), d.unit("tau_MPa")) == ("s", "N", "MPa")
    assert d.x_name == "time" and d["Force"].tolist() == [1, 3, 5]


def test_german_csv(tmp_path):
    d, = load(write(tmp_path, "Zeit;Öl (bar)\n0,0;1,5\n0,1;2,5\n0,2;-3,5E-01\n", enc="cp1252"))
    assert d["Öl"].tolist() == [1.5, 2.5, -0.35] and d.unit("Öl") == "bar" and d.x_name == "Zeit"


def test_logger_csv_metadata_units_blank(tmp_path):
    txt = '"Format","Logger"\n"Driver","X"\n\n"Time","Speed","Temp"\n"s","km/h","C"\n\n'
    txt += "".join(f'"{i / 10}","{i}","{20 + i}"\n' for i in range(20))
    d, = load(write(tmp_path, txt))
    assert list(d.channels) == ["Time", "Speed", "Temp"] and d.unit("Speed") == "km/h" and d.length == 20


def test_comment_no_header_whitespace(tmp_path):
    d, = load(write(tmp_path, "# hello world\n0.0  1.0\n0.5  2.0\n1.0  3.0\n", "a.txt"))
    assert list(d.channels) == ["col1", "col2"] and d["col2"].tolist() == [1, 2, 3]


def test_comment_inside_data(tmp_path):
    d, = load(write(tmp_path, "# info\nms,a\n0,1\n# gain=3\n50,2\n100,3\n"))
    assert d["ms"].tolist() == [0, 50, 100] and d.x_name == "ms"


def test_numeric_looking_header_and_gaps(tmp_path):
    d, = load(write(tmp_path, "rpm,6000,8000\n1,2,\n2,,5\n3,4,6\n"))
    assert list(d.channels) == ["rpm", "6000", "8000"] and np.isnan(d["6000"][1])


def test_text_column_and_split(tmp_path):
    d, = load(write(tmp_path, "set,gap,T\nA,0,1\nA,5,2\nB,0,3\nB,5,4\n"))
    assert d.is_text("set") and d.split_values("set") == ["A", "B"]
    b = d.subset("set", "B")
    assert b["T"].tolist() == [3, 4] and b.x_name == "gap" and b.length == 2


def test_names():
    assert split_unit("phi[3]") == ("phi[3]", "")
    assert split_unit("der(x)") == ("der(x)", "")
    assert tree_path("der(a.b.x)") == ["a", "b", "der(x)"]
    assert tree_path("g.w[3]") == ["g", "w", "w[3]"]
    assert tree_path("tau_order_3.5_MPa") == ["tau_order_3.5_MPa"]


# ---------------------------------------------------------------- other formats
def test_excel(tmp_path):
    p = tmp_path / "a.xlsx"
    with pd.ExcelWriter(p) as w:
        pd.DataFrame({"time": [0, 1, 2], "F [N]": [1.5, 2, 3]}).to_excel(w, sheet_name="run1", index=False)
        pd.DataFrame([["t", "v"], ["[s]", "[m/s]"], [0, 5], [1, 6], [2, 7]]).to_excel(
            w, sheet_name="run2", index=False, header=False)
    a, b = load(p)
    assert a["F"].tolist() == [1.5, 2, 3] and a.unit("F") == "N" and a.table == "run1"
    assert b["v"].tolist() == [5, 6, 7] and b.unit("v") == "m/s"


def write_mat4(path, **arrays):
    """Byte layout that OpenModelica and Dymola write (MAT v4, column by column, text as uint8)."""
    import struct
    with open(path, "wb") as fh:
        for name, a in arrays.items():
            code = {"f": 0, "i": 20, "u": 51}[a.dtype.kind]
            fh.write(struct.pack("<5i", code, *a.shape, 0, len(name) + 1) + name.encode() + b"\0" + a.tobytes("F"))


def chars(strings):
    n = max(map(len, strings))
    return np.array([list(s.ljust(n, "\0").encode()) for s in strings], np.uint8)


def test_modelica_mat(tmp_path):
    t = np.linspace(0, 1, 11)
    p = tmp_path / "M_res.mat"
    write_mat4(p, Aclass=chars(["Atrajectory", "1.1", "", "binTrans"]),
               name=chars(["time", "a.w", "a.minus_w", "a.J"]).T,
               description=chars(["Time [s]", "speed [rad/s]", "alias [rad/s]", "inertia [kg.m2]"]).T,
               dataInfo=np.array([[0, 1, 0, -1], [2, 2, 0, -1], [2, -2, 0, -1], [1, 2, 0, -1]], np.int32).T,
               data_1=np.array([[0, 1], [0.5, 0.5]]), data_2=np.vstack([t, 3 * t]))
    d, = load(p)
    assert d.x_name == "time" and np.allclose(d["a.minus_w"], -3 * t) and d.unit("a.w") == "rad/s"
    assert d.parameters == {"a.J": 0.5}


def test_npz_groups_and_complex(tmp_path):
    p = tmp_path / "a.npz"
    f = np.linspace(1, 10, 50)
    np.savez(p, f_vals=f, A=np.ones((3, 50)) * 1j, m=np.arange(4.0))
    g = {d.length: d for d in load(p)}
    assert g[50].x_name == "f_vals" and "A[2].phase" in g[50] and np.allclose(g[50]["A[0].phase"], 90)
    assert "m" in g[4]


# ---------------------------------------------------------------- statistics
def test_stats_equals_pandas_when_uniform():
    y = np.random.default_rng(1).normal(3, 2, 1000)
    s = calc.stats(np.arange(1000.0), y)
    assert np.isclose(s["mean"], pd.Series(y).mean()) and np.isclose(s["rms_ac"], pd.Series(y).std(ddof=0))
    assert np.isclose(s["rms"], np.sqrt((y ** 2).mean()))


def test_stats_variable_step():
    """Same sine, sampled 50x denser in its first quarter: sample mean is wrong, x-weighted is right."""
    x = np.unique(np.r_[np.linspace(0, .25, 5000), np.linspace(.25, 1, 300)])
    y = 1 + np.sin(2 * np.pi * x)
    s = calc.stats(x, y)
    assert abs(y.mean() - 1) > 0.5
    assert abs(s["mean"] - 1) < 1e-4 and abs(s["rms_ac"] - np.sqrt(.5)) < 1e-4 and s["basis"] == "x-weighted"


def test_stats_window_edges_interpolated():
    x = np.array([0, 1, 2, 3, 10.0])
    s = calc.stats(x, x, (2.5, 6.0))
    assert np.isclose(s["mean"], 4.25) and np.isclose(s["integral"], 4.25 * 3.5)
    assert s["min"] == 2.5 and s["max"] == 6.0
    assert np.isclose(calc.stats(x, x, (4, 6))["mean"], 5)       # no sample inside the window


# ---------------------------------------------------------------- spectrum, filters
@pytest.mark.parametrize("unit,scale,expect", [("s", 1, 50), ("ms", 1000, 50)])
def test_spectrum_hz(unit, scale, expect):
    t = np.linspace(0, 1, 2000, endpoint=False)
    f, a, u = calc.spectrum(t * scale, 5 + 3 * np.sin(2 * np.pi * 50 * t), x_unit=unit)
    assert u == "Hz" and np.isclose(f[a.argmax()], expect) and np.isclose(a.max(), 3, rtol=1e-3) and a[0] < 1e-6


def test_spectrum_orders():
    th = np.arange(0, 3600, 1.0)
    f, a, u = calc.spectrum(th, 2 * np.cos(np.radians(3 * th)), x_unit="deg")
    assert u == "order" and np.isclose(f[a.argmax()], 3) and np.isclose(a.max(), 2, rtol=1e-3)


def test_spectrum_variable_step_with_events():
    rng = np.random.default_rng(0)
    t = np.sort(np.r_[0, 1, rng.uniform(0, 1, 8000)])
    t = np.sort(np.r_[t, t[100:110]])                            # repeated time stamps
    f, a, _ = calc.spectrum(t, np.sin(2 * np.pi * 40 * t))
    assert abs(f[a.argmax()] - 40) < 1 and np.isclose(a.max(), 1, rtol=0.02)


def test_filters_and_calculus():
    t = np.linspace(0, 2, 4001)
    slow, fast = np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 200 * t)
    mid = slice(400, -400)
    assert np.abs(calc.butter(t, slow + fast, 20, "lowpass") - slow)[mid].max() < 0.01
    assert np.abs(calc.butter(t, slow + fast, 20, "highpass") - fast)[mid].max() < 0.01
    assert np.abs(calc.derivative(t, slow) - 4 * np.pi * np.cos(4 * np.pi * t))[mid].max() < 0.01
    assert np.abs(calc.cumulative(t, slow) - (1 - np.cos(4 * np.pi * t)) / (4 * np.pi)).max() < 1e-4
    assert np.allclose(calc.moving_mean(t, 3 * t, 0.1)[mid], 3 * t[mid])
    assert np.isclose(calc.apply("moving_rms", t, fast, value=0.1)[2000], np.sqrt(.5), rtol=1e-2)
    with pytest.raises(ValueError):
        calc.butter(t, slow, 5000, "lowpass")


def test_derivative_with_repeated_time():
    t = np.array([0, 1, 1, 2, 3.0])
    assert np.allclose(calc.derivative(t, 2 * t), 2)


# ---------------------------------------------------------------- formulas
def test_formula():
    assert calc.evaluate("60/(2*pi)") == pytest.approx(9.549296)
    assert calc.evaluate("sqrt(a**2 + b**2)", {"a": np.array([3.0]), "b": np.array([4.0])})[0] == 5


@pytest.mark.parametrize("bad", ["__import__('os')", "a.real", "(lambda: 1)()", "[1 for _ in x]", "q+1", "1+", "a[0]"])
def test_formula_rejects(bad):
    with pytest.raises(ValueError):
        calc.evaluate(bad, {"a": np.ones(2), "x": np.ones(2)})
