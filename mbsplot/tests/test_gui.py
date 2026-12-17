"""Drives the real window without a display."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from mbsplot import app as A


@pytest.fixture
def win(tmp_path, monkeypatch):
    qapp = QApplication.instance() or QApplication([])
    t = np.linspace(0, 1, 2001)
    pd.DataFrame({"time": t, "mesh1.F [N]": 100 + 10 * np.sin(2 * np.pi * 50 * t), "mesh1.w [rad/s]": 100 + 0 * t}
                 ).to_csv(tmp_path / "base.csv", index=False)
    t2 = np.linspace(0, 1, 1501)
    pd.DataFrame({"time": t2, "mesh1.F [N]": 102 + 10 * np.sin(2 * np.pi * 50 * t2)}).to_csv(tmp_path / "variant.csv", index=False)
    errors = []
    monkeypatch.setattr(A.MainWindow, "error", lambda self, a, b: errors.append(f"{a}: {b}"))
    w = A.MainWindow()
    w.errors = errors
    w.show()
    w.open_files([tmp_path / "base.csv", tmp_path / "variant.csv"])
    qapp.processEvents()
    yield w
    w.close()


def cell(w, row, col):
    return w.table.item(row, A.COL[col]).text()


def leaf(w, i, name):
    return w.tree.leaves[(id(w.ws.datasets[i]), name)]


def test_click_plots_and_unplots(win):
    it = leaf(win, 0, "mesh1.F")
    it.setCheckState(0, Qt.Checked)
    assert [c.name for c in win.active.curves] == ["mesh1.F"]
    assert float(cell(win, 0, "Mean")) == pytest.approx(100, abs=0.01)
    assert float(cell(win, 0, "RMS (AC)")) == pytest.approx(10 / np.sqrt(2), rel=1e-2)
    it.setCheckState(0, Qt.Unchecked)
    assert not win.active.curves and win.table.rowCount() == 0


def test_scale_expression_and_bad_input(win):
    leaf(win, 0, "mesh1.w").setCheckState(0, Qt.Checked)
    win.table.item(0, A.COL["Scale"]).setText("60/(2*pi)")
    assert float(cell(win, 0, "Mean")) == pytest.approx(954.93, rel=1e-4)
    win.table.item(0, A.COL["Scale"]).setText("abc")
    assert cell(win, 0, "Scale") == "60/(2*pi)"


def test_two_panes_activate_and_checks(win):
    leaf(win, 0, "mesh1.F").setCheckState(0, Qt.Checked)
    first = win.active
    win.add_pane()
    assert win.active is not first and leaf(win, 0, "mesh1.F").checkState(0) == Qt.Unchecked
    win.activate(first)
    assert leaf(win, 0, "mesh1.F").checkState(0) == Qt.Checked
    win.add_pane()
    win.remove_pane()
    win.activate(first)
    win.remove_pane()
    assert len(win.panes) == 1


def test_difference_between_files(win):
    a, b = win.ws.datasets
    n = win.ws.calculate("formula", [(b, "mesh1.F"), (a, "mesh1.F")], "diff", "N", expr="a - b")
    assert np.allclose(b[n], 2, atol=0.03)


def test_cursors_limit_statistics(win):
    win.plot([(win.ws.datasets[0], "time")])
    win.a_cur.setChecked(True)
    win._cursor_moved(0, 0.2)
    win._cursor_moved(1, 0.4)
    win.range_box.setCurrentIndex(2)
    assert float(cell(win, 0, "Mean")) == pytest.approx(0.3, rel=1e-3)
    assert float(cell(win, 0, "B − A")) == pytest.approx(0.2, rel=1e-3)


def test_spectrum_pane(win):
    leaf(win, 0, "mesh1.F").setCheckState(0, Qt.Checked)
    win.a_spec.setChecked(True)
    f, amp = win.active.curves[0].item.getOriginalDataset()
    assert f[amp.argmax()] == pytest.approx(50, abs=0.6) and amp.max() == pytest.approx(10, rel=1e-2)


def test_reload_keeps_curves_and_recalculates(win, tmp_path):
    ds = win.ws.datasets[0]
    made = win.calculate("moving_mean", [(ds, "mesh1.F")], label_unit="s", value=0.02)
    df = pd.read_csv(tmp_path / "base.csv")
    df["mesh1.F [N]"] += 1000
    df.to_csv(tmp_path / "base.csv", index=False)
    win.reload()
    assert ds[made[0][1]][1000] == pytest.approx(1100, rel=1e-3)
    assert win.active.curves[0].name == made[0][1] and float(cell(win, 0, "Mean")) == pytest.approx(1100, rel=1e-3)
    df.drop(columns="mesh1.F [N]").to_csv(tmp_path / "base.csv", index=False)
    win.reload()
    assert win.errors and not win.active.curves


def test_session_roundtrip(win, tmp_path):
    a, b = win.ws.datasets
    win.plot([(a, "mesh1.F"), (b, "mesh1.F")])
    win.ws.calculate("formula", [(b, "mesh1.F"), (a, "mesh1.F")], "diff", "N", expr="a - b")
    win.ws.calculate("abs", [(b, "diff")], "absdiff", "N")
    win._files_changed()
    win.plot([(b, "absdiff")], win.add_pane())
    win.table.item(1, A.COL["Offset"]).setText("5")
    win.save_session(str(tmp_path / "s.mbsplot"))
    before = win._table_text(",")
    win.open_files([str(tmp_path / "s.mbsplot")])
    assert not win.errors and win._table_text(",") == before and len(win.panes) == 2


def test_exports(win, tmp_path):
    win.plot([(d, "mesh1.F") for d in win.ws.datasets])
    win.add_pane()
    for n in ("a.png", "a.pdf"):
        win.save_image(str(tmp_path / n))
        assert (tmp_path / n).stat().st_size > 5000
    win.write_data(tmp_path / "d.csv")
    win.write_stats(tmp_path / "s.csv")
    assert pd.read_csv(tmp_path / "d.csv").shape == (2001, 4) and len(pd.read_csv(tmp_path / "s.csv")) == 2


def test_filter_split_close(win, tmp_path):
    win.search.setText("MESH f")
    assert leaf(win, 0, "mesh1.w").isHidden() and not leaf(win, 0, "mesh1.F").isHidden()
    win.search.setText("")
    (tmp_path / "long.csv").write_text("set,gap,T\nA,0,1\nA,5,2\nB,0,3\nB,5,4\n")
    win.open_files([tmp_path / "long.csv"])
    ds = win.ws.datasets[-1]
    win.split_by(ds, "set")
    assert [d.label for d in win.ws.datasets[-2:]] == ["long.csv {set=A}", "long.csv {set=B}"]
    win.plot([(win.ws.datasets[-1], "T")])
    win.close_dataset(win.ws.datasets[-1])
    assert not win.active.curves


def test_bad_file_is_reported(win, tmp_path):
    (tmp_path / "empty.csv").write_text("")
    win.open_files([tmp_path / "empty.csv"])
    assert "empty.csv" in win.errors[0]


def test_context_menus(win, monkeypatch):
    """Build the real menus without showing them, and use some of the entries."""
    seen = []
    monkeypatch.setattr(win, "_popup", lambda menu, *a: seen.append([x.text() for x in menu.actions()]))
    win.tree.roots[id(win.ws.datasets[0])].setExpanded(True)
    it = leaf(win, 0, "mesh1.F")
    it.parent().setExpanded(True)
    it.setSelected(True)
    win._tree_menu(win.tree.visualItemRect(it).center())
    assert "Plot from all files (2)" in seen[0] and "Use as X axis" in seen[0]
    win._tree_menu(win.tree.visualItemRect(it.parent()).center())
    win._tree_menu(win.tree.visualItemRect(win.tree.roots[id(win.ws.datasets[0])]).center())
    assert "Close file" in seen[2]
    win._dropped(win.active)
    assert [c.name for c in win.active.curves] == ["mesh1.F"]
    win.table.selectRow(0)
    win._table_menu(win.table.visualItemRect(win.table.item(0, 0)).center())
    assert "Remove from plot" in seen[3]
    win.move_curves(win._selected_curves(), win.add_pane())
    assert len(win.panes[1].curves) == 1 and not win.panes[0].curves
    menu = A.QMenu()
    win._fill_calc_menu(menu, [(win.ws.datasets[0], "mesh1.w")])
    next(a for a in menu.actions() if a.text() == "Convert rad/s → rpm").trigger()
    assert win.ws.datasets[0]["mesh1.w in rpm"][0] == pytest.approx(954.93, rel=1e-4)


def test_xy_plot_and_dark_theme(win):
    ds = win.ws.datasets[0]
    win.set_x(ds, "mesh1.F")
    win.plot([(ds, "time")])
    assert cell(win, 0, "Basis") == "samples"
    for p in win.panes:
        p.apply_theme(A.THEMES["dark"], True)
    win.a_spec.setChecked(True)                                  # impossible here: message, no crash
    assert "Not drawn" in win.statusBar().currentMessage()
