"""The viewer window."""
from __future__ import annotations

import html
import json
import os
import sys

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QMarginsF, QMimeData, QRectF, QSettings, QSize, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QIcon, QImage, QKeySequence, QPageSize, QPainter, QPalette,
                           QPdfWriter, QPixmap)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
                               QFileDialog, QFormLayout, QFrame, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QMainWindow, QMenu, QMessageBox, QSplitter, QStyledItemDelegate, QTableWidget,
                               QTableWidgetItem, QToolBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import calc
from .data import EXTENSIONS, tree_path
from .workspace import Workspace

MIME = "application/x-mbsplot-channels"
SESSION_EXT = ".mbsplot"
THEMES = {
    "light": dict(bg="#ffffff", text="#191919", axis="#666666", grid=0.15, cursor="#191919",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]),
    "dark": dict(bg="#191919", text="#efefef", axis="#9c9c9c", grid=0.2, cursor="#efefef",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]),
}
DASHES = [Qt.SolidLine, Qt.DashLine, Qt.DotLine, Qt.DashDotLine]
STYLES = ["Line", "Points", "Line + points"]


def fmt(v) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.5g}"


def with_unit(name, unit):
    return f"{name} [{unit}]" if unit else name


# ============================================================================= curve and plot pane
class Curve:
    def __init__(self, ds, name, slot):
        self.ds, self.name, self.slot = ds, name, slot
        self.unit = ds.unit(name)
        self.scale = self.offset = self.shift = 0.0
        self.scale_text = "1"
        self.scale = 1.0
        self.visible = True
        x = ds.x
        sparse = len(x) <= 60
        self.style = "Line" if not sparse else ("Line + points" if calc.is_rising(x) and not (ds.x_name and ds.is_text(ds.x_name)) else "Points")
        self.sweeps = None
        self.item = pg.PlotDataItem()

    def xy(self):
        return self.ds.x + self.shift, np.asarray(self.ds[self.name], float) * self.scale + self.offset

    def title(self, files: dict | None):
        t = self.name
        if self.scale != 1:
            t += f" × {self.scale_text}"
        if self.offset:
            t += f" {'+' if self.offset > 0 else '−'} {abs(self.offset):g}"
        t = with_unit(t, self.unit)
        return f"{t}  ·  {files[id(self.ds)]}" if files else t


class Pane(pg.PlotWidget):
    activated = Signal(object)
    channels_dropped = Signal(object)
    hovered = Signal(str)
    curve_clicked = Signal(object)

    def __init__(self):
        super().__init__()
        self.curves: list[Curve] = []
        self.spectrum = False
        self.logy = False
        self.selected = None
        self.theme = THEMES["light"]
        self.x_labels = None
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setMinimumHeight(110)
        p = self.getPlotItem()
        p.showGrid(x=True, y=True)
        p.setMenuEnabled(False)
        p.hideButtons()
        for side in ("left", "bottom"):
            p.getAxis(side).enableAutoSIPrefix(False)
        p.getAxis("left").setWidth(78)
        self.legend: list[tuple] = []                            # (colour, dashed, text), drawn above the plot
        p.setTitle("")
        p.titleLabel.item.setTextInteractionFlags(Qt.NoTextInteraction)
        self.cursors = [pg.InfiniteLine(angle=90, movable=True, label=t, labelOpts=dict(position=0.96))
                        for t in "AB"]
        for c in self.cursors:
            c.setZValue(50)
            c.hide()
            p.addItem(c, ignoreBounds=True)
        self.scene().sigMouseMoved.connect(self._hover)
        p.vb.sigXRangeChanged.connect(lambda *_: self.update_pens())

    # -- mouse
    def mousePressEvent(self, ev):
        self.activated.emit(self)
        super().mousePressEvent(ev)

    def _hover(self, pos):
        if self.sceneBoundingRect().contains(pos):
            q = self.getPlotItem().vb.mapSceneToView(pos)
            y = 10 ** q.y() if self.logy else q.y()
            self.hovered.emit(f"x = {q.x():.6g}    y = {y:.5g}")

    def dragEnterEvent(self, ev):
        ev.acceptProposedAction() if ev.mimeData().hasFormat(MIME) else ev.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, ev):
        if ev.mimeData().hasFormat(MIME):
            self.channels_dropped.emit(self)
            ev.acceptProposedAction()

    # -- curves
    def find(self, ds, name):
        return next((c for c in self.curves if c.ds is ds and c.name == name), None)

    def add(self, ds, name) -> Curve:
        used = {c.slot for c in self.curves}
        c = Curve(ds, name, next(i for i in range(len(used) + 1) if i not in used))
        self.curves.append(c)
        self.addItem(c.item)
        c.item.setCurveClickable(True, width=10)
        c.item.sigClicked.connect(lambda *_: self.curve_clicked.emit(c))
        return c

    def drop(self, c):
        self.curves.remove(c)
        self.removeItem(c.item)

    def apply_theme(self, theme, active):
        self.theme = theme
        self.setBackground(theme["bg"])
        p = self.getPlotItem()
        for side in ("left", "bottom"):
            ax = p.getAxis(side)
            ax.setPen(pg.mkPen(theme["axis"]))
            ax.setTextPen(pg.mkPen(theme["axis"]))
            ax.setGrid(int(255 * theme["grid"]))
        for cur in self.cursors:
            cur.setPen(pg.mkPen(theme["cursor"], width=1, style=Qt.DashLine))
            cur.label.setColor(theme["cursor"])
        self.set_active(active)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if hasattr(self, "legend"):
            self.draw_legend()

    def draw_legend(self):
        """Legend above the plot, so it never covers a curve. Wraps to the width of the pane."""
        fm = self.fontMetrics()
        room, used, lines = self.width() - 100, 0, [[]]
        for col, dashed, text in self.legend:
            w = fm.horizontalAdvance(text) + 50
            if lines[-1] and used + w > room:
                lines.append([])
                used = 0
            used += w
            lines[-1].append(f"<span style='color:{col}; font-weight:bold'>{'╍╍' if dashed else '━━'}</span> "
                             f"<span style='color:{self.theme['text']}'>{html.escape(text)}</span>")
        if len(lines) > 5:
            lines = lines[:4] + [[f"<span style='color:{self.theme['axis']}'>… and more, see the table</span>"]]
        p = self.getPlotItem()
        n = len(lines) if self.legend else 0
        p.titleLabel.setText("<br>".join("&nbsp;&nbsp;&nbsp;&nbsp;".join(ln) for ln in lines), justify="left", size="9pt"
                             if sys.platform != "darwin" else "12pt")
        h = (fm.height() + 2) * n + (6 if n else 0)
        p.titleLabel.setMaximumHeight(h)
        p.layout.setRowFixedHeight(0, h)
        p.titleLabel.setVisible(bool(n))

    def set_active(self, on):
        self.setStyleSheet(f"Pane {{border: 0; border-left: 3px solid {'#257de0' if on else 'transparent'};}}")

    def update_pens(self, dpr=None, export=None):
        """Line widths. Where a curve swings over the full height many times inside the view, it gets a
        one-pixel pen: thick pens look no better there, and Qt draws them 50 to 100 times slower."""
        dpr = dpr or self.devicePixelRatioF()
        lo, hi = self.getPlotItem().vb.viewRange()[0]
        for c in self.curves:
            if c.style == "Points" and not self.spectrum:
                c.item.setPen(None)
                continue
            n = 0.0
            if c.sweeps:
                x, cum, rising = c.sweeps
                n = float(np.diff(np.interp((lo, hi), x, cum))[0]) if rising else cum[-1]
            thin = n > 25
            width = dpr * (1.2 if export and thin else 3 if c is self.selected and not (export or thin) else 1.6)
            if thin and not export:
                width = 1
            pen = pg.mkPen(QColor(self.theme["series"][c.slot % 8]), width=width, style=DASHES[c.slot // 8 % 4])
            if c.item.opts["pen"] != pen:
                c.item.setPen(pen)

    def redraw(self, files, rng, export=None):
        """files: labels to show in the legend, or None if only one file is in use. Returns problems.
        export: device pixels per point while drawing into an image (pens are measured in device pixels).
        """
        problems = []
        dpr = export or self.devicePixelRatioF()
        p = self.getPlotItem()
        self.legend = []
        p.setLogMode(x=False, y=self.logy)
        xlabels, ylabels, ticks = [], [], None
        for c in self.curves:
            col = QColor(self.theme["series"][c.slot % 8])
            points = not self.spectrum and c.style != "Line"
            c.item.setSymbol("o" if points else None)
            c.item.setSymbolSize(7)
            c.item.setSymbolBrush(col)
            c.item.setSymbolPen(None)
            c.item.setVisible(c.visible)
            try:
                x, y = c.xy()
                unit = c.unit
                if self.spectrum:
                    x, y, fu = calc.spectrum(x, y, rng(c), c.ds.x_unit)
                    xl = {"Hz": "Frequency [Hz]", "order": "Order [per 360°]"}.get(fu, f"Frequency [{fu}]")
                else:
                    xl = with_unit(c.ds.x_name, c.ds.x_unit) if c.ds.x_name else "Row number"
                    if c.ds.x_name and c.ds.is_text(c.ds.x_name) and ticks is None:
                        ticks = list(enumerate(c.ds[c.ds.x_name]))
            except ValueError as e:
                problems.append(f"{c.name}: {e}")
                c.item.setData([], [])
                c.sweeps = None
                continue
            rising = calc.is_rising(x)
            c.item.setClipToView(rising)
            c.item.setDownsampling(auto=rising and len(x) > 5000, method="peak")   # keeps every peak
            c.item.opts["autoDownsampleFactor"] = 1.0
            c.sweeps = None
            if len(x) > 2000:
                ok = np.isfinite(y)
                yy = np.log10(np.maximum(y[ok], 1e-300)) if self.logy else y[ok]
                span = np.ptp(yy) if len(yy) else 0
                if span > 0:
                    c.sweeps = (x[ok], np.r_[0.0, np.cumsum(np.abs(np.diff(yy)))] / span, rising)
            c.item.setData(x, y, connect="finite")
            if c.visible:
                self.legend.append((col.name(), c.slot >= 8, c.title(files)))
                xlabels += [xl] if xl not in xlabels else []
                yl = unit if len({k.name for k in self.curves}) > 1 else with_unit(c.name, unit)
                ylabels += [yl] if yl and yl not in ylabels else []
        self.draw_legend()
        self.update_pens(dpr, export)
        style = {"color": self.theme["text"]}
        p.setLabel("bottom", "  |  ".join(xlabels), **style)
        p.setLabel("left", ("Amplitude  " if self.spectrum else "") + "  |  ".join(ylabels[:4]), **style)
        p.getAxis("bottom").setTicks([ticks, []] if ticks and len(ticks) <= 60 else None)
        return problems


# ============================================================================= channel browser
class ChannelTree(QTreeWidget):
    def __init__(self):
        super().__init__()
        self.setHeaderLabels(["Channel", "Unit"])
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragEnabled(True)
        self.setUniformRowHeights(True)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.header().setStretchLastSection(False)
        self.leaves: dict[tuple[int, str], QTreeWidgetItem] = {}
        self.roots: dict[int, QTreeWidgetItem] = {}
        self.groups: dict[tuple, QTreeWidgetItem] = {}
        self.info: dict[int, tuple] = {}                         # id(item) -> (ds, name or None)

    def rebuild(self, ws: Workspace):
        opened = {k for k, it in self.groups.items() if it.isExpanded()}
        known = set(self.roots)
        self.blockSignals(True)
        self.clear()
        self.leaves, self.roots, self.groups, self.info = {}, {}, {}, {}
        labels = ws.labels()
        for ds in ws.datasets:
            root = QTreeWidgetItem([labels[id(ds)], f"{ds.length}"])
            root.setToolTip(0, ds.path)
            root.setToolTip(1, "number of rows")
            f = root.font(0)
            f.setBold(True)
            root.setFont(0, f)
            self.info[id(root)] = (ds, None)
            self.roots[id(ds)] = root
            groups = {(): root}
            paths = {n: ["calculated", n] if c.recipe else tree_path(n) for n, c in ds.channels.items()}
            # long flat tables (tau_Chain, tau_RWD1, ...): group by the first part of the name
            flat = [n.split("_")[0] for n, p in paths.items() if len(p) == 1 and "_" in n]
            if len(flat) > 20:
                for n, p in paths.items():
                    if len(p) == 1 and "_" in n and flat.count(n.split("_")[0]) >= 4:
                        paths[n] = [n.split("_")[0] + "_…", n]
            for name, ch in ds.channels.items():
                path = paths[name]
                for k in range(1, len(path)):
                    key = tuple(path[:k])
                    if key not in groups:
                        groups[key] = QTreeWidgetItem(groups[key[:-1]], [path[k - 1]])
                is_x = name == ds.x_name
                it = QTreeWidgetItem(groups[tuple(path[:-1])], [path[-1] + ("   ← X axis" if is_x else ""), ch.unit])
                it.setToolTip(0, name + (f"\n{ch.description}" if ch.description else ""))
                if ds.is_text(name):
                    it.setForeground(0, QBrush(QColor("#808080")))
                    it.setToolTip(0, name + "\nText column: right-click to split the file by it")
                else:
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(0, Qt.Unchecked)
                if is_x:
                    it.setFont(0, f)
                self.leaves[(id(ds), name)] = it
                self.info[id(it)] = (ds, name)
            self.addTopLevelItem(root)
            self.groups.update({(id(ds), *k): it for k, it in groups.items()})
            for k, it in groups.items():
                it.setExpanded((id(ds), *k) in opened or k == ("calculated",) or (not k and id(ds) not in known))
        self.blockSignals(False)

    def set_checks(self, keys: set):
        self.blockSignals(True)
        for k, it in self.leaves.items():
            if it.flags() & Qt.ItemIsUserCheckable:
                want = Qt.Checked if k in keys else Qt.Unchecked
                if it.checkState(0) != want:
                    it.setCheckState(0, want)
        self.blockSignals(False)

    def filter(self, text):
        words = text.lower().split()

        def visit(item):
            _, name = self.info.get(id(item), (None, None))
            if name is not None:
                show = all(w in name.lower() for w in words)
            else:
                show = any([visit(item.child(i)) for i in range(item.childCount())])
                if words and show:
                    item.setExpanded(True)
            item.setHidden(not show)
            return show
        self.setUpdatesEnabled(False)
        for i in range(self.topLevelItemCount()):
            visit(self.topLevelItem(i))
        self.setUpdatesEnabled(True)

    def selected_channels(self, include_text=False):
        """Selected channels in display order; a selected group stands for everything in it that is shown."""
        out = []

        def visit(item, inside):
            inside = inside or (item.isSelected() and item.parent() is not None)
            ds, name = self.info.get(id(item), (None, None))
            if name is not None and inside and not item.isHidden() and (include_text or not ds.is_text(name)):
                out.append((ds, name))
            for i in range(item.childCount()):
                visit(item.child(i), inside)
        for i in range(self.topLevelItemCount()):
            visit(self.topLevelItem(i), False)
        return out

    def mimeData(self, items):
        m = QMimeData()
        m.setData(MIME, b"1")
        return m

    def mimeTypes(self):
        return [MIME]


# ============================================================================= formula dialog
class FormulaDialog(QDialog):
    def __init__(self, parent, inputs, labels, x_names):
        super().__init__(parent)
        self.setWindowTitle("Formula")
        lay = QVBoxLayout(self)
        rows = "".join(f"<tr><td><b>{k}</b>&nbsp;&nbsp;</td><td>{n} &nbsp;<span style='color:gray'>{labels[id(d)]}</span>"
                       "</td></tr>" for k, (d, n) in zip("abcdefgh", inputs))
        info = QLabel(f"<table>{rows}<tr><td><b>x</b></td><td>{x_names}</td></tr></table>")
        info.setTextFormat(Qt.RichText)
        lay.addWidget(info)
        form = QFormLayout()
        self.expr = QLineEdit("a - b" if len(inputs) == 2 else "a")
        self.expr.setMinimumWidth(380)
        first = inputs[0][1]
        self.name = QLineEdit(f"{first} (difference)" if len(inputs) == 2 else f"{first} (formula)")
        self.unit = QLineEdit(inputs[0][0].unit(first))
        form.addRow("Formula", self.expr)
        form.addRow("Name", self.name)
        form.addRow("Unit", self.unit)
        lay.addLayout(form)
        hint = QLabel("Operators + − * / **, comparisons, and: abs sqrt exp log log10 sin cos tan arctan2 "
                      "minimum maximum where clip unwrap deg2rad rad2deg mean min max pi.\n"
                      "Channels from other files are interpolated onto the x axis of a.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        lay.addWidget(hint)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class _NoEditDelegate(QStyledItemDelegate):
    def createEditor(self, *a):
        return None


# ============================================================================= main window
COLS = ["Curve", "Plot", "File", "Unit", "Scale", "Offset", "X shift", "Style", "Mean", "RMS", "RMS (AC)",
        "Min", "Max", "Peak-peak", "Integral", "at A", "at B", "B − A", "Basis"]
COL = {n: i for i, n in enumerate(COLS)}
TIPS = {
    "Unit": "Double-click to edit", "Scale": "Double-click to edit. Expressions work, e.g. 60/(2*pi) or 1/1000",
    "Offset": "Added after scaling", "X shift": "Moves the curve along the x axis, to line up two runs",
    "RMS": "sqrt(mean of y²), mean value included", "RMS (AC)": "RMS of the part around the mean (= standard deviation)",
    "Integral": "Integral of y over x",
    "Basis": "samples: every row counts the same (uniform steps)\n"
             "x-weighted: rows are weighted by their step size (variable-step solver output)",
}
RANGES = ["Full data", "Visible range", "Between cursors"]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ws = Workspace()
        self.panes: list[Pane] = []
        self.active: Pane | None = None
        self.files_label: dict[int, str] = {}
        self.cursor_x = [None, None]
        self.settings = QSettings("mbsplot", "mbsplot")
        self.setWindowTitle("mbsplot")
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self._busy = False

        self.split = QSplitter(Qt.Vertical)
        self.split.setChildrenCollapsible(False)
        self.setCentralWidget(self.split)

        self.search = QLineEdit(placeholderText="Filter channels, e.g. chain tau")
        self.search.setClearButtonEnabled(True)
        self.tree = ChannelTree()
        side = QWidget()
        lay = QVBoxLayout(side)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.search)
        lay.addWidget(self.tree)
        self._dock("Channels", side, Qt.LeftDockWidgetArea)
        self.search.textChanged.connect(self.tree.filter)
        self.tree.itemChanged.connect(self._tree_checked)
        self.tree.itemDoubleClicked.connect(self._tree_double)
        self.tree.customContextMenuRequested.connect(self._tree_menu)

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        for n, t in TIPS.items():
            self.table.horizontalHeaderItem(COL[n]).setToolTip(t)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setWordWrap(False)
        self._noedit = _NoEditDelegate(self.table)
        for i, n in enumerate(COLS):
            if n not in ("Unit", "Scale", "Offset", "X shift"):
                self.table.setItemDelegateForColumn(i, self._noedit)
        self.table.itemChanged.connect(self._table_edited)
        self.table.itemSelectionChanged.connect(self._table_selected)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self._dock("Curves and statistics", self.table, Qt.BottomDockWidgetArea)
        self.resizeDocks(self.findChildren(QDockWidget), [330, 330], Qt.Horizontal)
        self.resizeDocks([self.findChildren(QDockWidget)[1]], [210], Qt.Vertical)

        self._build_actions()
        self.hover = QLabel()
        self.statusBar().addPermanentWidget(self.hover)
        self.timer = QTimer(self, singleShot=True, interval=120)
        self.timer.timeout.connect(self._range_changed)
        self.add_pane()
        self.statusBar().showMessage("Open files, or drop them onto this window")

    def _dock(self, title, widget, area):
        d = QDockWidget(title)
        d.setObjectName(title)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, d)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)

    # ------------------------------------------------------------------------- actions
    def _build_actions(self):
        def act(text, slot, key=None, tip=None, checkable=False):
            a = QAction(text, self, checkable=checkable)
            (a.toggled if checkable else a.triggered).connect(slot if checkable else lambda *_: slot())
            if key:
                a.setShortcut(QKeySequence(key))
            a.setToolTip((tip or text) + (f" ({a.shortcut().toString(QKeySequence.NativeText)})" if key else ""))
            return a
        a_open = act("Open…", self.open_dialog, "Ctrl+O", "Open result files")
        a_reload = act("Reload", self.reload, "Ctrl+R", "Read all files again, keep curves and calculated channels")
        a_add = act("Add plot", self.add_pane, "Ctrl+N", "Add a plot below; clicked channels go to the marked plot")
        a_rem = act("Remove plot", self.remove_pane, None, "Remove the marked plot")
        a_fit = act("Fit", self.fit, "F", "Show all data")
        self.a_box = act("Box zoom", self._box_zoom, "Z", "Drag a box to zoom (off: drag to pan). Wheel zooms.", True)
        self.a_spec = act("Spectrum", self._set_spectrum, None, "Show the marked plot as amplitude spectrum", True)
        self.a_log = act("Log Y", self._set_log, None, "Logarithmic y axis for the marked plot", True)
        self.a_cur = act("Cursors", self._set_cursors, "C", "Two measuring lines, read out in the table", True)
        self.a_link = act("Link X axes", self._relink, None, "Zoom all plots together", True)
        self.a_link.setChecked(True)
        self.a_white = act("White plot background", lambda *_: self._theme(), None, None, True)
        find = act("Find channel", lambda: (self.search.setFocus(), self.search.selectAll()), "Ctrl+F")
        self.addAction(find)
        self.range_box = QComboBox()
        self.range_box.addItems(RANGES)
        self.range_box.currentIndexChanged.connect(self._range_mode)

        bar = QToolBar("Main")
        bar.setObjectName("main")
        bar.setMovable(False)
        self.addToolBar(bar)
        for group in ((a_open, a_reload), (a_add, a_rem), (a_fit, self.a_box), (self.a_spec, self.a_log, self.a_cur)):
            bar.addActions(group)
            bar.addSeparator()
        bar.addWidget(QLabel(" Statistics over "))
        bar.addWidget(self.range_box)

        m = self.menuBar().addMenu("File")
        m.addActions([a_open, a_reload])
        m.addSeparator()
        m.addActions([act("Open session…", self.open_session_dialog),
                      act("Save session…", self.save_session_dialog, "Ctrl+S")])
        m.addSeparator()
        m.addActions([act("Export plots as image…", self.export_image, "Ctrl+E"),
                      act("Copy plots to clipboard", self.copy_image, "Ctrl+Shift+C"),
                      act("Export plotted data as CSV…", self.export_data),
                      act("Export statistics as CSV…", self.export_stats),
                      act("Copy statistics table", self.copy_stats)])
        m = self.menuBar().addMenu("Plot")
        m.addActions([a_add, a_rem, act("Remove all curves from plot", self.clear_pane)])
        m.addSeparator()
        m.addActions([a_fit, self.a_box, self.a_link, self.a_spec, self.a_log, self.a_cur, self.a_white])
        m = self.menuBar().addMenu("Calculate")
        m.aboutToShow.connect(lambda: self._fill_calc_menu(m, self.tree.selected_channels()))

    def error(self, title, text):
        QMessageBox.warning(self, title, text)

    def report(self, title, problems):
        if problems:
            self.error(title, "\n".join(problems[:15]) + ("\n…" if len(problems) > 15 else ""))

    # ------------------------------------------------------------------------- files
    def open_dialog(self):
        pat = " ".join("*" + e for e in EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(self, "Open result files", self.settings.value("folder", ""),
                                                f"Result files ({pat});;All files (*)")
        if files:
            self.settings.setValue("folder", os.path.dirname(files[0]))
            self.open_files(files)

    def open_files(self, paths):
        problems, new = [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for p in paths:
                if str(p).endswith(SESSION_EXT):
                    self.open_session(p)
                    continue
                try:
                    new += self.ws.open(p)
                except Exception as e:
                    problems.append(f"{os.path.basename(str(p))}: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        self._files_changed()
        if new:
            self.statusBar().showMessage(f"{len(new)} table(s) loaded, {sum(len(d.channels) for d in new)} channels", 6000)
        self.report("Some files could not be read", problems)

    def _files_changed(self):
        self.files_label = self.ws.labels()
        self.tree.rebuild(self.ws)
        self.tree.filter(self.search.text())
        self.refresh()

    def reload(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            problems = self.ws.reload()
        finally:
            QApplication.restoreOverrideCursor()
        for p in self.panes:
            for c in [c for c in p.curves if c.name not in c.ds or c.ds.is_text(c.name)]:
                p.drop(c)
                problems.append(f"{c.name}: no longer in {c.ds.label}, curve removed")
        self._files_changed()
        self.statusBar().showMessage("Files reloaded", 4000)
        self.report("Reload", problems)

    def close_dataset(self, ds):
        for p in self.panes:
            for c in [c for c in p.curves if c.ds is ds]:
                p.drop(c)
        self.ws.remove(ds)
        self._files_changed()

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        self.open_files([u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()])

    # ------------------------------------------------------------------------- panes
    def add_pane(self) -> Pane:
        p = Pane()
        self.panes.append(p)
        self.split.addWidget(p)
        p.activated.connect(self.activate)
        p.channels_dropped.connect(self._dropped)
        p.hovered.connect(self.hover.setText)
        p.curve_clicked.connect(self._select_curve)
        p.getPlotItem().vb.sigXRangeChanged.connect(lambda *_: self.timer.start())
        for i, line in enumerate(p.cursors):
            line.sigPositionChanged.connect(lambda ln, i=i: self._cursor_moved(i, ln.value()))
        self._box_zoom(self.a_box.isChecked())
        self.split.setSizes([1000] * len(self.panes))
        self._set_cursors(self.a_cur.isChecked())
        self._relink()
        self.activate(p)
        self._theme()
        return p

    def remove_pane(self):
        if len(self.panes) == 1:
            return self.clear_pane()
        p = self.active
        self.panes.remove(p)
        p.setXLink(None)
        p.setParent(None)
        p.deleteLater()
        self.active = None
        self._relink()
        self.activate(self.panes[-1])
        self.refresh()

    def clear_pane(self):
        for c in list(self.active.curves):
            self.active.drop(c)
        self.refresh()

    def activate(self, p):
        if p is self.active:
            return
        self.active = p
        for q in self.panes:
            q.set_active(q is p and len(self.panes) > 1)
        for a, v in ((self.a_spec, p.spectrum), (self.a_log, p.logy)):
            a.blockSignals(True)
            a.setChecked(v)
            a.blockSignals(False)
        self._sync_checks()

    def _relink(self, *_):
        for kind in (False, True):
            group = [p for p in self.panes if p.spectrum == kind]
            for p in group:
                p.setXLink(group[0] if self.a_link.isChecked() and p is not group[0] else None)

    def _box_zoom(self, on):
        for p in self.panes:
            p.getPlotItem().vb.setMouseMode(pg.ViewBox.RectMode if on else pg.ViewBox.PanMode)

    def fit(self):
        for p in self.panes:
            p.getPlotItem().vb.enableAutoRange()
            p.getPlotItem().vb.autoRange()
            p.getPlotItem().vb.enableAutoRange()

    def _set_spectrum(self, on):
        self.active.spectrum = on
        self._relink()
        self._place_cursors()
        self.refresh()
        self.active.getPlotItem().vb.enableAutoRange()

    def _set_log(self, on):
        self.active.logy = on
        self.refresh()
        self.active.getPlotItem().vb.enableAutoRange()

    def _theme(self):
        dark = QApplication.palette().color(QPalette.Window).lightness() < 128 and not self.a_white.isChecked()
        for p in self.panes:
            p.apply_theme(THEMES["dark" if dark else "light"], p is self.active and len(self.panes) > 1)
        self.refresh()

    def changeEvent(self, ev):
        if ev.type() == ev.Type.PaletteChange and getattr(self, "panes", None):
            QTimer.singleShot(0, self._theme)
        super().changeEvent(ev)

    # ------------------------------------------------------------------------- cursors and ranges
    def _set_cursors(self, on):
        if on and self.cursor_x[0] is None or on and not self._cursors_in_view():
            ref = next((p for p in self.panes if not p.spectrum and p.curves), None)
            lo, hi = ref.getPlotItem().vb.viewRange()[0] if ref else (0, 1)
            self.cursor_x = [lo + 0.33 * (hi - lo), lo + 0.67 * (hi - lo)]
        self._place_cursors()
        for n in ("at A", "at B", "B − A"):
            self.table.setColumnHidden(COL[n], not on)
        if not on and self.range_box.currentIndex() == 2:
            self.range_box.setCurrentIndex(0)
        self._fill_table()

    def _cursors_in_view(self):
        ref = next((p for p in self.panes if not p.spectrum and p.curves), None)
        if ref is None:
            return True
        lo, hi = ref.getPlotItem().vb.viewRange()[0]
        return any(lo <= c <= hi for c in self.cursor_x)

    def _place_cursors(self):
        self._busy = True
        for p in self.panes:
            for line, x in zip(p.cursors, self.cursor_x):
                line.setVisible(self.a_cur.isChecked() and not p.spectrum)
                if x is not None:
                    line.setValue(x)
        self._busy = False

    def _cursor_moved(self, i, x):
        if self._busy:
            return
        self.cursor_x[i] = x
        self._place_cursors()
        self.timer.start()

    def _range_mode(self, i):
        if i == 2 and not self.a_cur.isChecked():
            self.a_cur.setChecked(True)
        self.refresh()

    def _stat_range(self, pane, _curve=None):
        """x range for statistics and spectra, or None for everything."""
        mode = self.range_box.currentIndex()
        if mode == 1:
            if pane.spectrum:
                pane = next((p for p in self.panes if not p.spectrum and p.curves), None)
            return tuple(pane.getPlotItem().vb.viewRange()[0]) if pane else None
        if mode == 2 and self.cursor_x[0] is not None:
            return tuple(sorted(self.cursor_x))
        return None

    def _range_changed(self):
        mode = self.range_box.currentIndex()
        if mode and any(p.spectrum and p.curves for p in self.panes):
            self._redraw([p for p in self.panes if p.spectrum])
        if mode or self.a_cur.isChecked():
            self._fill_table()

    # ------------------------------------------------------------------------- drawing
    def refresh(self):
        self._redraw(self.panes)
        self._sync_checks()
        self._fill_table()

    def _redraw(self, panes, export=None):
        used = {id(c.ds) for p in self.panes for c in p.curves}
        files = self.files_label if len(used) > 1 else None
        problems = []
        for p in panes:
            problems += p.redraw(files, lambda c, p=p: self._stat_range(p, c), export)
        if problems:
            self.statusBar().showMessage("Not drawn: " + "; ".join(problems), 15000)

    def _sync_checks(self):
        if self.active:
            self.tree.set_checks({(id(c.ds), c.name) for c in self.active.curves})

    def plot(self, channels, pane=None):
        pane = pane or self.active
        for ds, name in channels:
            if not pane.find(ds, name) and not ds.is_text(name):
                pane.add(ds, name)
        self.refresh()

    def _dropped(self, pane):
        self.activate(pane)
        self.plot(self.tree.selected_channels(), pane)

    # ------------------------------------------------------------------------- tree
    def _tree_checked(self, item, col):
        ds, name = self.tree.info.get(id(item), (None, None))
        if name is None or col != 0:
            return
        c = self.active.find(ds, name)
        if item.checkState(0) == Qt.Checked and not c:
            self.active.add(ds, name)
        elif item.checkState(0) == Qt.Unchecked and c:
            self.active.drop(c)
        else:
            return
        self.refresh()

    def _tree_double(self, item, _col):
        if self.tree.info.get(id(item), (None, None))[1] is not None and item.flags() & Qt.ItemIsUserCheckable:
            item.setCheckState(0, Qt.Unchecked if item.checkState(0) == Qt.Checked else Qt.Checked)

    @staticmethod
    def _popup(menu, view, pos):
        menu.exec(view.viewport().mapToGlobal(pos))

    def _tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None:
            return
        ds, name = self.tree.info.get(id(item), (None, None))
        m = QMenu(self)
        if name is None:
            if ds is not None:
                m.addAction("Use row number as X axis", lambda: self.set_x(ds, None))
                m.addAction("Close file", lambda: self.close_dataset(ds))
            else:
                chans = self.tree.selected_channels()
                m.addAction(f"Plot group ({len(chans)} channels)", lambda: self.plot(chans)).setEnabled(0 < len(chans) <= 64)
            self._popup(m, self.tree, pos)
            return
        chans = self.tree.selected_channels()
        if not ds.is_text(name):
            others = [d for d in self.ws.datasets if name in d and not d.is_text(name)]
            m.addAction("Plot" if len(chans) < 2 else f"Plot {len(chans)} channels", lambda: self.plot(chans))
            m.addAction("Plot in a new plot", lambda: self.plot(chans, self.add_pane()))
            m.addAction(f"Plot from all files ({len(others)})", lambda: self.plot(
                [(d, n) for _, n in chans for d in self.ws.datasets if n in d])).setEnabled(len(others) > 1)
            m.addSeparator()
        m.addAction("Use as X axis", lambda: self.set_x(ds, name))
        same = [d for d in self.ws.datasets if name in d]
        if len(same) > 1:
            m.addAction(f"Use as X axis in all files ({len(same)})", lambda: [self.set_x(d, name) for d in same])
        n_val = len(ds.split_values(name)) if ds.is_text(name) or ds.length < 20000 else 0
        a = m.addAction(f"Split file by this column ({n_val} values)", lambda: self.split_by(ds, name))
        a.setEnabled(1 < n_val <= 60)
        if chans:
            m.addSeparator()
            self._fill_calc_menu(m.addMenu("Calculate"), chans)
        if ds.channels[name].recipe:
            m.addAction("Delete calculated channel", lambda: self.delete_channel(ds, name))
        self._popup(m, self.tree, pos)

    def set_x(self, ds, name):
        ds.x_name = name
        self._files_changed()
        self.fit()

    def split_by(self, ds, name):
        self.ws.split(ds, name)
        self._files_changed()

    def delete_channel(self, ds, name):
        for p in self.panes:
            c = p.find(ds, name)
            if c:
                p.drop(c)
        del ds.channels[name]
        self._files_changed()

    # ------------------------------------------------------------------------- calculate
    def _fill_calc_menu(self, m, chans):
        m.clear()
        if not chans:
            m.addAction("Select one or more channels in the list first").setEnabled(False)
            return
        ds, name = chans[0]
        xu, fu = ds.x_unit, calc.freq_axis(ds.x_unit)[1]
        for op, text in (("derivative", "Derivative d/dx"), ("integral", "Integral over x"),
                         ("detrend", "Remove mean"), ("abs", "Absolute value")):
            m.addAction(text, lambda op=op: self.calculate(op, chans))
        m.addSeparator()
        for op, text, unit in (("lowpass", "Low-pass filter…", fu), ("highpass", "High-pass filter…", fu),
                               ("moving_mean", "Moving average…", xu), ("moving_rms", "Moving RMS…", xu)):
            m.addAction(text, lambda op=op, unit=unit: self._ask_calculate(op, chans, unit))
        conv = calc.CONVERSIONS.get(ds.unit(name), [])
        if conv:
            m.addSeparator()
            same = [c for c in chans if c[0].unit(c[1]) == ds.unit(name)]
            for unit, fac in conv:
                m.addAction(f"Convert {ds.unit(name)} → {unit}",
                            lambda unit=unit, fac=fac: self.calculate("convert", same, unit=unit, value=fac))
        m.addSeparator()
        m.addAction("Formula…" if len(chans) < 2 else f"Formula with {min(len(chans), 8)} channels…",
                    lambda: self._formula(chans[:8]))

    def _ask_calculate(self, op, chans, unit):
        what = "Cut-off" if op.endswith("pass") else "Window width"
        text, ok = QInputDialog.getText(self, what, with_unit(what, unit))
        if not ok:
            return
        try:
            value = float(calc.evaluate(text.replace(",", ".")))
        except (ValueError, TypeError) as e:
            return self.error("Cannot calculate", str(e))
        self.calculate(op, chans, label_unit=unit, value=value)

    def calculate(self, op, chans, unit=None, label_unit="", **params):
        """Make the calculated channels and plot them in the marked plot."""
        made, problems = [], []
        for ds, name in chans:
            u, xu = ds.unit(name), ds.x_unit
            p = f"{params['value']:g} {label_unit}".strip() if "value" in params else ""
            new = {"derivative": (f"d/dx {name}", f"{u}/{xu}" if u and xu else ""),
                   "integral": (f"∫ {name}", f"{u}·{xu}" if u and xu else ""),
                   "detrend": (f"{name} (AC)", u), "abs": (f"|{name}|", u),
                   "lowpass": (f"{name} (LP {p})", u), "highpass": (f"{name} (HP {p})", u),
                   "moving_mean": (f"{name} (mean {p})", u), "moving_rms": (f"{name} (RMS {p})", u),
                   "convert": (f"{name} in {unit}", unit)}[op]
            try:
                made.append((ds, self.ws.calculate(op, [(ds, name)], *new, **params)))
            except ValueError as e:
                problems.append(f"{name}: {e}")
        self._files_changed()
        if op != "convert":
            self.plot(made)
        self.report("Cannot calculate", problems)
        return made

    def _formula(self, chans):
        dlg = FormulaDialog(self, chans, self.files_label, chans[0][0].x_name or "row number")
        while dlg.exec():
            try:
                made = self.ws.calculate("formula", chans, dlg.name.text().strip() or "formula",
                                         dlg.unit.text().strip(), expr=dlg.expr.text())
            except (ValueError, TypeError) as e:
                self.error("Formula", str(e))
                continue
            self._files_changed()
            return self.plot([(chans[0][0], made)])

    # ------------------------------------------------------------------------- table
    def all_curves(self):
        return [(p, c) for p in self.panes for c in p.curves]

    def _fill_table(self):
        if not hasattr(self, "table"):
            return
        t = self.table
        t.blockSignals(True)
        curves = self.all_curves()
        t.setRowCount(len(curves))
        show_cur = self.a_cur.isChecked() and self.cursor_x[0] is not None
        for r, (p, c) in enumerate(curves):
            x, y = c.xy()
            s = calc.stats(x, y, self._stat_range(p))
            at = [calc.value_at(x, y, v) if show_cur else np.nan for v in self.cursor_x]
            vals = {"Curve": c.name, "Plot": str(self.panes.index(p) + 1), "File": self.files_label.get(id(c.ds), ""),
                    "Unit": c.unit, "Scale": c.scale_text, "Offset": f"{c.offset:g}", "X shift": f"{c.shift:g}",
                    "Mean": fmt(s["mean"]), "RMS": fmt(s["rms"]), "RMS (AC)": fmt(s["rms_ac"]), "Min": fmt(s["min"]),
                    "Max": fmt(s["max"]), "Peak-peak": fmt(s["pp"]), "Integral": fmt(s["integral"]),
                    "at A": fmt(at[0]), "at B": fmt(at[1]), "B − A": fmt(at[1] - at[0]), "Basis": s["basis"]}
            for n, v in vals.items():
                it = t.item(r, COL[n])
                if it is None:
                    it = QTableWidgetItem()
                    t.setItem(r, COL[n], it)
                it.setText(v)
                if COL[n] >= COL["Mean"] and n != "Basis":
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            it = t.item(r, 0)
            it.setCheckState(Qt.Checked if c.visible else Qt.Unchecked)
            pix = QPixmap(14, 14)
            pix.fill(QColor(p.theme["series"][c.slot % 8]))
            it.setIcon(QIcon(pix))
            it.setToolTip("Untick to hide the curve. Right-click for more.")
            box = t.cellWidget(r, COL["Style"])
            if box is None:
                box = QComboBox()
                box.addItems(STYLES)
                box.activated.connect(lambda _i, b=box: self._style_changed(b))
                t.setCellWidget(r, COL["Style"], box)
            box.setCurrentText(c.style)
        widths = {"Curve": 230, "Plot": 36, "File": 170, "Unit": 52, "Scale": 58, "Offset": 58, "X shift": 58, "Style": 112,
                  "Basis": 90}
        if not getattr(self, "_sized", False):
            for n, i in COL.items():
                t.setColumnWidth(i, widths.get(n, 74))
            self._sized = True
        t.blockSignals(False)

    def _style_changed(self, box):
        for r, (_, c) in enumerate(self.all_curves()):
            if self.table.cellWidget(r, COL["Style"]) is box:
                c.style = box.currentText()
        self.refresh()

    def _table_edited(self, item):
        rows = self.all_curves()
        if item.row() >= len(rows):
            return
        _, c = rows[item.row()]
        n, text = COLS[item.column()], item.text().strip()
        if n == "Curve":
            c.visible = item.checkState() == Qt.Checked
        elif n == "Unit":
            c.unit = text
        else:
            try:
                v = float(calc.evaluate(text.replace(",", ".")))
                if not np.isfinite(v):
                    raise ValueError("not a finite number")
            except (ValueError, TypeError) as e:
                self.statusBar().showMessage(f"{n}: {e}", 8000)
                return self._fill_table()
            if n == "Scale":
                c.scale, c.scale_text = v, text
            elif n == "Offset":
                c.offset = v
            elif n == "X shift":
                c.shift = v
        self.refresh()

    def _selected_curves(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        return [pc for r, pc in enumerate(self.all_curves()) if r in rows]

    def _table_selected(self):
        sel = self._selected_curves()
        for p in self.panes:
            p.selected = sel[0][1] if len(sel) == 1 and sel[0][0] is p else None
        if len(sel) == 1:
            self.activate(sel[0][0])
        self._redraw(self.panes)

    def _select_curve(self, curve):
        for r, (_, c) in enumerate(self.all_curves()):
            if c is curve:
                self.table.selectRow(r)

    def _table_menu(self, pos):
        sel = self._selected_curves()
        if not sel:
            return
        m = QMenu(self)
        m.addAction("Remove from plot", self.remove_selected)
        mv = m.addMenu("Move to plot")
        for i, p in enumerate(self.panes):
            mv.addAction(str(i + 1), lambda p=p: self.move_curves(sel, p))
        mv.addAction("New plot", lambda: self.move_curves(sel, self.add_pane()))
        m.addMenu(self._calc_submenu(m, [(c.ds, c.name) for _, c in sel]))
        self._popup(m, self.table, pos)

    def _calc_submenu(self, parent, chans):
        sub = QMenu("Calculate (original data, without scale and offset)", parent)
        self._fill_calc_menu(sub, chans)
        return sub

    def move_curves(self, sel, target):
        for p, c in sel:
            if p is target or target.find(c.ds, c.name):
                continue
            p.drop(c)
            n = target.add(c.ds, c.name)
            for a in ("unit", "scale", "scale_text", "offset", "shift", "style", "visible"):
                setattr(n, a, getattr(c, a))
        self.refresh()

    def remove_selected(self):
        for p, c in self._selected_curves():
            p.drop(c)
        self.refresh()

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.table.hasFocus():
            self.remove_selected()
        else:
            super().keyPressEvent(ev)

    # ------------------------------------------------------------------------- export
    def _paint(self, painter, w, h):
        """Draw all plots below each other, without the marker of the active plot."""
        y = 0
        for p in self.panes:
            p.set_active(False)
            size = p.viewport().size()
            p.render(painter, QRectF(0, y, size.width(), size.height()), p.viewport().rect())
            p.set_active(p is self.active and len(self.panes) > 1)
            y += size.height()

    def _canvas_size(self):
        return QSize(max(p.viewport().width() for p in self.panes), sum(p.viewport().height() for p in self.panes))

    def image(self, factor=3) -> QImage:
        size = self._canvas_size()
        self._redraw(self.panes, export=factor)
        img = QImage(size * factor, QImage.Format_RGB32)
        img.fill(QColor(self.panes[0].theme["bg"]))
        img.setDevicePixelRatio(factor)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.Antialiasing)
        self._paint(painter, size.width(), size.height())
        painter.end()
        self._redraw(self.panes)
        return img

    def save_image(self, path):
        if path.lower().endswith(".pdf"):
            size = self._canvas_size()
            pdf = QPdfWriter(path)
            pdf.setResolution(96)
            pdf.setPageMargins(QMarginsF(0, 0, 0, 0))
            pdf.setPageSize(QPageSize(QSizeF(size) * 72 / 96, QPageSize.Point))
            painter = QPainter()
            if not painter.begin(pdf):
                raise OSError(f"cannot write {path}")
            painter.fillRect(QRectF(0, 0, size.width(), size.height()), QColor(self.panes[0].theme["bg"]))
            self._paint(painter, size.width(), size.height())
            painter.end()
        elif not self.image().save(path):
            raise OSError(f"cannot write {path}")

    def _save_name(self, title, flt, ext):
        path, _ = QFileDialog.getSaveFileName(self, title, self.settings.value("out", ""), flt)
        if not path:
            return None
        if not os.path.splitext(path)[1]:
            path += ext
        self.settings.setValue("out", os.path.dirname(path))
        return path

    def _try_write(self, path, write):
        if path:
            try:
                write(path)
                self.statusBar().showMessage(f"Saved {path}", 6000)
            except OSError as e:
                self.error("Could not save", str(e))

    def export_image(self):
        self._try_write(self._save_name("Export plots", "PNG image (*.png);;PDF vector graphic (*.pdf)", ".png"), self.save_image)

    def copy_image(self):
        QApplication.clipboard().setImage(self.image())
        self.statusBar().showMessage("Plots copied", 4000)

    def export_data(self):
        self._try_write(self._save_name("Export plotted data", "CSV (*.csv)", ".csv"), self.write_data)

    def write_data(self, path):
        """One x and one y column per curve as plotted, because files may have different time steps."""
        import pandas as pd
        cols = []
        for p, c in self.all_curves():
            x, y = c.xy()
            tag = f"{c.name} | {self.files_label[id(c.ds)]}"
            cols += [pd.Series(x, name=f"x of {tag} [{c.ds.x_unit}]"), pd.Series(y, name=f"{tag} [{c.unit}]")]
        (pd.concat(cols, axis=1) if cols else pd.DataFrame()).to_csv(path, index=False)

    def _table_text(self, sep):
        show = [i for i, n in enumerate(COLS) if not self.table.isColumnHidden(i) and n != "Style"]
        rows = [[COLS[i] for i in show]]
        rows += [[self.table.item(r, i).text() for i in show] for r in range(self.table.rowCount())]
        return "\n".join(sep.join(f'"{v}"' if sep in v else v for v in row) for row in rows) + "\n"

    def export_stats(self):
        self._try_write(self._save_name("Export statistics", "CSV (*.csv)", ".csv"), self.write_stats)

    def write_stats(self, path):
        with open(path, "w", encoding="utf-8-sig") as fh:
            fh.write(self._table_text(","))

    def copy_stats(self):
        QApplication.clipboard().setText(self._table_text("\t"))
        self.statusBar().showMessage("Statistics copied, ready to paste into a spreadsheet", 4000)

    # ------------------------------------------------------------------------- sessions
    def save_session_dialog(self):
        self._try_write(self._save_name("Save session", f"mbsplot session (*{SESSION_EXT})", SESSION_EXT), self.save_session)

    def open_session_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open session", self.settings.value("out", ""),
                                              f"mbsplot session (*{SESSION_EXT})")
        if path:
            self.open_session(path)

    def save_session(self, path):
        idx = {id(d): i for i, d in enumerate(self.ws.datasets)}
        panes = [dict(spectrum=p.spectrum, logy=p.logy, curves=[
            dict(ds=idx[id(c.ds)], name=c.name, slot=c.slot, unit=c.unit, scale=c.scale, scale_text=c.scale_text,
                 offset=c.offset, shift=c.shift, style=c.style, visible=c.visible) for c in p.curves]) for p in self.panes]
        data = dict(format=1, datasets=self.ws.to_dict(os.path.dirname(os.path.abspath(path))), panes=panes,
                    stats=self.range_box.currentIndex(), cursors=self.cursor_x if self.a_cur.isChecked() else None)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, ensure_ascii=False)

    def open_session(self, path):
        """Replaces what is currently open."""
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("format") != 1:
                raise ValueError("unknown session format")
            ws = Workspace()
            made, problems = ws.from_dict(data["datasets"], os.path.dirname(os.path.abspath(path)))
        except (OSError, ValueError, KeyError, TypeError) as e:
            return self.error("Could not open the session", str(e) or type(e).__name__)
        for p in self.panes:
            for c in list(p.curves):
                p.drop(c)
        self.ws = ws
        while len(self.panes) > 1:
            self.remove_pane()
        while len(self.panes) < len(data["panes"]):
            self.add_pane()
        self.files_label = ws.labels()
        for p, d in zip(self.panes, data["panes"]):
            p.spectrum, p.logy = d["spectrum"], d["logy"]
            for k in d["curves"]:
                ds = made[k["ds"]]
                if ds is None or k["name"] not in ds:
                    problems.append(f"{k['name']}: not found")
                    continue
                c = p.add(ds, k["name"])
                for a in ("slot", "unit", "scale", "scale_text", "offset", "shift", "style", "visible"):
                    setattr(c, a, k[a])
        if data["cursors"]:
            self.cursor_x = list(data["cursors"])
        self.a_cur.setChecked(bool(data["cursors"]))
        self.range_box.setCurrentIndex(data["stats"])
        self.active = None
        self.activate(self.panes[0])
        self._relink()
        self._files_changed()
        self._place_cursors()
        self.fit()
        self.report("Session opened with gaps", problems)


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    app = QApplication.instance() or QApplication(["mbsplot"])
    app.setApplicationName("mbsplot")
    pg.setConfigOptions(antialias=True)
    w = MainWindow()
    w.show()
    if argv:
        QTimer.singleShot(0, lambda: w.open_files(argv))
    return app.exec()
