# mbsplot

Load result files, tick channels in a tree, plot and compare them.

## Start

Double-click `mbsplot.command` (macOS). The first start installs everything into `.venv` and takes a minute or two.

Or by hand, with Python 3.10 or newer:

```
cd ~/CODE/mbsplot
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/mbsplot                              # or: .venv/bin/mbsplot run1.csv run2.csv
```

## Basics

| To do this | Do that |
|---|---|
| Open files | **Open**, or drop files onto the window |
| Plot a channel | tick it, double-click it, or drag it onto a plot |
| Find a channel | type in the filter: `chain tau` finds names with both words |
| Compare two runs | open both files, right-click a channel → **Plot from all files** |
| Quantities of different size | **Add plot**: plots are stacked and zoom together. Ticked channels go to the marked plot |
| Plot over another channel (XY, orbit, hysteresis) | right-click → **Use as X axis** |
| Scale, shift, change units | edit *Scale*, *Offset*, *X shift*, *Unit* in the table. `60/(2*pi)` works too |
| Mean, RMS, min, max ... | in the table; choose full data, visible range or between the cursors |
| Frequency content | **Spectrum** switches the marked plot. Time gives Hz, crank angle in degrees gives orders |
| Filter, derivative, integral, moving RMS, rad/s → rpm | right-click → **Calculate** |
| Difference of two runs | select both channels → **Calculate** → **Formula**, `a - b` |
| Sweep tables (one row per case) | right-click the case column → **Split file by this column** |
| Simulation was run again | **Reload**: curves and calculated channels stay |
| Keep a setup | File → **Save session** |
| Use it in a report | File → **Export** (PNG, PDF, CSV) or copy to the clipboard |

Mouse: wheel zooms (over an axis: only that axis), drag pans, or draws a zoom box with **Box zoom** (Z). **Fit** (F).

## Files

| Type | Notes |
|---|---|
| `.csv .txt .tsv .dat .asc` | separator, decimal comma, header, unit row, leading text and `#` comments are detected |
| `.mat` | OpenModelica / Dymola results, and plain MATLAB arrays (not v7.3) |
| `.npz` | one table per sample count; complex arrays become `.abs` and `.phase` |
| `.xlsx` | one table per sheet |

Units are taken from `Name [unit]`, `Name (unit)`, a unit row, the Modelica description, or an ending such as
`_MPa`, `_Hz`, `_rpm`. A channel called `time` or `t` is taken as seconds. Modelica names such as `mesh1.F_n` form the tree.
Modelica parameters (constants) are not listed as channels; in Python they are in `ds.parameters`.

## How the numbers are calculated

* **Uniform steps:** plain sample statistics, the same as pandas. *RMS* includes the mean; *RMS (AC)* is the RMS around
  the mean, the standard deviation with `ddof=0`.
* **Variable steps** (solver output): rows are weighted by their step size. A plain average would overrate the phases in
  which the solver took small steps. The column *Basis* says which of the two was used.
* **Spectrum:** peak amplitude, single-sided, Hann window, mean removed, over the range chosen for the statistics.
  Variable-step data is first interpolated to a uniform grid. A peak between two frequency lines reads up to 15 % low.
* **Low-pass / high-pass:** 4th-order Butterworth run forward and backward: no phase shift, −6 dB at the cut-off.
* **Calculated channels** use the original data, without the scale and offset of the table.

## In a notebook

```python
from mbsplot import load, stats, spectrum
ds = load("TipIn_python.csv")[0]
ds.df                                              # pandas DataFrame
stats(ds.x, ds["tau_Chain"], (1.2, 1.9))           # {'mean': ..., 'rms': ..., 'rms_ac': ..., ...}
f, amp, unit = spectrum(ds.x, ds["tau_Chain"], (1.2, 1.9), ds.x_unit)
```

## Code

`data.py` readers · `calc.py` statistics, filters, spectrum, formulas · `workspace.py` calculated channels, reload, sessions
· `app.py` window. Tests: `.venv/bin/pip install pytest && .venv/bin/python -m pytest`

A new file type needs one function in `data.py` that returns `Dataset` objects, plus a line in `load()`.
