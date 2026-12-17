"""Reading result files into datasets. No GUI imports here, so this is usable in notebooks.

    from mbsplot import load
    ds = load("run.csv")[0]
    ds["Chain.tau"], ds.unit("Chain.tau"), ds.x, ds.df
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

CSV_EXT = {".csv", ".txt", ".tsv", ".dat", ".asc"}
EXTENSIONS = sorted(CSV_EXT | {".xlsx", ".xlsm", ".mat", ".npz"})

# ----------------------------------------------------------------------------- units
_SUFFIX_UNITS = {u: u for u in (
    "Hz kHz rpm deg rad MPa GPa Pa kPa bar mbar Nm kNm Nmm N kN mm um m s ms us kg J kJ W kW "
    "K degC kmh mps").split()}
_SUFFIX_UNITS.update({"pct": "%", "m2": "m²", "m3": "m³", "kmh": "km/h", "mps": "m/s", "um": "µm", "degC": "°C"})
_TIME_NAMES = {"time", "t", "zeit"}


def split_unit(header: str) -> tuple[str, str]:
    """'Force [N]' -> ('Force', 'N');  'tau_max_MPa' -> ('tau_max_MPa', 'MPa')."""
    h = header.strip()
    m = re.match(r"^(.*\S)\s*\[([^\[\]]*)\]$", h) or re.match(r"^(.*\S)\s+\(([^()]*)\)$", h)
    if m and not re.fullmatch(r"[\d,\s]*", m.group(2)):        # phi[3] is an index, not a unit
        return m.group(1).strip(), m.group(2).strip()
    last = h.split(".")[-1]
    tail = last.rsplit("_", 1)[-1]
    if tail in _SUFFIX_UNITS and ("_" in last or tail in ("ms", "us", "rpm", "deg", "rad", "Hz")):
        return h, _SUFFIX_UNITS[tail]
    if h.lower() in _TIME_NAMES:
        return h, "s"                                           # Modelica / Python convention
    return h, ""


def tree_path(name: str) -> list[str]:
    """Hierarchy for the browser: 'der(a.b.x)' -> ['a','b','der(x)'], 'w[3]' -> ['w','w[3]']."""
    m = re.fullmatch(r"der\((.+)\)", name)
    parts, buf, depth = [], "", 0
    for ch in (m.group(1) if m else name):
        depth += (ch in "([") - (ch in ")]")
        if ch in "./" and depth <= 0 and buf.strip():
            parts.append(buf.strip())
            buf = ""
        else:
            buf += ch
    parts.append(buf.strip() or name)
    if any(re.match(r"\d", p) for p in parts[1:]) or " " in name and "/" in name:
        parts = [m.group(1) if m else name]                     # 'order_3.5', 'ratio a / b': not a path
    leaf = parts[-1]
    if re.fullmatch(r".+\[[\d,\s]+\]", leaf):
        parts.insert(-1, leaf[:leaf.rindex("[")])
    if m:
        parts[-1] = f"der({parts[-1]})"
    return parts


# ----------------------------------------------------------------------------- dataset
@dataclass
class Channel:
    name: str
    unit: str = ""
    description: str = ""
    values: np.ndarray | None = None
    loader: Callable[[], np.ndarray] | None = None
    recipe: dict | None = None                                   # set for calculated channels

    def get(self) -> np.ndarray:
        return self.values if self.values is not None else self.loader()


@dataclass
class Dataset:
    path: str
    table: str = ""                                              # Excel sheet / array group
    channels: dict[str, Channel] = field(default_factory=dict)
    parameters: dict[str, float] = field(default_factory=dict)   # constants from Modelica .mat files
    splits: list[tuple[str, str]] = field(default_factory=list)
    x_name: str | None = None                                    # None = row number
    length: int = 0
    table_index: int = 0                                         # position in the file, used on reload

    def add(self, name, values=None, unit="", description="", loader=None, recipe=None) -> str:
        base, i = name, 2
        while name in self.channels:
            name, i = f"{base} ({i})", i + 1
        self.channels[name] = Channel(name, unit, description, values, loader, recipe)
        if values is not None and not self.length:
            self.length = len(values)
        return name

    def __getitem__(self, name) -> np.ndarray:
        return self.channels[name].get()

    def __contains__(self, name):
        return name in self.channels

    def unit(self, name) -> str:
        return self.channels[name].unit

    def is_text(self, name) -> bool:
        c = self.channels[name]
        return c.values is not None and c.values.dtype.kind in "OUS"

    @property
    def x(self) -> np.ndarray:
        """Values of the x channel (row number if there is none, or if it holds text)."""
        if self.x_name is None or self.is_text(self.x_name):
            return np.arange(self.length, dtype=float)
        return np.asarray(self[self.x_name], float)

    @property
    def x_unit(self) -> str:
        return self.unit(self.x_name) if self.x_name else ""

    @property
    def df(self) -> pd.DataFrame:
        return pd.DataFrame({n: c.get() for n, c in self.channels.items()})

    @property
    def label(self) -> str:
        s = os.path.basename(self.path)
        if self.table:
            s += f" › {self.table}"
        if self.splits:
            s += " {" + ", ".join(f"{c}={v}" for c, v in self.splits) + "}"
        return s

    def split_values(self, column) -> list[str]:
        return [str(v) for v in pd.unique(pd.Series(self[column]).dropna())]

    def subset(self, column, value) -> "Dataset":
        """Rows where column == value, as a dataset of its own (for long-format result tables)."""
        col = np.array([str(v) for v in self[column]])
        mask = col == str(value)
        out = Dataset(self.path, self.table, splits=self.splits + [(column, str(value))], length=int(mask.sum()))
        for n, c in self.channels.items():
            if n != column and c.recipe is None:
                out.add(n, np.asarray(c.get())[mask], c.unit, c.description)
        out.x_name = guess_x(out)
        return out


def guess_x(ds: Dataset) -> str | None:
    """Time first, then angle / speed / frequency, then row labels or the first column. Never runs backwards."""
    num = [n for n in ds.channels if not ds.is_text(n)]

    def rising(n):
        y = np.asarray(ds[n], float)
        return len(y) > 1 and np.isfinite(y).all() and (np.diff(y) >= 0).all() and y[-1] > y[0]

    for pat in (r"((?i:time|zeit)|t|ms)", r"(?i:time|zeit)[ _].*", r"(?i:(theta|phi|crank_?angle|angle|kw)(_deg|_rad)?)",
                r"((?i:rpm|speed)|n)", r"f(_?vals)?|(?i:freq(uency)?(_hz)?)"):
        for n in num:
            if re.fullmatch(pat, n.strip()) and rising(n):
                return n
    first = next(iter(ds.channels))
    if ds.is_text(first) and ds.length <= 60 and len(set(ds[first])) == ds.length:
        return first                                              # table with row labels
    return num[0] if num and num[0] == next(iter(ds.channels)) and rising(num[0]) else None


# ----------------------------------------------------------------------------- text files
_NUM = re.compile(r"[+-]?(\d+([.]\d*)?|[.]\d+)([eEdD][+-]?\d+)?$")
_NUM_COMMA = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$")
_BLANKS = {"", "-", "--", "nan", "n/a", "na", "inf", "-inf", "null"}


def _is_num(s, comma):
    s = s.strip()
    return bool((_NUM_COMMA if comma else _NUM).match(s))


def _fields(line, delim):
    if delim == " ":
        return line.split()
    return next(csv.reader([line], delimiter=delim), [])


def sniff(path: str) -> dict:
    """Delimiter, decimal sign, header line, unit line and first data line of a text table."""
    with open(path, "rb") as fh:
        raw = fh.read(4)
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    for enc in (enc, "cp1252"):
        try:
            with open(path, encoding=enc, newline=None) as fh:
                lines = [ln.rstrip("\n") for _, ln in zip(range(200), fh)]
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("unknown text encoding")
    if not any(ln.strip() for ln in lines):
        raise ValueError("file is empty")

    best = None
    for delim in (";", "\t", ",", "|", " "):
        rows = [(i, _fields(ln, delim)) for i, ln in enumerate(lines) if ln.strip()]
        tail = rows[len(rows) // 2:]
        counts = [len(r) for _, r in tail]
        ncol = max(set(counts), key=counts.count)
        cells = [c for _, r in tail if len(r) == ncol for c in r if c.strip().lower() not in _BLANKS]
        numeric = sum(_is_num(c, delim != ",") for c in cells) / max(len(cells), 1)
        score = (counts.count(ncol) / len(counts)) * (0.05 + numeric) * (1.0 if ncol > 1 else 0.5)
        if best is None or score > best[0] + 1e-9:
            best = (score, delim, ncol, rows)
    _, delim, ncol, rows = best
    cells = [c.strip() for _, r in rows[len(rows) // 2:] for c in r]
    comma = delim != "," and any(re.fullmatch(r"[+-]?\d*,\d+([eE][+-]?\d+)?", c) for c in cells)

    table = [(i, r) for i, r in rows if len(r) == ncol]
    body = [r for _, r in table[len(table) // 2:]]
    numcol = [sum(_is_num(r[k], comma) for r in body) > 0.5 * len(body) for k in range(ncol)]

    def is_header(r):
        return any(numcol[k] and r[k].strip() and r[k].strip().lower() not in _BLANKS
                   and not _is_num(r[k], comma) for k in range(ncol))

    if not any(numcol):                                           # text-only table: trust the first line
        heads = table[:1]
    else:
        heads = []
        for i, r in table:
            if len(heads) == 3 or not is_header(r):
                break
            heads.append((i, r))
    names = [c.strip().strip('"') for c in heads[0][1]] if heads else [f"col{k + 1}" for k in range(ncol)]
    units = [c.strip().strip("[]()") for c in heads[1][1]] if len(heads) > 1 else [""] * ncol
    start = heads[-1][0] + 1 if heads else table[0][0]
    return dict(sep=r"\s+" if delim == " " else delim, decimal="," if comma else ".",
                names=names, units=units, skiprows=start, encoding=enc)


def _from_frame(path, table, frame, names, units) -> Dataset:
    ds = Dataset(path, table, length=len(frame))
    for k, (head, unit) in enumerate(zip(names, units)):
        s = frame.iloc[:, k]
        if s.isna().all() and not head:
            continue                                              # trailing delimiter
        if not (pd.api.types.is_numeric_dtype(s) and s.dtype != bool):
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().sum() >= 0.5 * max(s.notna().sum(), 1):
                s = num
        if pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(float)
        else:
            v = s.fillna("").astype(str).to_numpy(object)
        name, u = split_unit(head or ("label" if k == 0 else f"col{k + 1}"))
        ds.add(name, v, unit or u)
    return ds


def _load_text(path):
    s = sniff(path)
    names, units = s.pop("names"), s.pop("units")
    frame = pd.read_csv(path, header=None, names=range(len(names)), index_col=False, skip_blank_lines=True,
                        on_bad_lines="skip", low_memory=False, **s)
    if not pd.api.types.is_numeric_dtype(frame[0]):                                # comment lines inside the data
        frame = frame[~frame[0].astype(str).str.lstrip().str.startswith("#")].reset_index(drop=True)
    return [_from_frame(path, "", frame, names, units)]


def _load_excel(path):
    out = []
    for sheet, raw in pd.read_excel(path, sheet_name=None, header=None).items():
        raw = raw.dropna(how="all").dropna(how="all", axis=1).reset_index(drop=True)
        if len(raw) < 2:
            continue
        isnum = raw.map(lambda v: isinstance(v, (int, float, np.number)) and not pd.isna(v))
        numcol = isnum.iloc[len(raw) // 2:].mean() > 0.5
        bad = (~isnum & raw.notna()).loc[:, numcol].any(axis=1)
        # header = block of text rows directly above the first row that is numeric
        first = int(np.argmin(bad.to_numpy())) if numcol.any() and not bad.all() else 1
        head = [str(v).strip() if pd.notna(v) else "" for v in raw.iloc[max(first - 1, 0)]]
        units = [""] * raw.shape[1]
        if first == 0:
            head = [f"col{k + 1}" for k in range(raw.shape[1])]
        elif first >= 2 and all(re.fullmatch(r"\[.*\]|\(.*\)|-?", h) for h in head):
            units = [h.strip("[]()") for h in head]
            head = [str(v).strip() if pd.notna(v) else "" for v in raw.iloc[first - 2]]
        out.append(_from_frame(path, str(sheet), raw.iloc[first:].reset_index(drop=True).infer_objects(), head, units))
    return out


# ----------------------------------------------------------------------------- binary files
def _load_modelica(path, m) -> list[Dataset]:
    """OpenModelica / Dymola trajectory file. Constants go to ds.parameters, not to the channel list."""
    trans = "".join(m["Aclass"][3]).strip("\x00 ").lower() == "bintrans"
    o = (lambda a: a.T) if trans else (lambda a: a)

    def strings(a):
        return ["".join(r).rstrip("\x00 ") for r in o(a)]
    names, descr = strings(m["name"]), strings(m["description"])
    info, d1, d2 = o(m["dataInfo"]), o(m["data_1"]), o(m["data_2"])
    ds = Dataset(path, length=len(d2))
    for n, d, row in zip(names, descr, info):
        block, idx = int(row[0]), int(row[1])
        k, sgn = abs(idx) - 1, (-1.0 if idx < 0 else 1.0)
        if block == 1:
            ds.parameters[n] = float(sgn * d1[0, k])
            continue
        if block == 0:
            k, sgn = 0, 1.0
        u = re.search(r"\[([^\[\]]+)\]\s*$", d)
        unit = u.group(1).split("|")[0].split(":#")[0] if u else split_unit(n)[1]
        ds.add(n, unit=unit, description=d, loader=lambda k=k, s=sgn: s * d2[:, k].astype(float))
    return [ds]


def _from_arrays(path, arrays: dict[str, np.ndarray]) -> list[Dataset]:
    """Group arrays by sample count. 2D/3D arrays become one channel per column: A[0], A[1], ..."""
    arrays = {k: np.squeeze(np.asarray(a)) for k, a in arrays.items()}
    arrays = {k: a for k, a in arrays.items() if a.ndim and a.size > 2 and a.dtype.kind in "fiucb"}
    lengths = {len(a) for a in arrays.values() if a.ndim == 1}
    groups: dict[int, list] = {}
    for name, a in arrays.items():
        hits = [i for i, n in enumerate(a.shape) if n in lengths]
        axis = max(hits or range(a.ndim), key=lambda i: a.shape[i])
        a = np.moveaxis(a, axis, 0)
        cols = [(name, a)] if a.ndim == 1 else [
            (f"{name}[{','.join(map(str, ix))}]", a[(slice(None), *ix)]) for ix in np.ndindex(a.shape[1:])]
        if len(cols) > 1000:
            continue
        for n, v in cols:
            if v.dtype.kind == "c":
                groups.setdefault(len(v), []).extend(
                    [(n + ".abs", np.abs(v), ""), (n + ".phase", np.degrees(np.angle(v)), "deg")])
            else:
                groups.setdefault(len(v), []).append((n, v.astype(float), split_unit(n)[1]))
    out = []
    for n, cols in groups.items():
        roots = {re.split(r"[\[.]", c[0])[0] for c in cols}
        ds = Dataset(path, "" if len(groups) == 1 else (roots.pop() if len(roots) == 1 else f"{n} samples"), length=n)
        for name, v, u in cols:
            ds.add(name, v, u)
        out.append(ds)
    return out


def _load_mat(path):
    import scipy.io as sio
    try:
        m = sio.loadmat(path, chars_as_strings=False)
    except NotImplementedError:
        raise ValueError("MATLAB v7.3 files are not supported; save with '-v7'") from None
    if "Aclass" in m and "dataInfo" in m:
        return _load_modelica(path, m)
    m = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    flat = {}

    def walk(prefix, v):
        if hasattr(v, "_fieldnames"):
            for f in v._fieldnames:
                walk(f"{prefix}.{f}", getattr(v, f))
        elif isinstance(v, np.ndarray):
            flat[prefix] = v
    for k, v in m.items():
        if not k.startswith("__"):
            walk(k, v)
    return _from_arrays(path, flat)


def _load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        arrays = {}
        for k in d.files:
            try:
                arrays[k] = d[k]
            except ValueError:
                pass                                              # pickled objects are skipped on purpose
    return _from_arrays(path, arrays)


def load(path) -> list[Dataset]:
    """Read a file. Returns a list, because Excel sheets and array files can hold several tables."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        out = _load_excel(path)
    elif ext == ".mat":
        out = _load_mat(path)
    elif ext == ".npz":
        out = _load_npz(path)
    elif ext in CSV_EXT:
        out = _load_text(path)
    else:
        raise ValueError(f"file type {ext or '(none)'} is not supported")
    out = [d for d in out if d.channels and d.length]
    if not out:
        raise ValueError("no data columns found")
    for d in out:
        d.x_name = guess_x(d)
    return out
