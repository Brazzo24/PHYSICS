"""Everything that is loaded: datasets, calculated channels, reload and session files. No GUI imports."""
from __future__ import annotations

import itertools
import os

import numpy as np

from . import calc
from .data import Dataset, load


class Workspace:
    def __init__(self):
        self.datasets: list[Dataset] = []
        self._seq = itertools.count()

    # ---------------------------------------------------------------- files
    def open(self, path) -> list[Dataset]:
        new = load(path)
        for i, d in enumerate(new):
            d.table_index = i
        self.datasets += new
        return new

    def split(self, ds, column) -> list[Dataset]:
        new = [ds.subset(column, v) for v in ds.split_values(column)]
        for d in new:
            d.table_index = ds.table_index
        at = self.datasets.index(ds) + 1
        self.datasets[at:at] = new
        return new

    def remove(self, ds):
        self.datasets = [d for d in self.datasets if d is not ds]

    def labels(self) -> dict[int, str]:
        """Short file labels; parent folders are added until files with equal names can be told apart."""
        out = {id(d): d.label for d in self.datasets}
        for depth in range(1, 6):
            vals = list(out.values())
            clash = [d for d in self.datasets if vals.count(out[id(d)]) > 1]
            if len({d.path for d in clash}) <= 1:
                break
            for d in clash:
                parts = d.path.split(os.sep)
                out[id(d)] = "/".join(parts[-1 - depth:-1]) + "/" + d.label
        return out

    # ---------------------------------------------------------------- calculated channels
    def calculate(self, op, inputs, name, unit="", **params) -> str:
        """inputs: list of (dataset, channel). The result is stored in the first dataset.

        For op='formula' the inputs are a, b, c, ... and x is the x channel of the first dataset.
        Channels of other datasets are interpolated onto that x, so runs with different steps can be combined.
        """
        recipe = dict(op=op, params=params, seq=next(self._seq), inputs=[(d, n, d.x_name) for d, n in inputs])
        values = self._compute(recipe)
        return inputs[0][0].add(name, values, unit, recipe=recipe)

    @staticmethod
    def _xy(ds, name, x_name):
        keep, ds.x_name = ds.x_name, x_name
        try:
            return ds.x, np.asarray(ds[name], float), ds.x_unit
        finally:
            ds.x_name = keep

    def _compute(self, r) -> np.ndarray:
        base = r["inputs"][0][0]
        x, y, unit = self._xy(*r["inputs"][0])
        if r["op"] != "formula":
            return calc.apply(r["op"], x, y, unit, **r["params"])
        var = {"x": x}
        for letter, (ds, name, x_name) in zip("abcdefgh", r["inputs"]):
            xi, yi, _ = self._xy(ds, name, x_name)
            if ds is not base:
                xi, yi = calc._clean(xi, yi)
                calc._need_rising(xi)
                yi = np.interp(x, xi, yi, left=np.nan, right=np.nan)
            var[letter] = yi
        out = np.asarray(calc.evaluate(r["params"]["expr"], var), float)
        return np.full(len(x), float(out)) if out.ndim == 0 else out

    def _recalculate(self, pending) -> list[str]:
        """pending: list of (dataset, name, unit, recipe)."""
        problems = []
        for ds, name, unit, r in sorted(pending, key=lambda p: p[3]["seq"]):
            try:
                ds.add(name, self._compute(r), unit, recipe=r)
            except Exception as e:
                problems.append(f"{name}: {e if isinstance(e, ValueError) else 'input channel is missing'}")
        return problems

    # ---------------------------------------------------------------- reload and sessions
    @staticmethod
    def _resolve(path, table, index, splits, cache) -> Dataset:
        if path not in cache:
            cache[path] = load(path)
        tables = cache[path]
        hit = [d for d in tables if d.table == table] or tables[index:index + 1]
        if not hit:
            raise ValueError(f"table {table!r} is no longer in the file")
        ds = hit[0]
        for c, v in splits:
            ds = ds.subset(c, v)
        if not ds.length:
            raise ValueError("no rows left for this split")
        return ds

    def reload(self) -> list[str]:
        """Read all files again and recompute calculated channels. Dataset objects stay the same."""
        problems, pending, cache = [], [], {}
        for ds in self.datasets:
            try:
                new = self._resolve(ds.path, ds.table, ds.table_index, ds.splits, cache)
            except Exception as e:
                problems.append(f"{ds.label}: {e} (old data kept)")
                continue
            pending += [(ds, n, c.unit, c.recipe) for n, c in ds.channels.items() if c.recipe]
            # copy the dict: two datasets may come from the same cached table
            ds.channels, ds.parameters, ds.length = dict(new.channels), new.parameters, new.length
        problems += self._recalculate(pending)
        for ds in self.datasets:
            if ds.x_name is not None and ds.x_name not in ds:
                problems.append(f"{ds.label}: x channel {ds.x_name} is gone, using the row number")
                ds.x_name = None
        return problems

    def to_dict(self, folder) -> list[dict]:
        index = {id(d): i for i, d in enumerate(self.datasets)}
        out = []
        for d in self.datasets:
            calcs = []
            for n, c in d.channels.items():
                if c.recipe and all(id(i[0]) in index for i in c.recipe["inputs"]):
                    calcs.append(dict(name=n, unit=c.unit, op=c.recipe["op"], params=c.recipe["params"],
                                      seq=c.recipe["seq"], inputs=[[index[id(i)], n_, x] for i, n_, x in c.recipe["inputs"]]))
            try:
                rel = os.path.relpath(d.path, folder)
            except ValueError:                                     # other drive on Windows
                rel = d.path
            out.append(dict(path=d.path, relpath=rel, table=d.table, table_index=d.table_index,
                            splits=[list(s) for s in d.splits], x=d.x_name, calculated=calcs))
        return out

    def from_dict(self, items, folder) -> tuple[list[Dataset | None], list[str]]:
        """Add the datasets of a session. Returns one entry per item (None = could not be read) and problems."""
        out, problems, cache = [], [], {}
        for it in items:
            path = os.path.normpath(os.path.join(folder, it["relpath"]))
            if not os.path.exists(path):
                path = it["path"]
            try:
                src = self._resolve(path, it["table"], it["table_index"], [tuple(s) for s in it["splits"]], cache)
                ds = Dataset(src.path, src.table, dict(src.channels), src.parameters, list(src.splits), None, src.length)
                ds.table_index = it["table_index"]
                out.append(ds)
            except Exception as e:
                problems.append(f"{os.path.basename(path)}: {e}")
                out.append(None)
        pending = []
        for ds, it in zip(out, items):
            for c in it["calculated"] if ds else []:
                srcs = [(out[i], n, x) for i, n, x in c["inputs"]]
                if any(s[0] is None for s in srcs):
                    problems.append(f"{c['name']}: input file is missing")
                    continue
                pending.append((ds, c["name"], c["unit"], dict(op=c["op"], params=c["params"], seq=c["seq"], inputs=srcs)))
        problems += self._recalculate(pending)
        for p in sorted(pending, key=lambda p: p[3]["seq"]):
            p[3]["seq"] = next(self._seq)
        for ds, it in zip(out, items):
            if ds:
                ds.x_name = it["x"] if it["x"] in ds else None
                self.datasets.append(ds)
        return out, problems
