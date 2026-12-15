"""
build_notebooks.py - writes the .ipynb files from the sources in _build/ (edit those, not the notebooks).

    python build_notebooks.py               # write all notebooks
    python build_notebooks.py --execute     # write and run all (outputs stored in the notebooks)
    python build_notebooks.py --execute 03  # only notebook 03

A source _build/nbXX.py defines NAME (file name without .ipynb) and CELLS, a list of ("md", text) / ("code", text).
"""
import os
import sys
import glob
import importlib.util
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build(path, execute):
    m = load(path)
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, text in m.CELLS:
        text = text.strip("\n")
        nb.cells.append(nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text))
    out = os.path.join(HERE, m.NAME + ".ipynb")
    if execute:
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
    nbformat.write(nb, out)
    print("wrote", os.path.basename(out), "(executed)" if execute else "")


if __name__ == "__main__":
    args = sys.argv[1:]
    execute = "--execute" in args
    only = [a for a in args if not a.startswith("--")]
    for p in sorted(glob.glob(os.path.join(HERE, "_build", "nb*.py"))):
        if only and not any(os.path.basename(p).startswith(f"nb{o}") for o in only):
            continue
        build(p, execute)
