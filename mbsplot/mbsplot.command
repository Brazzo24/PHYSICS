#!/bin/bash
# Double-click in Finder to start. The first start sets up a private Python environment in .venv (needs internet).
cd "$(dirname "$0")" || exit 1
if ! .venv/bin/python -c "import mbsplot, PySide6, pyqtgraph, scipy, openpyxl" 2>/dev/null; then
    for py in python3 python3.14 python3.13 python3.12 python3.11 python3.10 \
              /opt/homebrew/bin/python3 /usr/local/bin/python3 ~/miniconda3/bin/python ~/anaconda3/bin/python \
              ~/opt/anaconda3/bin/python ~/miniforge3/bin/python /opt/anaconda3/bin/python; do
        "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null && break
        py=""
    done
    if [ -z "$py" ]; then
        echo "Python 3.10 or newer was not found."; read -r -p "Press Enter to close."; exit 1
    fi
    echo "First start: installing with $("$py" --version) ..."
    if ! { "$py" -m venv .venv && .venv/bin/python -m pip install -q -e .; }; then
        echo "The installation failed, see above."; read -r -p "Press Enter to close."; exit 1
    fi
fi
exec .venv/bin/python -m mbsplot "$@"
