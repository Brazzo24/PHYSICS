"""mbsplot: load result files, browse channels, plot and compare."""
from .calc import spectrum, stats
from .data import Dataset, load

__version__ = "1.0.0"
__all__ = ["load", "stats", "spectrum", "Dataset"]
