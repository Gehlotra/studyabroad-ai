"""Shared chart style so every chart in the report looks the same."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})

YEAR = 2025
WINDOW_ORDER = ["Aug", "Sep", "Oct", "Nov", "Dec"]


def window_of(date_series):
    """Map a date to its month window name (Aug..Dec)."""
    import pandas as pd
    d = pd.to_datetime(date_series)
    return d.dt.month.map({8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"})


def load():
    import pandas as pd
    s = pd.read_csv(DATA / "students.csv")
    p = pd.read_csv(DATA / "programs.csv")
    i = pd.read_csv(DATA / "interactions.csv")
    i["WINDOW"] = window_of(i["DATE"])
    return s, p, i
