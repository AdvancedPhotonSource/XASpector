"""Helpers shared by the figures: the print width, the output folder, the export, panel letters and percent labels.
Colours, markers, line styles and the Matplotlib style live in palette.py: one colour per family of inputs; a
filled marker or bar has the scattering paths, a hollow one has not; a dashed line is a model with untrained weights,
a dotted one the broad RDF."""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from palette import GREY_LIGHT, MINUS  # noqa: E402

WIDTH_MM = 180.0  # double column
OUT = Path(os.environ.get("XASPECTOR_BUILD", Path(__file__).resolve().parents[1] / "build")) / "figures"


def pct(v: float, signed: bool = True) -> str:
    """Percent with a true minus sign."""
    s = f"{abs(v):.0f}"
    if not signed or round(v) == 0:
        return s
    return (MINUS if v < 0 else "+") + s


def zero_line(ax, axis="x", **kw):
    line = ax.axvline if axis == "x" else ax.axhline
    line(0.0, color=GREY_LIGHT, lw=0.6, zorder=1, **kw)


def panel_letter(fig, letter, x_mm, y_mm, h_mm):
    """Bold panel letter with its top-left corner at (x_mm, y_mm) from the figure's bottom-left."""
    fig.text(x_mm / WIDTH_MM, y_mm / h_mm, letter, fontsize=8, fontweight="bold", ha="left", va="top")


def save(fig, stem, width_mm=WIDTH_MM):
    """Write <stem>.pdf (the file the manuscript includes) and a PNG to look at; returns the files and the size."""
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fmt in ("pdf", "png"):
        path = OUT / f"{stem}.{fmt}"
        fig.savefig(path, dpi=300 if fmt == "png" else None)
        outputs.append(str(path))
    w, h = fig.get_size_inches()
    plt.close(fig)
    return {"outputs": outputs, "size_mm": [round(w * 25.4, 1), round(h * 25.4, 1)]}
