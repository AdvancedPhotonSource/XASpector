"""Fig. 5: using the model to refine a structure, tested on hematite (alpha-Fe2O3).

a: the refinement loop as plain boxes: candidate structure -> prediction -> predicted against target -> adjust the
structure and predict again; the best match is the refined structure, which FEFF can check.
b, c: the change of XANES (b) and EXAFS (c) at -4% and +4% from FEFF and from the model, for the lattice scale (top
row) and the first-shell Fe-O bonds (bottom row). d: the recovered against the true distortion (XANES with the energy
shift fitted, and EXAFS). The bond targets are those with each first-shell O trio at one distance (the
hematite_bond_symmetric analysis); the EXAFS bond recoveries are searched against them with the worked example's saved
model predictions by its estimator (recover). XANES model curves and recoveries are the worked example's
(analyses/refinement/20261122T045903Z/worked_example, SevenNet-Omni features with the RDF); EXAFS model curves and
recoveries are our EXAFS model's, with the RDF and the paths (analyses/refinement_paths), on the same targets.

    python paper/figures/fig5_refinement.py
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import figstyle
import sitedata as SD
from figstyle import OUT, panel_letter
from palette import GREY, GREY_LIGHT, INDIGO, INK, MINUS, RULE, WASH, apply_style

D = SD.D
MM = 1 / 25.4
PART2 = D.SOURCE / "analyses" / "refinement_paths"
WORKED = D.analysis("refinement", "20261122T045903Z") / "worked_example"
BOND = D.analysis("refinement", "20261122T224241Z") / "hematite_bond_symmetric" / "targets.json"
OURS = "B_D_K_pm"

STEM = "fig5"
W, H, HA = 180.0, 117.0, 16.0
K = np.linspace(0.05, 12.0, 240)
COORD = {"s": "Lattice scale", "t": "First-shell Fe–O bonds"}
SIGNALS = (("xanes_shift", "XANES, energy shift fitted", "o", False), ("exafs", "EXAFS", "o", True))  # fill = paths
LIM = 7.6  # the search grids end at +-7%
ARROW, LABEL = GREY, INK
PALE, PALE_INDIGO = WASH, (INDIGO, 0.09)  # our model's box: indigo at 9% alpha (INDIGO_WASH as alpha)


def runs():
    return WORKED, BOND


def recover(grid, model, target):
    """The worked example's estimator: the grid minimum of the error (ties: nearest 1, then smaller), refined by the
    parabola through it and its neighbours when that opens upward and its vertex stays within half a step."""
    r = np.array([np.sum((target - m) ** 2) / np.sum(target ** 2) for m in model])
    ties = np.flatnonzero(r == r.min())
    i = int(min(ties, key=lambda j: (abs(grid[j] - 1), grid[j])))
    x = float(grid[i])
    if i not in (0, len(grid) - 1):
        y0, y1, y2 = r[i - 1], r[i], r[i + 1]
        denom = y0 - 2 * y1 + y2
        if denom > 0 and abs(0.5 * (y0 - y2) / denom) <= 0.5:
            x = float(grid[i] + 0.5 * (grid[i + 1] - grid[i]) * (y0 - y2) / denom)
    return x


def frac(x, y_top, w, h):
    """Figure-fraction rectangle of a box given in mm from the figure's top-left corner."""
    return [x / W, 1 - (y_top + h) / H, w / W, h / H]


def box(ca, x, y, w, h, title, fill):
    """fill: a colour, or (colour, alpha) for a wash of one hue at partial alpha."""
    fc, alpha = fill if isinstance(fill, tuple) else (fill, None)
    ca.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, alpha=alpha, ec="none"))
    if title:
        ca.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=6.6, color=LABEL)


def arrow(ca, x1, y1, x2, y2, color=None, ls="-"):
    ca.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=1.6,head_width=0.9",
                                 mutation_scale=1.6, lw=0.8, color=color or ARROW, ls=ls, shrinkA=0, shrinkB=0))


def panel_a(fig, A, numbers):
    """The refinement loop as plain boxes: candidate structure -> prediction -> predicted against target -> adjust the
    structure and predict again; the best match is the refined structure, which FEFF can check (a step the user may
    take, not one done here). Fig. 1 draws the model's inputs."""
    ca = fig.add_axes(frac(0, 0, W, HA))
    ca.set_xlim(0, W)
    ca.set_ylim(HA, 0)
    ca.axis("off")
    top, hb = 1.5, 7.5  # boxes: top edge and height (mm)
    mid = top + hb / 2
    boxes = [(8.0, 32.0, "Candidate structure", PALE), (52.0, 32.0, "Prediction", PALE_INDIGO),
             (96.0, 32.0, "Predicted vs target", PALE), (148.0, 28.0, "Refined structure", PALE)]
    for x, w, label, fill in boxes:
        box(ca, x, top, w, hb, "", fill)
        ca.text(x + w / 2, mid, label, ha="center", va="center", fontsize=6.6, color=LABEL)
    for (x1, w1, *_), (x2, *_) in zip(boxes, boxes[1:]):
        arrow(ca, x1 + w1 + 0.8, mid, x2 - 0.8, mid)
    ca.text((128.0 + 148.0) / 2, mid - 1.2, "best match", fontsize=6.0, ha="center", va="bottom", color=LABEL)
    ca.text(148.0 + 14.0, top + hb + 1.2, "check with FEFF", fontsize=6.0, ha="center", va="top", color=LABEL)
    yl = top + hb + 4.6
    ca.plot([112.0, 112.0, 24.0], [top + hb + 0.6, yl, yl], color=INDIGO, lw=0.8)  # solid: dashes mean untrained
    arrow(ca, 24.0, yl, 24.0, top + hb + 0.6, color=INDIGO)
    ca.text(68.0, yl - 0.6, "adjust the structure, predict again", fontsize=6.2, ha="center", va="bottom",
            color=INDIGO)
    grid = A["Fe_s_grid"]
    numbers["panel_a_error_predicted_vs_target"] = float(D.error(A["Fe_s_xanes_target1.040"],
                                                                 A["Fe_s_xanes_model"][int(np.argmin(np.abs(grid - 1.0)))]))
    panel_letter(fig, "a", 0.0, H, H)


def scale_bar(ax, xaxis, off, tag):
    """A scale bar in the first spot (from the left, nearest the middle height) that no curve and no -4%/+4% label
    crosses."""
    bar = max(v for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0) if v <= 0.4 * off)
    span = xaxis[-1] - xaxis[0]
    lo, hi = ax.get_ylim()
    curves = [np.asarray(ln.get_ydata()) for ln in ax.lines if len(ln.get_ydata()) == len(xaxis)]
    box_w, pad = 0.15 * span, 0.06 * (hi - lo)
    for fx in np.arange(0.04, 0.85, 0.01):
        xb = xaxis[0] + fx * span
        inside = (xaxis >= xb - 0.01 * span) & (xaxis <= xb + box_w)
        for yc in sorted(np.linspace(lo + bar, hi - bar, 60), key=lambda y: abs(y - 0.5 * off)):
            on_label = fx < 0.16 and any(o - 0.1 * off < yc + bar / 2 and yc - bar / 2 < o + 0.45 * off
                                         for o in (0.0, off))
            if not on_label and all(np.all(np.abs(c[inside] - yc) > bar / 2 + pad) for c in curves):
                ax.plot([xb, xb], [yc - bar / 2, yc + bar / 2], color=INK, lw=1.0, solid_capstyle="butt")
                ax.text(xb + 0.015 * span, yc, f"{bar:g}" + ("" if tag == "xanes" else " Å$^{-2}$"), ha="left",
                        va="center", fontsize=6.2, color=INK)
                ax.set_ylim(lo, hi)
                return
    raise ValueError(f"no clear spot for the scale bar of {tag}")


def panels_bcd(fig, A, summary, rows, numbers):
    energy = SD.xanes_energy("Fe")
    for j, coord in enumerate(("s", "t")):
        y0, hh = (60.0 - 46.0 * j) / H, 34.0 / H
        grid = A[f"Fe_{coord}_grid"]

        def at(x):
            return int(np.argmin(np.abs(grid - x)))
        for tag, xaxis, xlabel, left, width in (("xanes", energy, "Energy (eV)", 0.06, 0.33),
                                                 ("exafs", K, "k (Å$^{-1}$)", 0.45, 0.25)):
            ax = fig.add_axes([left, y0, width, hh])
            model = A[f"Fe_{coord}_{tag}_model"]
            f1, m1 = A[f"Fe_{coord}_{tag}_target1.000"], model[at(1.0)]
            off = 1.25 * max(np.abs(A[f"Fe_{coord}_{tag}_target{x:.3f}"] - f1).max() for x in (0.96, 1.04))
            for x in (0.96, 1.04):
                o = off if x > 1 else 0.0
                ax.axhline(o, color=GREY_LIGHT, lw=0.5, ls=(0, (1, 1.5)))
                ax.text(xaxis[0], o + 0.06 * off, f"{MINUS}4%" if x < 1 else "+4%", ha="left", va="bottom",
                        fontsize=6.4, color=GREY)
                dm = model[at(x)] - m1
                df = A[f"Fe_{coord}_{tag}_target{x:.3f}"] - f1
                ax.plot(xaxis, dm + o, color=INDIGO, lw=0.9)
                ax.plot(xaxis, df + o, color=INK, lw=0.9)
                numbers["forward"][f"{coord}|{tag}|{x:.2f}"] = {
                    "cosine": float(dm @ df / np.linalg.norm(dm) / np.linalg.norm(df)),
                    "size_ratio": float(np.linalg.norm(dm) / np.linalg.norm(df))}
            scale_bar(ax, xaxis, off, tag)
            ax.set_yticks([])
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Change in XANES" if tag == "xanes" else "Change in $k^2\\chi$")
            if j == 0:
                ax.set_title("XANES" if tag == "xanes" else "EXAFS", fontsize=7, pad=3, fontweight="bold")
        fig.text(0.005, y0 + hh / 2, COORD[coord], rotation=90, ha="left", va="center", fontsize=7, fontweight="bold")
        cx = fig.add_axes([0.77, y0, 0.2, hh])
        cx.plot([-LIM, LIM], [-LIM, LIM], color=GREY_LIGHT, lw=0.6, ls=(0, (1, 1.5)))
        for edge in (-7, 7):
            cx.axhline(edge, color=RULE, lw=0.6)
        for sig in ("xanes_shift", "exafs", "xanes"):  # the search without a shift is reported, not drawn
            sel = sorted((r for r in rows if r["coordinate"] == coord and r["signal"] == sig),
                         key=lambda r: float(r["x_true"]))
            xt = np.array([100 * (float(r["x_true"]) - 1) for r in sel])
            xh = np.array([100 * (float(r["x_hat"]) - 1) for r in sel])
            for s, _, marker, filled in SIGNALS:
                if s == sig:
                    cx.plot(xt, xh, ls="", marker=marker, ms=3.4, mew=0.7, color=INDIGO,
                            mfc=INDIGO if filled else "white")
            v = {} if sig == "exafs" else summary["verdicts"][f"Fe|{coord}|{sig}"]
            numbers["recovery"][f"{coord}|{sig}"] = {
                "verdict": v.get("verdict"), "coverage": v.get("coverage"),
                "median_abs_error_points": float(np.median(np.abs(xh - xt)[~np.isclose(xt, 0.0)]))}
        cx.set_xlim(-LIM, LIM)
        cx.set_ylim(-LIM, LIM)
        cx.set_xticks([-6, -3, 0, 3, 6])
        cx.set_yticks([-6, -3, 0, 3, 6])
        cx.set_xlabel("True distortion (%)")
        cx.set_ylabel("Recovered (%)")
        if j == 0:
            cx.set_title("Recovered distortion", fontsize=7, pad=3, fontweight="bold")
    handles = [Line2D([], [], color=INK, lw=0.9, label="FEFF"),
               Line2D([], [], color=INDIGO, lw=0.9, label="predicted")]
    handles += [Line2D([], [], ls="", marker=m, ms=3.4, mew=0.7, color=INDIGO, mfc=INDIGO if f else "white",
                       label=label) for _, label, m, f in SIGNALS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.6, frameon=False,
               handletextpad=0.4, columnspacing=1.8)
    for letter, x in zip("bcd", (0.035 * W, 0.425 * W, 0.735 * W)):
        panel_letter(fig, letter, x, H - HA - 2.0, H)


def main():
    apply_style()
    run, bond_targets = runs()
    summary = json.loads((run / "summary.json").read_text())
    if not summary.get("complete"):
        raise ValueError("the worked example is not complete")
    with np.load(run / "arrays.npz") as z:
        A = {k: z[k] for k in z.files}
    for name, chi in json.loads(bond_targets.read_text()).items():  # keys exafs_Fe_t<x>
        A[f"Fe_t_exafs_target{float(name.rsplit('t', 1)[1]):.3f}"] = np.asarray(chi, np.float64)
    rows = [r for r in csv.DictReader((run / "recovery.csv").open()) if r["material"] == "Fe"]
    numbers = {"forward": {}, "recovery": {}, "exafs_recovered": {}}
    with np.load(PART2 / "arrays.npz") as z:
        P = {k: z[k] for k in z.files}
    saved = json.loads((PART2 / "recovery.json").read_text())["recovery"].get(OURS, {})
    for c in ("s", "t"):  # the EXAFS analysis's grid, on the worked example's
        grid = A[f"Fe_{c}_grid"]
        idx = [int(np.argmin(np.abs(grid - x))) for x in P[f"Fe_{c}_grid"]]
        if not np.allclose(grid[idx], P[f"Fe_{c}_grid"], atol=1e-9):
            raise ValueError(f"the EXAFS analysis's {c} grid is not on the worked example's")
        for key in [k for k in A if k.startswith(f"Fe_{c}_") and k.endswith("_model") and len(A[k]) == len(grid)]:
            A[key] = A[key][idx]
        A[f"Fe_{c}_grid"] = P[f"Fe_{c}_grid"]
        A[f"Fe_{c}_exafs_model"] = P[f"Fe_{c}_exafs_model_{OURS}"]
        for k in [k for k in P if k.startswith(f"Fe_{c}_exafs_target")]:
            if not np.allclose(P[k], A[k], rtol=0, atol=1e-9):
                raise ValueError(f"the EXAFS analysis's target {k} differs from the figure's")
    for r in rows:
        if r["signal"] == "exafs":
            c, xt = r["coordinate"], float(r["x_true"])
            x = recover(A[f"Fe_{c}_grid"], A[f"Fe_{c}_exafs_model"], A[f"Fe_{c}_exafs_target{xt:.3f}"])
            if saved and abs(saved[f"{c}{xt:.3f}"]["recovered"] - x) > 1e-9:  # the analysis's own recovery, a 2nd route
                raise ValueError(f"recovery of {c}{xt:.3f}: {x} here, {saved[f'{c}{xt:.3f}']['recovered']} saved")
            r["x_hat"] = str(x)
            numbers["exafs_recovered"][f"{c}{xt:.3f}"] = x
    fig = plt.figure(figsize=(W * MM, H * MM))
    panel_a(fig, A, numbers)
    panels_bcd(fig, A, summary, rows, numbers)
    figstyle.save(fig, STEM)
    (OUT / f"{STEM}.numbers.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n")
    return numbers


if __name__ == "__main__":
    main()
