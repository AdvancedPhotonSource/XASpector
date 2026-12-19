"""Fig. 6: from simulated to measured spectra, on the 63 measured standards whose materials are absent from training
(Ti, Fe, Co, Ni, Cu).

Every prediction is aligned to the measured spectrum by a calibration fitted on the same element's other standards
(held out), as the saved scoring analyses did. a: each predictor's pooled error relative to the measured mean (the
mean of the element's other standards), with 95% intervals from the scoring summaries: XANES, pretrained and untrained
SevenNet-Omni features with the RDF (analyses/measured/20261101T203327Z/measured_xanes_score_v6, matched population,
primary group); EXAFS, FEFF10, features alone, features with the RDF and the paths, the RDF with the paths
(analyses/measured_paths/measured_exafs_score_paths, primary group). b: the EXAFS models' mean error against FEFF, on
the crystal test sites of the same five metals and on the standards' structures (three-seed mean predictions,
analyses/measured_paths/predict_standards_paths against analyses/measured/20261023T145725Z/standards_exafs_feff).
c: every standard's error with our model against the measured mean's. The figure has no examples row: the example rule
fixed before the result (example_rule) selects fewer than three elements, which main() checks.

    python paper/figures/fig6_measured.py
"""
import csv
import json
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import pathmodel as PM
import sitedata as S
from figstyle import OUT, WIDTH_MM, panel_letter, pct, save, zero_line
from palette import BLUE, GREEN, GREY, GREY_LIGHT, INDIGO, INK, LINE_ALPHA, UNTRAINED_LS, apply_style

MM = 1 / 25.4
STEM = "fig6"
D = S.D
XRUN = D.analysis("measured", "20261101T203327Z") / "measured_xanes_score_v6"
ERUN = D.SOURCE / "analyses" / "measured_paths" / "measured_exafs_score_paths"
STANDARD_PREDICTIONS = D.SOURCE / "analyses" / "measured_paths" / "predict_standards_paths"
STANDARD_FEFF = D.analysis("measured", "20261023T145725Z") / "standards_exafs_feff" / "feff.npz"
EXAFS_OURS = "B_D_K_pm"  # the standards.csv column stem of our model's EXAFS
PRIMARY = ("absent", "released_test")
FIVE = ("Ti", "Fe", "Co", "Ni", "Cu")
# Pretrained or untrained (dashed) weights indigo, features alone light blue, the RDF without the features light
# green, FEFF ink; a filled marker has the paths, a hollow one has not; intervals at LINE_ALPHA under full-colour
# markers; values grey.
DASH = UNTRAINED_LS
COLORS = {"B_D": INDIGO, "B0_D": INDIGO, "FEFF10": INK, "frozen readout": BLUE, "features + distances": INDIGO,
          "distances alone": GREEN}
SHAPES = {"FEFF10": "x", "distances alone": "s"}
LABELS = {"B_D": "pretrained features + RDF", "B0_D": "untrained features + RDF", "FEFF10": "FEFF calculation",
          "frozen readout": "features alone", "features + distances": "features + RDF + paths",
          "distances alone": "RDF + paths"}
HOLLOW = ("frozen readout", "B_D", "B0_D")
DASHED = ("B0_D",)


def measured_exafs():
    """Each EXAFS predictor's pooled error relative to the measured mean (%, 95% interval) on the primary standards."""
    c = json.loads((ERUN / "summary.json").read_text())["readings"]["primary"]["contrasts"]
    keys = {"FEFF10": "F_vs_M", "frozen readout": "B_r_pm_vs_M", "features + distances": "B_D_K_pm_vs_M",
            "distances alone": "D_K_pm_vs_M"}
    return {k: (100 * c[v]["delta"], 100 * c[v]["ci95"][0], 100 * c[v]["ci95"][1]) for k, v in keys.items()}


def vs_feff_of_standards():
    """Mean EXAFS error against FEFF over the absorbing sites (named <standard>|<site>) of the primary standards,
    three-seed mean predictions."""
    kept = {r["name"] for r in table(ERUN)}
    with np.load(STANDARD_FEFF, allow_pickle=False) as f:
        row = {n: i for i, n in enumerate(f["name"].astype(str))}
        feff = np.asarray(f["k2chi"], np.float64)
    out = {}
    for key, model in (("frozen readout", "B_r"), ("features + distances", "B_D_K")):
        preds, names = [], None
        for seed in S.SEEDS:
            with np.load(STANDARD_PREDICTIONS / model / f"predictions_standards_seed{seed}.npz") as d:
                n = d["name"].astype(str)
                assert names is None or np.array_equal(n, names), f"{model}: seeds list the sites in different orders"
                names = n
                preds.append(np.asarray(d["y_pred"], np.float64))
        on = np.array(["|".join(n.split("|")[:2]) in kept for n in names])
        out[key] = float(D.error(feff[[row[n] for n in names[on]]], np.mean(preds, axis=0)[on]).mean())
        out["sites"] = int(on.sum())
    return out


def axes_mm(fig, x, y, w, h, h_mm):
    return fig.add_axes([x / WIDTH_MM, y / h_mm, w / WIDTH_MM, h / h_mm])


@lru_cache(None)
def table(run):
    rows = list(csv.DictReader(open(run / "standards.csv")))
    if run == XRUN:
        rows = [r for r in rows if r["population"] == "matched"]
    return [r for r in rows if r["group"] in PRIMARY and r.get("eligible", "True") == "True"]


def readings():
    """The XANES scoring's readings: matched population, primary group."""
    summary = json.loads((XRUN / "summary.json").read_text())
    return summary["readings"]["matched_primary"]


def example_rule():
    """Elements with an example: a standard qualifies if our model's error on its measured XANES is at most the 75th
    percentile of its errors on the simulated test sites and at most half the measured mean's."""
    p75 = float(np.percentile(S.site_error("B_D", "XANES"), 75))
    ok = [r for r in table(XRUN) if float(r["B_D_R"]) <= p75 and float(r["B_D_R"]) <= 0.5 * float(r["M_R"])]
    return {"p75_test_sites": p75, "qualifying": len(ok), "elements_qualifying": sorted({r["element"] for r in ok})}


def forest(ax, entries, title, last):
    zero_line(ax)
    keys = list(entries)
    for i, key in enumerate(keys):
        yv = len(keys) - 1 - i
        v, lo, hi = entries[key]
        c = COLORS[key]
        fmt = SHAPES.get(key, "o")
        ebar = ax.errorbar(v, yv, xerr=[[v - lo], [hi - v]], fmt=fmt, ms=3.6 if fmt != "x" else 4.0,
                           mfc="white" if key in HOLLOW else c, mec=c, mew=0.8 if fmt != "x" else 1.1,
                           ecolor=to_rgba(c, LINE_ALPHA),
                           elinewidth=0.7, capsize=0, zorder=4)
        if key in DASHED:  # our model with untrained weights: its interval dashed
            ebar[2][0].set_linestyle(DASH)
        side = (lo, -2.5, "right") if v < 0 else (hi, 2.5, "left")
        ax.annotate(pct(v), (side[0], yv), xytext=(side[1], 0), textcoords="offset points", ha=side[2], va="center",
                    color=GREY)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([LABELS[k_] for k_ in keys][::-1])
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_xlim(-72, 48)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_xticklabels([pct(-40), pct(-20), "0", pct(20), pct(40)] if last else [])
    ax.set_title(title, pad=2, loc="left")


def test_site_means():
    """Mean EXAFS error against FEFF over the crystal test sites of the five metals the standards hold."""
    names = S.labels("EXAFS")[0]
    keep = np.isin(S.metal_of(names), FIVE)
    plain, ours = "B_r@pm", PM.OURS["EXAFS"]
    return {"frozen readout": float(S.site_error(plain, "EXAFS")[keep].mean()),
            "features + distances": float(S.site_error(ours, "EXAFS")[keep].mean()), "sites": int(keep.sum())}


def summary(fig, h_mm, letters):
    c6 = readings()["contrasts"]
    xanes = {k: (100 * c6[f"{k}_vs_M"]["delta"], 100 * c6[f"{k}_vs_M"]["ci95"][0], 100 * c6[f"{k}_vs_M"]["ci95"][1])
             for k in ("B_D", "B0_D")}
    a = axes_mm(fig, 40.0, 28.0, 42.0, 7.0, h_mm)
    forest(a, xanes, "XANES", False)
    b = axes_mm(fig, 40.0, 9.0, 42.0, 14.0, h_mm)
    forest(b, measured_exafs(), "EXAFS", True)
    b.set_xlabel("Error vs measured mean (%)")

    tests = test_site_means()
    c = axes_mm(fig, 98.0, 9.0, 28.0, 26.0, h_mm)
    x = np.arange(2)
    for dx, key, color, face in ((-0.18, "frozen readout", BLUE, "white"),
                                 (0.18, "features + distances", INDIGO, INDIGO)):
        vals = [tests[key], vs_feff_of_standards()[key]]
        c.bar(x + dx, vals, width=0.34, color=face, edgecolor=color, lw=0.8, zorder=3)
        for xi, v in zip(x + dx, vals):
            c.annotate(f"{v:.2f}", (xi, v), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                       color=GREY)
    c.set_xticks(x)
    c.set_xticklabels(["test sites", "standards"])
    tallest = max(max(tests[k], vs_feff_of_standards()[k]) for k in ("frozen readout", "features + distances"))
    c.set_ylim(0, max(1.16, 1.75 * tallest))  # room for the legend above the tallest bar's label
    c.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    c.set_ylabel("EXAFS error vs FEFF")
    c.legend(handles=[Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=BLUE, lw=0.8, label="features alone"),
                      Rectangle((0, 0), 1, 1, facecolor=INDIGO, edgecolor=INDIGO, lw=0.8, label=LABELS["features + distances"])],
             loc="upper left", frameon=False, handlelength=1.0, handletextpad=0.4, borderaxespad=0.0)

    d = axes_mm(fig, 144.0, 9.0, 34.0, 26.0, h_mm)
    for run, marker, face in ((XRUN, "o", "white"), (ERUN, "o", INDIGO)):
        rows = table(run)
        rm = np.array([float(r["M_R"]) for r in rows])
        rp = np.array([float(r["B_D_R" if run == XRUN else f"{EXAFS_OURS}_R"]) for r in rows])
        d.scatter(rm, rp, s=7, marker=marker, color=face, edgecolor=INDIGO, linewidth=0.5, alpha=0.9, zorder=3)
    d.plot([2e-3, 5], [2e-3, 5], color=GREY_LIGHT, lw=0.6, zorder=1)
    d.set_xscale("log")
    d.set_yscale("log")
    d.set_xlim(2e-3, 5)
    d.set_ylim(2e-3, 5)
    d.set_xlabel("ε, measured mean")
    d.set_ylabel("ε, predicted")
    d.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=INDIGO, mew=0.5, label="XANES"),
                      Line2D([], [], ls="none", marker="o", ms=3.2, mfc=INDIGO, mec=INDIGO, mew=0.5, label="EXAFS")],
             loc="upper left", frameon=False, handletextpad=0.1, borderaxespad=0.2, labelspacing=0.3)
    for letter, xl in zip(letters, (1, 88, 134)):
        panel_letter(fig, letter, xl, 41, h_mm)
    return tests


def main():
    apply_style()
    rule = example_rule()
    if len(rule["elements_qualifying"]) >= 3:
        raise ValueError(f"the example rule selects {rule['elements_qualifying']}: the figure would carry an examples "
                         "row, which the source data cannot draw (no measured spectra)")
    h_mm = 46.0
    fig = plt.figure(figsize=(WIDTH_MM * MM, h_mm * MM))
    tests = summary(fig, h_mm, "abc")
    report = save(fig, STEM)
    print(json.dumps({k: report[k] for k in report if k != "outputs"}, indent=1))
    numbers = {"rule": rule, "readings": readings(), "exafs_vs_measured_mean": measured_exafs(),
               "test_sites_five_metals": tests, "standards_vs_feff": vs_feff_of_standards()}
    (OUT / f"{STEM}.numbers.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n")
    return numbers


if __name__ == "__main__":
    main()
