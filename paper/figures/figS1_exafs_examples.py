"""Fig. S1: one EXAFS test site per metal, picked by a rule fixed before plotting: among the metal's sites whose error
with our model is at most the metal's 25th percentile, the site with the smallest ratio of our model's error to the
from-scratch network's. FEFF, our model (SevenNet-Omni features with the RDF and the paths) and the network.

    python paper/figures/figS1_exafs_examples.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import pathmodel as PM
import sitedata as S
from fig3_exafs import site_text
from figstyle import OUT, WIDTH_MM, save
from palette import GREY as NET, GREY_LIGHT, INDIGO, INK, apply_style

MM = 1 / 25.4
STEM = "figS1"


def pick_examples():
    names, y, k = S.labels("EXAFS")
    metal = S.metal_of(names)
    ea, eb = S.site_error(PM.SCRATCH["EXAFS"], "EXAFS"), S.site_error(PM.OURS["EXAFS"], "EXAFS")
    picks = {}
    for m in S.METALS:
        idx = np.where(metal == m)[0]
        ok = idx[eb[idx] <= np.percentile(eb[idx], 25)]
        i = int(ok[np.argmin(eb[ok] / ea[ok])])
        picks[m] = {"index": i, "name": str(names[i]), "eps_ours": float(eb[i]), "eps_scratch": float(ea[i]),
                    "eligible": int(len(ok))}
    return picks


def fig_examples(picks):
    names, y, k = S.labels("EXAFS")
    pa, pb = S.prediction(PM.SCRATCH["EXAFS"], "EXAFS"), S.prediction(PM.OURS["EXAFS"], "EXAFS")
    h_mm = 88.0
    fig = plt.figure(figsize=(WIDTH_MM * MM, h_mm * MM))
    w, h, x0, gx, y0, gy = 37.0, 30.0, 14.0, 42.5, 49.0, 39.0
    for j, m in enumerate(S.METALS):
        r, c = divmod(j, 4)
        ax = fig.add_axes([(x0 + c * gx) / WIDTH_MM, (y0 - r * gy) / h_mm, w / WIDTH_MM, h / h_mm])
        p = picks[m]
        i = p["index"]
        ax.axhline(0, color=GREY_LIGHT, lw=0.4, zorder=1)
        ax.plot(k, y[i], color=INK, lw=0.9, zorder=2)
        ax.plot(k, pa[i], color=NET, lw=0.8, zorder=3)
        ax.plot(k, pb[i], color=INDIGO, lw=0.8, zorder=4)
        lim = max(np.abs(y[i]).max(), np.abs(pa[i]).max(), np.abs(pb[i]).max()) * 1.45
        ax.set_ylim(-lim, lim)
        ax.set_xlim(0, 12)
        ax.set_xticks([0, 4, 8, 12])
        _, shell = site_text(p["name"])
        ax.text(0.03, 0.97, f"{shell}  {p['name'].split('_')[0]}", transform=ax.transAxes, va="top", fontsize=6.5)
        ax.text(0.03, 0.06, f"ε {p['eps_ours']:#.2g}", transform=ax.transAxes, color=INDIGO, fontsize=6.5)
        ax.text(0.97, 0.06, f"ε {p['eps_scratch']:#.2g}", transform=ax.transAxes, color=NET, ha="right",
                fontsize=6.5)
        if c == 0:
            ax.set_ylabel("k$^2\\chi$(k) (Å$^{-2}$)")
        if r == 1:
            ax.set_xlabel("k (Å$^{-1}$)")
        else:
            ax.set_xticklabels([])
    handles = [Line2D([], [], color=INK, lw=0.9, label="FEFF"),
               Line2D([], [], color=INDIGO, lw=0.8, label="SevenNet-Omni features + RDF + paths"),
               Line2D([], [], color=NET, lw=0.8, label="from-scratch network")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    return save(fig, STEM)


def main():
    apply_style()
    picks = pick_examples()
    report = fig_examples(picks)
    numbers = {"picks": picks, "size_mm": report["size_mm"]}
    (OUT / f"{STEM}.numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    return numbers


if __name__ == "__main__":
    main()
