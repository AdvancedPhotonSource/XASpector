"""Fig. 2: predictions of our models and of the network trained from scratch on test sites across the error range,
with the error distributions and each model's error relative to the from-scratch network.

a-d, three test sites, one per column: the site within 5 percentile points of the 10th, 50th and 90th percentile of
our model's error in both XANES and EXAFS whose ratios to the network's error are closest to the median ratios (rule
applied by pick_sites; Mn, V and Ti). Rows: the site's cluster drawn with Pretty Crystal, XANES, EXAFS k^2 chi(k) and
its Fourier transform for display. Our model is the MLP on SevenNet-Omni features with the RDF (XANES) and with the RDF
and the paths (EXAFS). e, per-site errors of both models on all 6,854 test sites. f, D(model, from-scratch network)
with 95% intervals over test materials (pathmodel.final) for each potential's features alone (open) and our model, the
wACSFs with the RDF and the RDF alone; on EXAFS the models with the RDF also have the paths (filled).

    python paper/figures/fig2_predictions.py"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from scipy.stats import rankdata

import figparts as P
import pathmodel
import sitedata as S
import structures as ST
from palette import (BLUE, GREEN, GREY as NET, GREY_DARK, GREY_LIGHT, INDIGO, INK, LINE_ALPHA, MARKER, MINUS,
                     apply_style)
from figstyle import OUT, WIDTH_MM, panel_letter, pct, save, zero_line
from recorded import POTENTIALS, SETTINGS

# Colours by family of inputs, as in Fig. 3: features alone light blue, the features with the RDF (and the paths) indigo, the descriptor
# dark grey, the RDF without the features light green, the from-scratch network grey, FEFF ink; a filled mark has the
# paths. Error bars at LINE_ALPHA under full-colour markers; labels that name their model are grey.
MM = 1 / 25.4
H_MM = 186.0
UP = 10.0  # the column rows sit higher, for Fig. 2f's key
COLS = [13.0, 72.0, 131.0]
COL_W = 47.0
DODGE = 0.2
STEM = "fig2"
SITE_TEXT = {"mp-1227679_005": ("MnO$_6$, Ca–Tb–Mn oxide", "mp-1227679"),
             "mvc-10584_002": ("VO$_6$, Ca–V phosphate", "mvc-10584"),
             "mp-1220211_007": ("TiO$_6$, Nd–Zr–Ti oxide", "mp-1220211")}
OURS, SCRATCH = pathmodel.OURS, pathmodel.SCRATCH
EXAFS_ARMS = {"SevenNet-Omni": ("B_r", "B_D_K"), "MACE-MPA-0": ("B_M", "B_D_M_K"), "UMA-s 1.1": ("B_U", "B_D_U_K")}
XANES_ARMS = {"SevenNet-Omni": ("B_r", "B_D"), "MACE-MPA-0": ("B_M", "B_D_M"), "UMA-s 1.1": ("B_U", "B_D_U")}


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH_MM, y / H_MM, w / WIDTH_MM, h / H_MM])


def pick_sites():
    names = S.labels("XANES")[0]
    assert (names == S.labels("EXAFS")[0]).all()
    met = S.metal_of(names)
    pr = {r: rankdata(S.site_error(OURS[r], r)) / len(names) * 100 for r in ("XANES", "EXAFS")}
    lr = {r: np.log(S.site_error(SCRATCH[r], r) / S.site_error(OURS[r], r)) for r in ("XANES", "EXAFS")}
    score = sum(np.abs(lr[r] - np.median(lr[r])) for r in lr)
    out, used = [], set()
    for q in (10, 50, 90):
        ok = np.where((np.abs(pr["XANES"] - q) < 5) & (np.abs(pr["EXAFS"] - q) < 5))[0]
        for i in ok[np.argsort(score[ok])]:
            if met[i] not in used:
                used.add(met[i])
                out.append((q, names[i], int(i)))
                break
    return out


def fmt_r(r):
    return f"{r:#.2g}"


def err_text(ax, rows, x=0.98, y=0.95, ha="right"):
    for j, (label, val, color) in enumerate(rows):
        ax.text(x, y - j * 0.13, f"{label} {fmt_r(val)}", transform=ax.transAxes, ha=ha, va="top", color=color)


def column(fig, x, q, name, i, first, half):
    metal = S.metal_of(np.array([name]))[0]
    sax = axes_mm(fig, x - 3.0, 150.0 + UP, 22.0, 21.0)
    ST.place(sax, f"fig2_{name}", key_y=-0.02, half_A=half)
    env, mp = SITE_TEXT[name]  # keyed by site: a different pick stops here rather than mislabel it
    fig.text((x + 20.5) / WIDTH_MM, (166.0 + UP) / H_MM, f"{q}th percentile", fontweight="bold", va="top")
    fig.text((x + 20.5) / WIDTH_MM, (161.5 + UP) / H_MM, env, va="top")
    fig.text((x + 20.5) / WIDTH_MM, (157.0 + UP) / H_MM, mp, va="top", color=NET)

    # XANES
    ax = axes_mm(fig, x, 116.0 + UP, COL_W, 27.0)
    e = S.xanes_energy(metal)
    y = S.labels("XANES")[1][i]
    ax.plot(e, S.prediction(SCRATCH["XANES"], "XANES")[i], color=NET, lw=0.8, zorder=3)
    ax.plot(e, y, color=INK, lw=1.0, zorder=2)
    ax.plot(e, S.prediction("B_D", "XANES")[i], color=INDIGO, lw=0.8, zorder=4)
    ax.set_xlabel(f"Energy (eV), {metal} K edge")
    if first:
        ax.set_ylabel("XANES (a.u.)")
    err_text(ax, [("ε", S.site_error("B_D", "XANES")[i], INDIGO), ("ε", S.site_error(SCRATCH["XANES"], "XANES")[i], NET)],
             y=0.32)
    ax.set_xlim(e[0], e[-1])

    # EXAFS in k
    ax = axes_mm(fig, x, 81.0 + UP, COL_W, 23.0)
    names, yk, k = S.labels("EXAFS")
    ax.axhline(0, color=GREY_LIGHT, lw=0.4, zorder=1)
    ax.plot(k, S.prediction(SCRATCH["EXAFS"], "EXAFS")[i], color=NET, lw=0.8, zorder=3)
    ax.plot(k, yk[i], color=INK, lw=1.0, zorder=2)
    ax.plot(k, S.prediction(OURS["EXAFS"], "EXAFS")[i], color=INDIGO, lw=0.8, zorder=4)
    ax.set_xlim(0, 12)
    ax.set_xlabel("k (Å$^{-1}$)")
    if first:
        ax.set_ylabel("k$^2\\chi$(k) (Å$^{-2}$)")
    lim = max(np.abs(c).max() for c in (yk[i], S.prediction(OURS["EXAFS"], "EXAFS")[i],
                                         S.prediction(SCRATCH["EXAFS"], "EXAFS")[i])) * 1.25
    ax.set_ylim(-lim, lim * 1.6)  # room above every curve for the two error labels
    err_text(ax, [("ε", S.site_error(OURS["EXAFS"], "EXAFS")[i], INDIGO),
                  ("ε", S.site_error(SCRATCH["EXAFS"], "EXAFS")[i], NET)], y=0.98)

    # Fourier transform (display)
    ax = axes_mm(fig, x, 57.0 + UP, COL_W, 14.0)
    for series, color, lw, zo in ((S.prediction(SCRATCH["EXAFS"], "EXAFS")[i], NET, 0.8, 3), (yk[i], INK, 1.0, 2),
                                  (S.prediction(OURS["EXAFS"], "EXAFS")[i], INDIGO, 0.8, 4)):
        r, ft = P.exafs_ft(k, series)
        ax.plot(r, ft, color=color, lw=lw, zorder=zo)
    ax.set_xlim(0, 6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("R (Å)")
    if first:
        ax.set_ylabel("|$\\chi$(R)|")


def distributions(fig):
    for j, region in enumerate(("XANES", "EXAFS")):
        ax = axes_mm(fig, 13.0 + j * 35.0, 12.0, 29.0, 33.0)
        ra, rb = S.site_error(SCRATCH[region], region), S.site_error(OURS[region], region)
        lo, hi = np.log10(min(ra.min(), rb.min())), np.log10(max(ra.max(), rb.max()))
        bins = np.logspace(np.floor(lo * 2) / 2, np.ceil(hi * 2) / 2, 36)
        ax.hist(ra, bins=bins, histtype="step", color=NET, lw=0.8)
        ax.hist(rb, bins=bins, histtype="step", color=INDIGO, lw=0.9)
        ax.set_xscale("log")
        top = ax.get_ylim()[1]
        for r, c in ((ra, NET), (rb, INDIGO)):
            m = np.median(r)
            ax.plot([m, m], [0, top * 1.02], color=c, lw=0.6)
        ax.set_ylim(0, top * 1.12)
        ax.set_xlabel(f"{region} error per site, ε")
        if j == 0:
            ax.set_ylabel("Test sites")
        ax.text(0.98, 0.97, "medians", transform=ax.transAxes, va="top", ha="right", color=NET)
        ax.text(0.98, 0.85, fmt_r(np.median(rb)), transform=ax.transAxes, va="top", ha="right", color=INDIGO)
        ax.text(0.98, 0.73, fmt_r(np.median(ra)), transform=ax.transAxes, va="top", ha="right", color=NET)


def contrasts(region, size):
    """{potential: (features alone, with the RDF (and for EXAFS the paths)), "descriptor": .., "rdf": ..}, each (D, lo,
    hi) in percent against the strongest from-scratch version at that size (the final readings, pathmodel.final)."""
    block = pathmodel.final(region)[f"{region} {size}"]
    rows, rival = block["rows"], block["rival"]

    def d(x):
        v = rows[f"D({x}, {rival})"]
        return (v["D"], v["ci_materials"][0], v["ci_materials"][1])
    arms = EXAFS_ARMS if region == "EXAFS" else XANES_ARMS
    out = {p: (d(plain), d(full)) for p, (plain, full) in arms.items()}
    out["descriptor"], out["rdf"] = (d("W_D_K"), d("D_K")) if region == "EXAFS" else (d("W_D"), d("D"))
    return out


def facet(ax, region, size, first, values):
    """Each potential's row holds features alone (above) and our model (below), apart so that no two markers overlap;
    then the descriptor with the RDF and the RDF alone. Colour names the family of inputs; a filled marker has the
    paths (EXAFS), a hollow one has not (one visual code, palette)."""
    zero_line(ax)
    paths = region == "EXAFS"
    face = (lambda c: c) if paths else (lambda c: "white")
    rows = {p: 4 - i for i, p in enumerate(POTENTIALS)}
    for p in POTENTIALS:
        yv = rows[p]
        (x0, lo0, hi0), (x1, lo1, hi1) = values[p]
        ax.errorbar(x0, yv + DODGE, xerr=[[x0 - lo0], [hi0 - x0]], fmt=MARKER["features"], ms=3.4, mfc="white",
                    mec=BLUE, mew=0.8, ecolor=to_rgba(BLUE, LINE_ALPHA), elinewidth=0.6, capsize=0, zorder=5)
        ax.errorbar(x1, yv - DODGE, xerr=[[x1 - lo1], [hi1 - x1]], fmt=MARKER["ours"], ms=3.4, mfc=face(INDIGO),
                    mec=INDIGO, mew=0.8, ecolor=to_rgba(INDIGO, LINE_ALPHA), elinewidth=0.6, capsize=0, zorder=4)
    xd, lod, hid = values["descriptor"]
    ax.errorbar(xd, 1, xerr=[[xd - lod], [hid - xd]], fmt=MARKER["descriptor"], ms=3.0, mfc=face(GREY_DARK),
                mec=GREY_DARK, mew=0.8, ecolor=to_rgba(GREY_DARK, LINE_ALPHA), elinewidth=0.6, capsize=0, zorder=4)
    xr, lor, hir = values["rdf"]
    ax.errorbar(xr, 0, xerr=[[xr - lor], [hir - xr]], fmt=MARKER["geometry"], ms=3.0, mfc=face(GREEN), mec=GREEN,
                mew=0.8, ecolor=to_rgba(GREEN, LINE_ALPHA), elinewidth=0.6, capsize=0, zorder=4)
    vals = sorted(-values[p][1][0] for p in POTENTIALS)
    ax.text(0.5, 1.01, f"{MINUS}{vals[0]:.1f} to {MINUS}{vals[-1]:.1f}", transform=ax.transAxes, ha="center",
            va="bottom", color=INDIGO)
    ax.set_xlim(-34, 66)
    ax.set_xticks([-30, 0, 30, 60])
    ax.set_xticklabels([pct(-30) if first else "", "0", "", pct(60)])  # -30 on the first facet only: no clash
    ax.set_ylim(-0.6, 4.6)
    ax.set_yticks([4, 3, 2, 1, 0])
    if first:
        ax.set_yticklabels(POTENTIALS + ["wACSFs", "RDF"])
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_title(f"{region}\n{'all data' if size == 'all' else '10% of data'}", pad=9.5, linespacing=1.1)
    ax.spines["left"].set_visible(first)
    return {"region": region, "size": size, **{k: v for k, v in values.items()}}


def main():
    apply_style()
    fig = plt.figure(figsize=(WIDTH_MM * MM, H_MM * MM))
    picks = pick_sites()
    jobs = []
    for _, name, _ in picks:
        z, pos, mi = S.cluster(name)
        jobs.append(ST.cluster_job(f"fig2_{name}", z, pos, mi))
    ST.render(jobs)
    half = ST.figure_half([f"fig2_{name}" for _, name, _ in picks])
    for c, (q, name, i) in enumerate(picks):
        column(fig, COLS[c], q, name, i, first=(c == 0), half=half)
    distributions(fig)
    fx, fw, fg = 104.5, 16.5, 1.8
    facets = [facet(axes_mm(fig, fx + j * (fw + fg), 10.0, fw, 24.0), region, size, (j == 0), contrasts(region, size))
              for j, (region, size) in enumerate(SETTINGS)]
    fig.text((fx + 2 * (fw + fg) - fg / 2) / WIDTH_MM, 1.5 / H_MM, "Error relative to the from-scratch network (%)", ha="center",
             va="bottom")
    handles = [Line2D([], [], color=INK, lw=1.0, label="FEFF"),
               Line2D([], [], color=INDIGO, lw=0.8, label="MLP on features + RDF (XANES), features + RDF + paths (EXAFS)"),
               Line2D([], [], color=NET, lw=0.8, label="from-scratch network")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6,
               handletextpad=0.4, borderaxespad=0.1)
    def mark(m, ms, c, filled, label):
        return Line2D([], [], ls="none", marker=m, ms=ms, mfc=c if filled else "white", mec=c, mew=0.8, label=label)
    # each input set beside its partner with the paths, hollow without them, filled with them; the RDF alone on the
    # third row
    blank = Line2D([], [], ls="none", label=" ")
    h = [mark("o", 3.6, BLUE, False, "features alone"), blank, blank,  # columns fill top to bottom
         mark("o", 3.6, INDIGO, False, "features + RDF"), mark("D", 3.0, GREY_DARK, False, "wACSFs + RDF"),
         mark("s", 3.0, GREEN, False, "RDF alone"),
         mark("o", 3.6, INDIGO, True, "features + RDF + paths"), mark("D", 3.0, GREY_DARK, True, "wACSFs + RDF + paths"),
         mark("s", 3.0, GREEN, True, "RDF + paths")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(132.0 / WIDTH_MM, 43.5 / H_MM), ncol=3,
               handletextpad=0.2, borderaxespad=0.0, labelspacing=0.3, columnspacing=1.0)  # over x 84-180
    for letter, (xl, yl) in zip("abcde", [(1, 171 + UP), (1, 145.5 + UP), (1, 106 + UP), (1, 73 + UP), (1, 54)]):
        panel_letter(fig, letter, xl, yl, H_MM)
    panel_letter(fig, "f", 83.0, 54, H_MM)
    report = save(fig, STEM)
    print(json.dumps({k: report[k] for k in report if k != "outputs"}, indent=1)[:2500])
    print("sites:", picks)
    names = S.labels("EXAFS")[0]
    numbers = {"sites": [[q, str(n), {r: [float(S.site_error(OURS[r], r)[i]), float(S.site_error(SCRATCH[r], r)[i])]
                                     for r in ("XANES", "EXAFS")}] for q, n, i in picks],
               "medians": {r: [float(np.median(S.site_error(OURS[r], r))), float(np.median(S.site_error(SCRATCH[r], r)))]
                           for r in ("XANES", "EXAFS")},
               "share_lower": {r: float(np.mean(S.site_error(OURS[r], r) < S.site_error(SCRATCH[r], r)))
                               for r in ("XANES", "EXAFS")},
               "facets": facets, "test_sites": int(len(names))}
    (OUT / f"{STEM}.numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    return numbers


if __name__ == "__main__":
    main()
