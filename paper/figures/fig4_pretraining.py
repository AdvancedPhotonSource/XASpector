"""Fig. 4: what pretraining adds.

a, one XANES test site per metal, Ti to Cu (pick_sites): among the sites where the pretrained SevenNet-Omni MLP with
the RDF has an error at most the 75th percentile of all sites and every potential's pretrained MLP with the RDF has at
most 0.8 times the error of its untrained copy (first draw of weights), the site where pretraining lowers SevenNet-Omni's
error the most. Each shows the site's structure (Pretty Crystal) and its XANES against FEFF for pretrained and
untrained weights. b, mean test error of pretrained relative to untrained weights for each potential and each of the
three draws of untrained weights, on features alone and with the RDF (XANES) or the RDF and the paths (EXAFS), all
training data (data.compare). c, d, the same for SevenNet-Omni at each energy (XANES, 2.5 eV windows) and wavenumber
(EXAFS, 1 A^-1 windows) over all 6,854 test sites (squared residuals summed over sites in each window).

    python paper/figures/fig4_pretraining.py"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

import figparts as P
import pathmodel as PM
import sitedata as S
import structures as ST
from figstyle import OUT, WIDTH_MM, panel_letter, pct, save
from palette import BLUE, GREY, GREY_LIGHT, INDIGO, INK, LINE_ALPHA, UNTRAINED_LS, apply_style
from recorded import POTENTIALS, PRE_VS_UNTRAINED_DIST, PRE_VS_UNTRAINED_PLAIN

MM = 1 / 25.4
STEM = "fig4"
# Pretrained indigo, untrained indigo dashed, features alone light blue; filled markers have the paths; lines with
# markers at LINE_ALPHA under full-colour markers; values grey.
UNTRAINED, DASH = INDIGO, UNTRAINED_LS
PAIRS = {"SevenNet-Omni": ("B_D", "B0_D"), "MACE-MPA-0": ("B_D_M", "B0_D_M"), "UMA-s 1.1": ("B_D_U", "B0_D_U")}
EXAFS_PAIRS = {"SevenNet-Omni": (("B_r", "B0"), ("B_D_K", "B0_D_K")), "MACE-MPA-0": (("B_M", "B0_M"), ("B_D_M_K", "B0_D_M_K")),
               "UMA-s 1.1": (("B_U", "B0_U"), ("B_D_U_K", "B0_D_U_K"))}


def axes_mm(fig, h_mm, x, y, w, h):
    return fig.add_axes([x / WIDTH_MM, y / h_mm, w / WIDTH_MM, h / h_mm])


def untrained_zero(ax, axis="x", **kw):
    """Zero in b to d is the error with untrained weights: dashed like the untrained curves of a, in grey so that it
    stays a guide."""
    line = ax.axvline if axis == "x" else ax.axhline
    line(0.0, color=GREY, lw=0.6, ls=UNTRAINED_LS, zorder=1, **kw)


RULE = {"fit": 75, "ratio": 0.8}  # fit: percentile of the pretrained MLP's error; ratio: every potential's cap


def errors():
    return {m: S.site_error(m, "XANES") for pair in PAIRS.values() for m in pair}


def pick_sites():
    names = S.labels("XANES")[0]
    metals = S.metal_of(names)
    e = errors()
    ok = e["B_D"] <= np.percentile(e["B_D"], RULE["fit"])
    for pre, unt in PAIRS.values():
        ok &= e[pre] <= RULE["ratio"] * e[unt]
    drop = e["B0_D"] - e["B_D"]
    best = {}
    for m in S.METALS:
        idx = np.where(ok & (metals == m))[0]
        i = int(idx[np.argmax(drop[idx])])
        best[m] = (str(names[i]), i, float(drop[i]))
    return best, int(ok.sum())


def shell(name):
    z, pos, _ = S.cluster(name)
    d = np.linalg.norm(pos, axis=1)
    first = (d > 0.1) & (d < np.sort(d[d > 0.1])[0] * 1.25)
    metal = S.metal_of(np.array([name]))[0]
    counts = {}
    for t in z[first]:
        counts[P.SYMBOL[int(t)]] = counts.get(P.SYMBOL[int(t)], 0) + 1
    parts = [s + (f"$_{{{n}}}$" if n > 1 else "") for s, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return metal, metal + "".join(parts)


MATERIAL = {"mp-761683": "Na–Ti oxide", "mp-776389": "Li–V oxyfluoride", "mp-1076603": "La–Sm–Cr oxide",
            "mp-560465": "K–Li–Mn oxide", "mp-1202592": "Fe–P–N oxide", "mp-757613": "Li–Co–Sb oxide",
            "mp-1307674": "Li–Y–Ni oxide", "mp-1200043": "U–Cu–S oxide"}


def specimen(fig, h_mm, name, i, x, y, w, h, s, first, diff_h=0.0, big=False, half="figure"):
    """A site's header (structure render s mm wide, its environment and Materials Project entry) above its XANES
    (axes x, y, w, h in mm), with an optional difference trace of height diff_h beneath."""
    metal, env = shell(name)
    yx = S.labels("XANES")[1][i]
    e = S.xanes_energy(metal)
    pre, unt = S.prediction("B_D", "XANES")[i], S.prediction("B0_D", "XANES")[i]
    y_ax = y + diff_h + (1.5 if diff_h else 0.0)
    ax = axes_mm(fig, h_mm, x, y_ax, w, h)
    ax.plot(e, unt, color=UNTRAINED, lw=0.9, ls=DASH, zorder=2)
    ax.plot(e, yx, color=INK, lw=1.0, zorder=3)
    ax.plot(e, pre, color=INDIGO, lw=0.9, zorder=4)
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(0, max(yx.max(), pre.max(), unt.max()) * 1.08)
    ax.locator_params(axis="y", nbins=4)
    ax.locator_params(axis="x", nbins=4)
    if first:
        ax.set_ylabel("XANES (a.u.)")
    ra, ru = S.site_error("B_D", "XANES")[i], S.site_error("B0_D", "XANES")[i]
    for n, (v, ls) in enumerate(((ra, "-"), (ru, DASH))):  # a line sample, not words: short enough to clear the edge
        yc = 0.11 + (1 - n) * (0.09 if big else 0.13)
        ax.plot([0.63, 0.75], [yc, yc], transform=ax.transAxes, color=INDIGO, lw=0.9, ls=ls, clip_on=False)
        ax.text(0.78, yc, f"{v:.2g}", transform=ax.transAxes, ha="left", va="center", color=GREY)
    sax = axes_mm(fig, h_mm, x - 1.0, y_ax + h + 1.0, s, s)
    ST.place(sax, f"fig4_{name}", key=False, half_A=half)
    tx, top = (x + s + 0.5) / WIDTH_MM, y_ax + h + s - 1.0
    fig.text(tx, top / h_mm, env, fontweight="bold", va="top", fontsize=8.0 if big else 7.0)
    step = 4.4 if big else 3.6
    fig.text(tx, (top - step) / h_mm, MATERIAL[name.split("_")[0]], va="top")  # a different pick stops here
    fig.text(tx, (top - 2 * step) / h_mm, name.split("_")[0], va="top", color=GREY)
    handles, labels = ST.key_handles(f"fig4_{name}")
    fig.legend(handles=handles, labels=labels, handler_map=ST.KEY_HANDLER, loc="upper left", bbox_to_anchor=(tx - 0.004, (top - 2 * step - 3.8) / h_mm),
               ncol=len(handles), frameon=False, fontsize=6.0, handlelength=1.0, handletextpad=0.2, columnspacing=0.5,
               borderaxespad=0.0, borderpad=0.0)
    if diff_h:
        ax.set_xticklabels([])
        dax = axes_mm(fig, h_mm, x, y, w, diff_h)
        dax.axhline(0, color=GREY_LIGHT, lw=0.6, zorder=1)
        dax.plot(e, unt - yx, color=UNTRAINED, lw=0.8, ls=DASH, zorder=2)
        dax.plot(e, pre - yx, color=INDIGO, lw=0.8, zorder=3)
        lim = max(np.abs(unt - yx).max(), np.abs(pre - yx).max()) * 1.15
        dax.set_ylim(-lim, lim)
        dax.set_xlim(e[0], e[-1])
        dax.locator_params(axis="y", nbins=3)
        dax.locator_params(axis="x", nbins=6)
        dax.set_ylabel("Difference")
        dax.set_xlabel(f"Energy (eV), {metal} K edge")
    else:
        ax.set_xlabel("Energy (eV)")
    return {"name": name, "metal": metal, "eps_pretrained": float(ra), "eps_untrained": float(ru)}


def resolved(region):
    """Pretrained relative to untrained SevenNet-Omni error per window, with and without distances (%)."""
    y = S.labels(region)[1]
    if region == "XANES":
        edges = np.arange(0, 142, 10)
        x = (edges[:-1] + edges[1:] - 1) / 2 * 0.25
        windows = list(zip(edges[:-1], edges[1:]))

        def binned(m):
            res = ((y - S.prediction(m, region)) ** 2).sum(0)
            return np.array([res[a:b].sum() for a, b in windows])
    else:
        k = S.labels(region)[2]
        edges = np.arange(0, 12.01, 1.0)
        x = (edges[:-1] + edges[1:]) / 2
        bins = np.digitize(k, edges) - 1
        n = len(x)

        def binned(m):
            res = ((y - S.prediction(m, region)) ** 2).sum(0)
            return np.array([res[bins == b].sum() for b in range(n)])
        x = x[1:]  # the first window, below 1 A^-1, carries almost no signal
    out = {}
    pairs = ({"features + RDF": ("B_D", "B0_D"), "features alone": ("B", "B0")} if region == "XANES" else
             {"features + RDF + paths": ("B_D_K@pm", "B0_D_K@pm"), "features alone": ("B_r@pm", "B0@pm")})
    for key, (pre, unt) in pairs.items():
        rel = 100 * (binned(pre) / binned(unt) - 1)
        out[key] = rel if region == "XANES" else rel[1:]
    return x, out


def exafs_points(size="all"):
    """EXAFS: each potential's pretrained against untrained weights (draws 42, 43, 44),
    features alone ("plain") and with the RDF and paths ("ours"), in percent."""
    comp = PM.reading()["sizes"][size]["comparisons"]
    return {(p, key): tuple(comp[f"D({pre}, {PM.draw(un, d)})"]["D"] for d in (42, 43, 44))
            for p, pairs in EXAFS_PAIRS.items() for key, (pre, un) in zip(("plain", "ours"), pairs)}


def means(fig, h_mm, y, h):
    """Mean test error of pretrained relative to untrained weights, each potential, three initializations (points),
    on features alone (open, above) and with distances (below; filled with the paths)."""
    rows = {p: 2 - n for n, p in enumerate(POTENTIALS)}
    ex = exafs_points()
    points = {"XANES": {(p, key): table[(p, "XANES", "all")] for p in POTENTIALS
                        for key, table in (("plain", PRE_VS_UNTRAINED_PLAIN), ("ours", PRE_VS_UNTRAINED_DIST))},
              "EXAFS": ex}
    every = [v for pts in points.values() for vals in pts.values() for v in vals]
    lo, hi = min(-56.0, min(every) - 4.0), max(20.0, max(every) + 4.0)
    for j, region in enumerate(("XANES", "EXAFS")):
        ax = axes_mm(fig, h_mm, 22.0 + j * 28.0, y, 26.0, h)
        untrained_zero(ax, ymin=0.85 / 4.55, ymax=3.75 / 4.55)  # over the rows only, clear of the marker names
        for p in POTENTIALS:
            for key, dy, face, color in (("plain", 0.2, "white", BLUE),
                                         ("ours", -0.2, INDIGO if region == "EXAFS" else "white", INDIGO)):
                vals = points[region][(p, key)]
                ax.plot(vals, [rows[p] + dy] * len(vals), ls="none", marker="o", ms=2.6, mfc=face, mec=color,
                        mew=0.7, zorder=3)
        # the markers named in the panel, as c and d name their lines: features alone above the top row, ours below
        # the bottom row, each in its marker's colour
        ax.text(lo + 3.0, 2.85, "features alone", ha="left", va="center", color=BLUE)
        ax.text(lo + 3.0, -0.95, "features + RDF" if region == "XANES" else "features + RDF + paths", ha="left",
                va="center", color=INDIGO)
        ax.set_xlim(lo, hi)
        ax.set_xticks([-40, -20, 0])
        ax.set_xticklabels([pct(-40), pct(-20), "0"])
        ax.set_ylim(-1.3, 3.25)
        ax.set_yticks([2, 1, 0])
        if j == 0:
            ax.set_yticklabels(POTENTIALS)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_title(region, pad=3)
    fig.text((22.0 + 27.0) / WIDTH_MM, (y - 8.0) / h_mm, "Error, pretrained vs untrained (%)", ha="center", va="bottom")
    return {region: {f"{p}:{key}": list(v) for (p, key), v in pts.items()} for region, pts in points.items()}


def population(fig, h_mm, y, h):
    numbers = {}
    for j, region in enumerate(("XANES", "EXAFS")):
        x, rel = resolved(region)
        numbers[region] = {"x": x.tolist(), **{k: v.tolist() for k, v in rel.items()}}
        ax = axes_mm(fig, h_mm, 93.0 + j * 46.0, y, 39.0, h)
        untrained_zero(ax, axis="y")
        for key in rel:
            alone = key == "features alone"
            color, face = (BLUE, "white") if alone else (INDIGO, INDIGO if region == "EXAFS" else "white")
            ax.plot(x, rel[key], color=to_rgba(color, LINE_ALPHA), lw=0.9, zorder=3)
            ax.plot(x, rel[key], ls="none", marker="o", ms=2.6, mfc=face, mec=color, mew=0.8, zorder=4)
            j0 = int(np.argmin(rel[key])) if alone else int(np.argmax(rel[key]))
            ax.annotate(key, (x[j0], rel[key][j0]), xytext=(0, -4 if alone else 4),
                        textcoords="offset points", ha="center" if j0 < len(x) - 2 else "right",
                        va="top" if alone else "bottom", color=color)
        every = np.concatenate(list(rel.values()))
        ax.set_ylim(min(-62.0, every.min() - 8.0), max(24.0, every.max() + 8.0))
        ax.set_yticks([-40, -20, 0, 20])
        ax.set_yticklabels([pct(-40), pct(-20), "0", pct(20)])
        if region == "XANES":  # where the edge rises: the half step of the FEFF test spectra, 10th to 90th percentile
            mu = S.labels("XANES")[1]
            e = np.linspace(0.0, 35.0, mu.shape[1])
            half = e[np.argmax(mu >= 0.5 * mu[:, -20:].mean(axis=1, keepdims=True), axis=1)]
            lo, hi = np.percentile(half, [10, 90])
            numbers["edge_half_step_eV_p10_p90"] = [float(lo), float(hi)]
            ax.axvspan(lo, hi, color=GREY_LIGHT, alpha=0.3, lw=0, zorder=0)
            ax.text((lo + hi) / 2, ax.get_ylim()[1], "edge", ha="center", va="top", color=GREY)
            ax.set_xlim(0, 35)
            ax.set_xlabel("Energy above window start (eV)")
            ax.set_ylabel("Error, pretrained\nvs untrained (%)", y=0.42)  # clear of the panel letter above
        else:
            ax.set_xlim(1, 12)
            ax.set_xlabel("k (Å$^{-1}$)")
    return numbers


def legend(fig, h_mm):
    top = [Line2D([], [], color=INK, lw=1.0, label="FEFF"),
           Line2D([], [], color=INDIGO, lw=0.9, label="pretrained features + RDF"),
           Line2D([], [], color=UNTRAINED, lw=0.9, ls=DASH, label="untrained features + RDF")]
    fig.legend(handles=top, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6,
               handletextpad=0.4, borderaxespad=0.1)


def gallery(best):
    h_mm = 136.0
    fig = plt.figure(figsize=(WIDTH_MM * MM, h_mm * MM))
    xs, w = [13.0, 55.0, 97.0, 139.0], 36.0
    rows = [(S.METALS[:4], 90.0), (S.METALS[4:], 42.0)]
    out = []
    half = ST.figure_half([f"fig4_{best[m][0]}" for m in S.METALS])
    for metals, y in rows:
        for c, m in enumerate(metals):
            name, i, _ = best[m]
            out.append(specimen(fig, h_mm, name, i, xs[c], y, w, 21.0, 17.0, first=(c == 0), half=half))
    numbers = {"means": means(fig, h_mm, 9.0, 17.0), **population(fig, h_mm, 9.0, 17.0)}
    legend(fig, h_mm)
    panel_letter(fig, "a", 1.0, 129.0, h_mm)
    panel_letter(fig, "b", 1.0, 29.0, h_mm)
    panel_letter(fig, "c", 79.5, 29.0, h_mm)
    panel_letter(fig, "d", 133.0, 29.0, h_mm)
    report = save(fig, STEM)
    print(STEM, json.dumps({k: report[k] for k in report if k not in ("outputs", "next")}, indent=1)[:1800])
    return out, numbers


def main():
    apply_style()
    best, n_ok = pick_sites()
    jobs = []
    for name, i, _ in best.values():
        z, pos, mi = S.cluster(name)
        jobs.append(ST.cluster_job(f"fig4_{name}", z, pos, mi))
    ST.render(jobs)
    numbers = {"rule": RULE, "eligible_sites": n_ok, "best": {m: {"name": v[0], "drop": v[2]} for m, v in best.items()}}
    numbers["gallery"], numbers["population"] = gallery(best)
    (OUT / f"{STEM}.numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers["best"], indent=1))
    return numbers


if __name__ == "__main__":
    main()
