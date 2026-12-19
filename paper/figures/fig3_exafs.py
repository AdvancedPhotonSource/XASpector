"""Fig. 3: the EXAFS phase needs neighbour distances finer than the shell-averaged features carry, and the scattering
paths.

a, one test site, the one where each step helps most (pick_site): among the sites whose error with the 0.02 A RDF and
the paths is in the lowest quarter and whose error below 6 A^-1 on features alone is at most the median, and whose
material has no site of any metal in training or validation, the site with the largest smallest ratio of the three
steps (features alone to the 0.25 A RDF, the 0.25 A RDF to the 0.02 A one, the 0.02 A RDF to it with the paths). Its
EXAFS against FEFF for the four models. b, error at each wavenumber over all 6,854 test sites (squared residuals over
squared labels, summed over sites in 1 A^-1 windows). c, mean EXAFS test error of each model. Features are
SevenNet-Omni's, all training data.

    python paper/figures/fig3_exafs.py"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

import figparts as P
import sitedata as S
from palette import BLUE, BROAD_LS, GREEN, GREY, GREY_LIGHT, INDIGO, INK, LINE_ALPHA, MARKER, apply_style
from figstyle import OUT, WIDTH_MM, panel_letter, save

MM = 1 / 25.4
H_MM = 111.5
STEM = "fig3"
MATERIAL = {"mp-1288479": "La–Co oxide"}  # keyed by material: a different pick stops here rather than mislabel it
# (model, label, colour, has the paths): features alone light blue; the features with the RDF, with or without the
# paths, indigo; the RDF without the features green; the from-scratch network grey; FEFF ink. Inside a family the
# label and the filled (has the paths) or hollow mark tell the models apart.
SERIES = [("B_r@pm", "features alone", BLUE, False), ("B_C@pm", "features + RDF, 0.25 Å", INDIGO, False),
          ("B_D@pm", "features + RDF, 0.02 Å", INDIGO, False), ("B_D_K@pm", "features + RDF + paths", INDIGO, True)]
LADDER = [("A_L@pm", "from-scratch network", GREY, False), ("D@pm", "RDF alone", GREEN, False),
          ("D_K@pm", "RDF + paths", GREEN, True)] + list(SERIES)


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH_MM, y / H_MM, w / WIDTH_MM, h / H_MM])


def eps(y, p, mask=None):
    if mask is not None:
        y, p = y[:, mask], p[:, mask]
    return ((y - p) ** 2).sum(1) / (y ** 2).sum(1)


def pick_site():
    """The rule in this module's docstring. The material condition was added after seeing the five sites the rule
    alone ranks highest; the site shown is second without it, first with it."""
    names, y, k = S.labels("EXAFS")
    names = np.asarray(names).astype(str)
    e = {m.split("@")[0]: S.site_error(m, "EXAFS") for m in ("B_r@pm", "B_C@pm", "B_D@pm", "B_D_K@pm")}
    e["B"] = e.pop("B_r")
    low_b = eps(y, S.prediction("B_r@pm", "EXAFS"), k < 6.0)
    ok = (e["B_D_K"] <= np.quantile(e["B_D_K"], 0.25)) & (low_b <= np.median(low_b))
    step = np.minimum.reduce([e["B"] / e["B_C"], e["B_C"] / e["B_D"], e["B_D"] / e["B_D_K"]])
    s = S.sites()
    material = lambda n: n.rsplit("_", 1)[0]  # noqa: E731
    seen = {material(n) for n, part in zip(s["name"].astype(str), s["split"].astype(str)) if part in ("train", "val")}
    unseen = np.array([material(n) not in seen for n in names])
    print(f"fig3: {ok.sum()} sites qualify; {(~unseen).sum()} test sites share a material with training or validation")
    for i in np.where(ok)[0][np.argsort(-step[ok])][:5]:
        print(f"fig3 rule alone {names[i]}: steps {e['B'][i] / e['B_C'][i]:.2f} {e['B_C'][i] / e['B_D'][i]:.2f} "
              f"{e['B_D'][i] / e['B_D_K'][i]:.2f}; material unseen {unseen[i]}")
    ok &= unseen
    order = np.where(ok)[0][np.argsort(-step[ok])]
    i = int(order[0])
    print(f"fig3 site {names[i]}: eps {e['B'][i]:.4f} {e['B_C'][i]:.4f} {e['B_D'][i]:.4f} {e['B_D_K'][i]:.4f}")
    return names[i], i, int(ok.sum())


def site_text(name):
    z, pos, _ = S.cluster(name)
    d = np.linalg.norm(pos, axis=1)
    first = (d > 0.1) & (d < np.sort(d[d > 0.1])[0] * 1.25)
    metal = S.metal_of(np.array([name]))[0]
    kinds = sorted({P.SYMBOL[int(t)] for t in z[first]})
    shell = f"{metal}{''.join(kinds)}$_{{{int(first.sum())}}}$"
    return metal, shell


def traces(fig, name, i, series, x, top, h, gap, label_y, ylabel_row):
    """One site's EXAFS against FEFF, one row per model, the site named above."""
    names, y, k = S.labels("EXAFS")
    metal, shell = site_text(name)
    mp = name.split("_")[0]
    fig.text(x / WIDTH_MM, label_y / H_MM, f"{shell} site, {MATERIAL[mp]}", fontweight="bold", va="top")
    fig.text((x + 46.0) / WIDTH_MM, label_y / H_MM, mp, va="top", color=GREY)
    lim = np.abs(y[i]).max() * 1.15
    for j, (m, label, color, _) in enumerate(series):
        ax = axes_mm(fig, x, top - (j + 1) * h - j * gap, 68.0, h)
        ax.axhline(0, color=GREY_LIGHT, lw=0.4, zorder=1)
        ax.plot(k, y[i], color=INK, lw=1.0, zorder=2)
        ax.plot(k, S.prediction(m, "EXAFS")[i], color=color, lw=0.9, zorder=3)
        ax.set_xlim(0, 12)
        ax.set_ylim(-lim, lim)
        ax.text(0.015, 0.97, label, transform=ax.transAxes, color=INK, va="top", fontweight="bold")
        ax.text(0.015, 0.80, f"ε {S.site_error(m, 'EXAFS')[i]:#.2g}", transform=ax.transAxes, va="top", color=GREY)
        ax.set_ylabel("k$^2\\chi$(k) (Å$^{-2}$)" if j == ylabel_row else "")
        if j < len(series) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("k (Å$^{-1}$)")


BY_K = list(SERIES) + [("A_L@pm", "from-scratch network", GREY, False)]


def style(m):
    """Marker, its size and the line style of a model in b and its legend."""
    if m == "A_L@pm":
        return MARKER["scratch"], 3.1, "-"
    return "o", 2.6, BROAD_LS if m == "B_C@pm" else "-"


def error_by_k(fig):
    names, y, k = S.labels("EXAFS")
    edges = np.arange(0, 12.01, 1.0)
    centers = (edges[:-1] + edges[1:]) / 2
    bins = np.digitize(k, edges) - 1
    label_energy = np.array([(y[:, bins == b] ** 2).sum() for b in range(len(centers))])
    ax = axes_mm(fig, 101.0, 67.0, 75.0, 36.0)
    out = {}
    for m, label, color, paths in BY_K:
        res = ((y - S.prediction(m, "EXAFS")) ** 2).sum(0)
        err = np.array([res[bins == b].sum() for b in range(len(centers))]) / label_energy
        out[m] = err.tolist()
        mk, ms, ls = style(m)
        ax.plot(centers[1:], err[1:], color=to_rgba(color, LINE_ALPHA), lw=0.9, ls=ls, marker=mk, ms=ms,
                mfc=color if paths else "white", mec=color, mew=0.7, zorder=4 if m == "B_D_K@pm" else 3, label=label)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), handletextpad=0.4, labelspacing=0.3, borderaxespad=0.0,
              handlelength=2.0)
    ax.set_xlim(1, 12)
    ax.set_xticks([2, 4, 6, 8, 10, 12])
    ax.set_ylim(0, None)
    ax.locator_params(axis="y", nbins=4)
    ax.set_xlabel("k (Å$^{-1}$)")
    ax.set_ylabel("EXAFS error, ε")
    return {"k_centres": centers.tolist(), "eps_by_k": out}


def ladder(fig):
    """Mean EXAFS error of each model (and, for the numbers file only, the XANES means of four of them)."""
    n = len(LADDER)
    ax = axes_mm(fig, 133.0, 13.0, 43.0, 40.0)
    vals = {m: float(np.mean(S.site_error(m, "EXAFS"))) for m, *_ in LADDER}
    top = max(vals.values())
    for row, (m, lab, c, paths) in enumerate(LADDER):
        yv = n - 1 - row
        ax.barh(yv, vals[m], height=0.62, color=c if paths else "white", edgecolor=c, lw=0.8, zorder=3,
                ls=BROAD_LS if m == "B_C@pm" else "-")
        ax.text(vals[m] + top * 0.03, yv, f"{vals[m]:.3f}", va="center", ha="left", color=GREY)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[1] for r in LADDER][::-1], linespacing=1.0)
    ax.set_xlim(0, top * 1.3)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xticklabels(["0", "0.1", "0.2", "0.3"])
    ax.set_xlabel("Mean EXAFS error, ε")
    xanes = {m: float(np.mean(S.site_error(m, "XANES"))) for m in ("A_L@xs", "D", "B", "B_D")}
    return {"EXAFS": vals, "XANES": xanes}


def main():
    apply_style()
    name, i, n_ok = pick_site()
    fig = plt.figure(figsize=(WIDTH_MM * MM, H_MM * MM))
    traces(fig, name, i, SERIES, 13.0, 103.0, 20.5, 2.0, 109.0, 1)
    by_k = error_by_k(fig)
    means = ladder(fig)
    for letter, (xl, yl) in zip("abc", [(1, 109), (88, 109), (88, 56)]):
        panel_letter(fig, letter, xl, yl, H_MM)
    report = save(fig, STEM)
    print(json.dumps({k: report[k] for k in report if k != "outputs"}, indent=1)[:2500])
    models = sorted({m for m, *_ in BY_K} | {m for m, *_ in LADDER})
    e = {m: float(S.site_error(m, "EXAFS")[i]) for m in models}
    numbers = {"site": str(name), "eligible_sites": n_ok, "site_eps_exafs": e, "mean_eps": means, **by_k}
    (OUT / f"{STEM}.numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("site:", name, e)
    return numbers


if __name__ == "__main__":
    main()
