"""Fig. 1: the model's inputs and outputs on hematite's Fe site (alpha-Fe2O3, mp-19770_000, a released test site).

The diagram is the hand-authored template fig1_paths.template.svg; only the data glyphs are computed and filled in:
the site's FEFF XANES and EXAFS with our models' predictions (XANES: SevenNet-Omni features with the RDF; EXAFS: with
the RDF and the paths), the site's RDF in its four weightings (count, Z/100, Pauling electronegativity, covalent radius;
0.02 angstrom Gaussians), the three kinds' summed path signals of its EXAFS path input (xaspector.paths), and its
Pretty Crystal render (renders/fig1_hematite: a slab through the absorber) with the first-shell Fe-O bonds in
their two distance groups and the strongest double-scattering path through a first-shell O and an Fe drawn on it.
The features are a schematic. Exported with rsvg-convert (librsvg).

    python paper/figures/fig1_paths.py
"""
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figparts as FP  # noqa: E402
import sitedata as S  # noqa: E402
from figstyle import OUT  # noqa: E402
from palette import BLUE, GREEN, GREY_LIGHT, WHITE  # noqa: E402
from xaspector import paths as XP  # noqa: E402

HERE = Path(__file__).resolve().parent
RENDERS = HERE / "renders"
STEM = "fig1"
SITE_NAME = "mp-19770_000"
MODELS = {"XANES": "B_D", "EXAFS": "B_D_K"}  # our models: features with the RDF; with the RDF and the paths
JOB = "fig1_hematite"
PAULING = {8: 3.44, 26: 1.83}  # Pauling electronegativities of hematite's two elements (the RDF's third weight)
GREEN_D, GREEN_L = "#4D7A16", "#95CA42"
SUP = '<tspan baseline-shift="super" font-size="4.5">−1</tspan>'
def site_data():
    """The bundle the fragments are drawn from: the site's spectra and predictions, its RDF in four weightings and its
    neighbour distances, and the render's atoms."""
    names, _, _ = S.labels("XANES")
    i = int(np.flatnonzero(names == SITE_NAME)[0])
    z, pos, _ = S.cluster(SITE_NAME)
    r, g = FP.distance_channel(z, pos, "count")
    d = np.linalg.norm(pos, axis=1)
    m = (d > 0.5) & (d <= 9.0)
    assert set(np.unique(z[m]).tolist()) <= set(PAULING), np.unique(z)
    g_en = np.exp(-0.5 * ((r[:, None] - d[m][None, :]) / 0.02) ** 2) @ np.array([PAULING[int(t)] for t in z[m]])
    job = json.loads((RENDERS / f"{JOB}.job.json").read_text())
    return {"site": SITE_NAME, "z": z, "pos": pos,
            "e": S.xanes_energy("Fe"), "xanes_feff": S.labels("XANES")[1][i], "xanes_pred": S.prediction(MODELS["XANES"], "XANES")[i],
            "k": S.labels("EXAFS")[2], "exafs_feff": S.labels("EXAFS")[1][i], "exafs_pred": S.prediction(MODELS["EXAFS"], "EXAFS")[i],
            "eps_xanes": float(S.site_error(MODELS["XANES"], "XANES")[i]),
            "eps_exafs": float(S.site_error(MODELS["EXAFS"], "EXAFS")[i]),
            "r": r, "g": g, "g_w": [g, FP.distance_channel(z, pos, "Z")[1], g_en, FP.distance_channel(z, pos, "radius")[1]],
            "dist": d[m], "positions": job["positions"], "species": job["species"], "absorber": job["absorber"]}


def path(x, y, box, xlim, ylim):
    x0, y0, w, h = box
    px = x0 + (np.asarray(x) - xlim[0]) / (xlim[1] - xlim[0]) * w
    py = y0 + h - (np.asarray(y) - ylim[0]) / (ylim[1] - ylim[0]) * h
    return "M " + " L ".join(f"{a:.2f},{c:.2f}" for a, c in zip(px, py))


def axis(box, lim, ticks, label, size=6.0, labels=None):
    x0, y0, w, h = box
    yb = y0 + h
    xs = [x0 + (t - lim[0]) / (lim[1] - lim[0]) * w for t in ticks]
    out = [f'<path d="M {x0:.2f},{yb:.2f} L {x0 + w:.2f},{yb:.2f}" stroke="#374151" stroke-width="0.5"/>',
           '<path d="' + " ".join(f"M {x:.2f},{yb:.2f} L {x:.2f},{yb + 2.2:.2f}" for x in xs)
           + '" stroke="#374151" stroke-width="0.5"/>']
    out += [f'<text x="{x:.2f}" y="{yb + 8.6:.2f}" text-anchor="middle" font-size="{size}" fill="#374151">{t}</text>'
            for x, t in zip(xs, labels or ticks)]
    if label:
        out.append(f'<text x="{x0 + w / 2:.2f}" y="{yb + 16.0:.2f}" text-anchor="middle" font-size="{size}" '
                   f'fill="#374151">{label}</text>')
    return "\n  ".join(out)


def spectra(b, box_x, box_e, xanes_axis=True):
    e, k = np.array(b["e"]), np.array(b["k"])
    xf, xp, ef, ep = (np.array(b[n]) for n in ("xanes_feff", "xanes_pred", "exafs_feff", "exafs_pred"))
    xl, yl = (e[0], e[-1]), (0, max(xf.max(), xp.max()) * 1.15)
    m = max(np.abs(ef).max(), np.abs(ep).max()) * 1.12
    return {"XANES_FEFF": path(e, xf, box_x, xl, yl), "XANES_PRED": path(e, xp, box_x, xl, yl),
            "EXAFS_FEFF": path(k, ef, box_e, (0, 12), (-m, m)), "EXAFS_PRED": path(k, ep, box_e, (0, 12), (-m, m)),
            "EXAFS_ZERO": path([0, 12], [0, 0], box_e, (0, 12), (-m, m)),
            "XANES_AXIS": axis(box_x, xl, [7120, 7130, 7140], "Energy (eV)" if xanes_axis else ""),
            "EXAFS_AXIS": axis(box_e, (0, 12), [0, 4, 8, 12], f"k (Å{SUP})")}


def channel(b, box, zoom_box, rlim=(0.5, 5.0), zoom=(1.8, 2.35), bands=True):
    r, g, d = np.array(b["r"]), np.array(b["g"]), np.array(b["dist"])
    sel = (r > rlim[0]) & (r <= rlim[1])
    out = {"CHANNEL": path(r[sel], g[sel], box, rlim, (0, g[sel].max() * 1.05)),
           "CHANNEL_AXIS": axis(box, rlim, [1, 2, 3, 4, 5], "", labels=["1", "2", "3", "4", "5 Å"])}
    rz = np.linspace(*zoom, 400)
    gz = np.exp(-0.5 * ((rz[:, None] - d[None, :]) / 0.02) ** 2).sum(1)
    gc = np.exp(-0.5 * ((rz[:, None] - d[None, :]) / 0.25) ** 2).sum(1)
    top = max(gz.max(), gc.max()) * 1.45
    out["ZOOM_FINE"] = path(rz, gz, zoom_box, zoom, (0, top))
    out["ZOOM_COARSE"] = path(rz, gc, zoom_box, zoom, (0, top))
    x0, y0, w, h = box
    a, c = (x0 + (v - rlim[0]) / (rlim[1] - rlim[0]) * w for v in zoom)
    out["ZOOM_BAND"] = f'<rect x="{a:.2f}" y="{y0:.2f}" width="{c - a:.2f}" height="{h:.2f}" fill="#DCEBC6"/>' if bands else ""
    zx0, zy0, zw, zh = zoom_box
    first = shell_groups(b)
    marks = []
    for (rr, color), anchor, dx in zip(first, ("end", "start"), (1.0, -1.0)):
        x = zx0 + (rr - zoom[0]) / (zoom[1] - zoom[0]) * zw
        marks.append(f'<path d="M {x:.2f},{zy0 + zh:.2f} L {x:.2f},{zy0 + zh + 2.6:.2f}" stroke="{color}" '
                     f'stroke-width="1.2"/>')
        label = f"{rr:.2f}" + (" Å" if anchor == "start" else "")
        marks.append(f'<text x="{x + dx:.2f}" y="{zy0 + zh + 9.0:.2f}" text-anchor="{anchor}" font-size="6" '
                     f'fill="{color}">{label}</text>')
    out["ZOOM_MARKS"] = "\n  ".join(marks)
    if "g_w" in b:  # the four weightings stacked, each scaled to its own height (unweighted on top)
        gw = [np.array(v) for v in b["g_w"]]
        rows, gap = len(gw), 1.5
        hh = (h - gap * (rows - 1)) / rows
        stack = []
        for i, gi in enumerate(gw):
            sub = (x0, y0 + i * (hh + gap), w, hh)
            stack.append(f'<path d="{path(r[sel], gi[sel], sub, rlim, (0, gi[sel].max() * 1.05))}" fill="none" '
                         f'stroke="{("#5E9A1C", "#7DB33A", "#95C552", "#ACD472")[i]}" stroke-width="0.55"/>')
        out["CHANNEL_STACK"] = "\n  ".join(stack)
    return out


def shell_groups(b):
    """The first shell's two Fe-O distance groups (1.98 and 2.13 A in hematite), each with its colour."""
    d = np.sort(np.array(b["dist"]))
    first = d[d < d[0] * 1.25]
    lo, hi = first[first < first.mean()], first[first >= first.mean()]
    return [(float(lo.mean()), GREEN_D), (float(hi.mean()), GREEN_L)]


def export(svg_text, stem, out):
    out.mkdir(parents=True, exist_ok=True)
    svg = out / f"{stem}.svg"
    svg.write_text(svg_text)
    subprocess.run(["rsvg-convert", str(svg), "--width", "2126", "--keep-aspect-ratio", "-b", "white", "-o",
                    str(svg.with_suffix(".png"))], check=True)
    subprocess.run(["rsvg-convert", "-f", "pdf", str(svg), "-o", str(svg.with_suffix(".pdf"))], check=True)


ATOM_R = 0.42
KW = 1  # display weighting of the path traces (k^KW times the input)
# the grid (pt; template comment): inputs x 178-310, plot areas of the three rows, spectra on rows 1 and 3
X0, WIN = 178.0, 132.0
ROWS = (23.0, 89.0, 155.0)  # plot tops; each 34 high
PH = 34.0
SITE = dict(cx=80.0, cy=106.0, scale=8.4, shells=(3, 5, 7, 9))
FEATURE_BOX = (X0, ROWS[0], WIN, PH)
RDF_BOX = (X0, ROWS[1], WIN, PH)
PATH_BOX = (X0, ROWS[2], WIN, PH)
XANES_BOX, EXAFS_BOX = (405.0, ROWS[0], 90.0, PH), (405.0, ROWS[2], 90.0, PH)
STRIP = [["#2A78B5", "#80BFEB", "#C8E3F6", "#4BA3E3", "#AED6F2", "#9BCCEF", "#3389CC", "#D9ECF9", "#6BB4E8", "#AED6F2", "#4BA3E3", "#C8E3F6"],
         ["#9BCCEF", "#4BA3E3", "#D9ECF9", "#80BFEB", "#C8E3F6", "#6BB4E8", "#AED6F2", "#80BFEB", "#D9ECF9", "#4BA3E3", "#C8E3F6", "#9BCCEF"],
         ["#C8E3F6", "#AED6F2", "#80BFEB", "#D9ECF9", "#9BCCEF", "#C8E3F6", "#80BFEB", "#AED6F2", "#C8E3F6", "#D9ECF9", "#9BCCEF", "#AED6F2"],
         ["#D9ECF9", "#C8E3F6", "#AED6F2", "#C8E3F6", "#D9ECF9", "#AED6F2", "#C8E3F6", "#E6F2FB", "#AED6F2", "#C8E3F6", "#D9ECF9", "#C8E3F6"],
         ["#E6F2FB", "#D9ECF9", "#C8E3F6", "#E6F2FB", "#D9ECF9", "#E6F2FB", "#C8E3F6", "#D9ECF9", "#E6F2FB", "#D9ECF9", "#E6F2FB", "#D9ECF9"]]


def _strip_alpha():
    """The schematic's pattern of shades as alphas of the one BLUE, from 0.12 to 0.85 by each band's darkness."""
    lum = np.array([[sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in col] for col in STRIP], float)
    return 0.12 + 0.73 * (lum.max() - lum) / (lum.max() - lum.min())


def cluster(meta, png, cx, cy, scale, shells):
    """The render with the absorber at (cx, cy) pt and scale pt per A, over dotted neutral shell rings."""
    k = scale / meta["px_per_A"]
    u, v = meta["absorber_px"][:2]
    w, h = meta["size_px"]
    parts = [f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{rr * scale:.2f}" fill="none" stroke="{GREY_LIGHT}" '
             f'stroke-width="0.7" stroke-dasharray="0.3,1.6" stroke-linecap="round"/>' for rr in shells]
    data = base64.b64encode(Path(png).read_bytes()).decode()
    parts.append(f'<image x="{cx - u * k:.2f}" y="{cy - v * k:.2f}" width="{w * k:.2f}" height="{h * k:.2f}" '
                 f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{data}"/>')
    return "\n".join(parts)


def features(box):
    """The absorber's features and the mean features of each shell, five columns of twelve bands (schematic)."""
    x0, y0, w, h = box
    cw, gap = 22.6, (w - 5 * 22.6) / 4
    bh = h / 12
    rects, labels = [], []
    for i, col in enumerate(_strip_alpha()):
        x = x0 + i * (cw + gap)
        rects += [f'<rect x="{x:.2f}" y="{y0 + j * bh:.3f}" width="{cw:.2f}" height="{bh:.3f}" fill="{BLUE}" '
                  f'fill-opacity="{a:.2f}"/>' for j, a in enumerate(col)]
        labels.append(f'<text x="{x + cw / 2:.2f}" y="{y0 + h + 8.6:.2f}">{("Fe", "0–3", "3–5", "5–7", "7–9 Å")[i]}</text>')
    return ('<g stroke="#ffffff" stroke-width="0.5">\n    ' + "".join(rects) + '\n  </g>\n  '
            '<g font-size="6.0" fill="#374151" text-anchor="middle">' + "".join(labels) + "</g>")


def mlp(cy):
    """One MLP glyph (4-4-2 nodes) centred at height cy, x 368-388."""
    a, b = (-12, -4, 4, 12), (-6, 6)
    edges = [f"M 368,{cy + i} L 378,{cy + j}" for i in a for j in a] + [f"M 378,{cy + i} L 388,{cy + j}" for i in a for j in b]
    nodes = [f'<circle cx="{x}" cy="{cy + d}" r="2.4"/>' for x, ds in ((368, a), (378, a), (388, b)) for d in ds]
    return (f'<g stroke="#B3B9C3" stroke-width="0.4"><path d="{" ".join(edges)}"/></g>\n  '
            f'<g fill="#ffffff" stroke="#7A8190" stroke-width="0.6">{"".join(nodes)}</g>')


def bonds(b, meta, cx, cy, scale):
    """The absorber's six Fe-O bonds in the RDF's green, by length: the shorter group (1.98 A in hematite) solid, the
    longer (2.13 A) dashed, from the absorber's rim to each O's (the text cites Fig. 1 for the two groups the sharp
    RDF keeps apart)."""
    p = np.array(b["positions"]); a = b["absorber"]
    aff = np.array(meta["affine"]); u, v = meta["absorber_px"][:2]; k = scale / meta["px_per_A"]
    groups = shell_groups(b)
    cut = (groups[0][0] + groups[1][0]) / 2
    dd = np.linalg.norm(p - p[a], axis=1)
    first = np.where((dd > 0.5) & (dd < dd[dd > 0.5].min() * 1.25))[0]
    out = []
    for i in first:
        pu, pv = aff @ np.r_[p[i], 1.0]
        end = np.array((cx + (pu - u) * k, cy + (pv - v) * k))
        c = np.array((cx, cy))
        unit = (end - c) / np.linalg.norm(end - c)
        s0, s1 = c + unit * (ATOM_R * scale + 1.2), end - unit * ATOM_R * scale  # halos clear of the absorber
        dash = '' if dd[i] < cut else ' stroke-dasharray="1.5,1.0"'
        seg = f'M {s0[0]:.2f},{s0[1]:.2f} L {s1[0]:.2f},{s1[1]:.2f}'
        out.append(f'<path d="{seg}" stroke="{WHITE}" stroke-width="2.2" stroke-linecap="butt"/>')
        out.append(f'<path d="{seg}" stroke="{GREEN}" stroke-width="1.0"{dash}/>')
    return "\n".join(out), sorted(float(dd[i]) for i in first)


def drawn_path(b, meta, cx, cy, scale):
    """Absorber -> O -> Fe -> absorber: among the slab's atoms (those drawn), the double-scattering path through a
    first-shell O and an Fe with the largest plane-wave amplitude at k = 8 per A (xaspector.paths.amplitude); in pt."""
    p = np.array(b["positions"]); sp = np.array(b["species"]); a = b["absorber"]
    aff = np.array(meta["affine"]); u, v = meta["absorber_px"][:2]; k = scale / meta["px_per_A"]
    r = np.linalg.norm(p - p[a], axis=1)
    best = None
    for i in np.flatnonzero((sp == "O") & (r > 0.5) & (r < 2.2)):
        for j in np.flatnonzero((sp == "Fe") & (r > 0.5)):
            rij = np.linalg.norm(p[i] - p[j]); reff = (r[i] + r[j] + rij) / 2
            if reff > 8.5:
                continue
            vi, vj = p[i] - p[a], p[j] - p[a]
            at_i = np.arccos(np.clip(np.dot(-vi, vj - vi) / (r[i] * rij), -1, 1))  # interior angle at O
            at_j = np.arccos(np.clip(np.dot(-vj, vi - vj) / (r[j] * rij), -1, 1))  # interior angle at Fe
            amp = XP.amplitude(np.array([[8.0, 26.0, 0.0]]), np.array([[np.pi - at_i, np.pi - at_j, 0.0]]),
                              np.array([r[i] * rij * r[j]]), np.array([2.0]), np.array([reff]), 8.0)[0]
            if best is None or amp > best[0]:
                best = (amp, i, j, reff, np.degrees(np.pi - at_i), np.degrees(np.pi - at_j))
    amp, i, j, reff, bi, bj = best
    pts = [np.array((cx + (pu - u) * k, cy + (pv - v) * k)) for pu, pv in (aff @ np.c_[p[[a, i, j]], np.ones(3)].T).T]
    rim = ATOM_R * scale  # leave and return at the absorber sphere's rim, so that the sphere stays whole
    ends = [pts[0] + rim * (q - pts[0]) / np.linalg.norm(q - pts[0]) for q in (pts[1], pts[2])]
    d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in (ends[0], pts[1], pts[2], ends[1]))
    svg = (f'<path d="{d}" fill="none" stroke="{GREEN}" stroke-opacity="0.45" stroke-width="3.0" '
           f'stroke-linejoin="round" stroke-linecap="round"/>')
    return svg, {"O": int(i), "Fe": int(j), "reff": float(reff), "amp8": float(amp), "deflections_deg": [float(bi), float(bj)]}


def path_strip(b, box, kmin=2.0):
    """The three kinds' summed signals (sine parts) of hematite's path input as the MLP is given them (already in the
    units of k^2 chi), stacked like the RDF, each scaled to its own largest value, from k = 2 per A (below it the
    screened-atom amplitude of every path grows steeply)."""
    rows, k = XP.row(b["z"], b["pos"], "EXAFS").reshape(3, 2, -1), XP.KGRID
    x0, y0, w, h = box
    lane = h / 3
    sel = k >= kmin - 1e-9
    out = []
    for n, s in enumerate(rows[:, 0]):
        yc = y0 + lane * (n + 0.5)
        sub = (x0, yc - lane * 0.48, w, lane * 0.96)
        s = s * k ** KW
        m = np.abs(s[sel]).max()
        out.append(f'<path d="{path(k[sel], s[sel], sub, (kmin, 12), (-m, m))}" fill="none" '
                   f'stroke="{GREEN}" stroke-width="0.7"/>')
    return "\n  ".join(out), axis((x0, y0, w, h), (kmin, 12), [2, 4, 6, 8, 10, 12], "",
                                    labels=["2", "4", "6", "8", "10", "12 Å" + SUP])


def main():
    b = site_data()
    meta = json.loads((RENDERS / f"{JOB}.json").read_text())
    v = {"CLUSTER": cluster(meta, RENDERS / f"{JOB}.png", **SITE)}
    v.update(spectra(b, XANES_BOX, EXAFS_BOX))
    e = np.array(b["e"])
    v["XANES_AXIS"] = axis(XANES_BOX, (e[0], e[-1]), [7120, 7130, 7140], "Energy (eV)")
    v["EXAFS_AXIS"] = axis(EXAFS_BOX, (0, 12), [0, 4, 8, 12], "k (Å" + SUP + ")")
    v.update(channel(b, RDF_BOX, RDF_BOX, bands=False))
    for shade in ("#5E9A1C", "#7DB33A", "#95C552", "#ACD472"):  # the four weightings in one green, told apart by place
        assert v["CHANNEL_STACK"].count(shade) == 1
        v["CHANNEL_STACK"] = v["CHANNEL_STACK"].replace(shade, GREEN)
    svg_bonds, lengths = bonds(b, meta, SITE["cx"], SITE["cy"], SITE["scale"])
    svg_path, info = drawn_path(b, meta, SITE["cx"], SITE["cy"], SITE["scale"])
    v["CLUSTER"] += "\n" + svg_path + "\n" + svg_bonds  # the path's band under the bonds
    v["PATH_STRIP"], v["PATH_AXIS"] = path_strip(b, PATH_BOX)
    v["FEATURES"] = features(FEATURE_BOX)
    v["MLPS"] = mlp(40) + "\n  " + mlp(172)
    export(fill(HERE / "fig1_paths.template.svg", v), STEM, OUT)
    numbers = {"site": SITE_NAME, "models": MODELS, "eps_xanes": b["eps_xanes"], "eps_exafs": b["eps_exafs"],
               "bond_lengths": [round(x, 3) for x in lengths], "drawn_path": info}
    (OUT / f"{STEM}.numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    return numbers


def fill(template, values):
    t = Path(template).read_text()
    for key, val in values.items():
        t = t.replace(f"@@{key}@@", val)
    assert "@@" not in t, t[t.index("@@") - 40:t.index("@@") + 40]
    return t


if __name__ == "__main__":
    main()
