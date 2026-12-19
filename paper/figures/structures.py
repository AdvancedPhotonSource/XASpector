"""Pretty Crystal renders of the specimens' local structures, and their placement in the figures.

A job is a site's stored cluster (sitedata.cluster) or a standard's atoms cut from its periodic structure
(figparts.cluster_from_structure), turned as in the earlier drawings (the first shell's principal axes, then a tilt)
so that the reader looks down +z. The renders the paper uses are kept in renders/. render() runs render.py with Pretty
Crystal's own Python (XASPECTOR_PRETTY_CRYSTAL_PY) on every job not yet rendered there (the same job, colours
included), all in one browser session; place() draws a render into an axes,
cropped to a square centred on the absorber, with a key of the elements in their rendered colours beneath.

Atoms are coloured by role, never by element (palette.ELEMENT_ROLE): the absorbing atom and its coordination polyhedron indigo, the
absorbing element's other sites indigo at partial alpha, the most numerous other cation dark grey and any further
cation mid grey, the most numerous anion light grey and any further anion paler grey. Every atom has one radius, as in
Fig. 1 and the jaxas paper. The cluster keeps the first shell (atoms nearer than 1.25 times the nearest neighbour, the
rule of the shell labels), the cations within 3.5 A and hydrogens bonded to a kept atom; the absorber is bonded to its whole first shell and only its
polyhedron is drawn. Every inset is a square INSET_HALF_A wide on each side of the absorber, one scale per figure.
"""
import json
import os
import subprocess
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D

import figparts as P
from palette import ELEMENT_ROLE, GREY, INDIGO, element_colors

HERE = Path(__file__).resolve().parent
RENDERS = HERE / "renders"
PRC_PY = os.environ.get("XASPECTOR_PRETTY_CRYSTAL_PY")  # Pretty Crystal's Python, needed only for a new render

ANIONS = (7, 8, 9, 15, 16, 17, 34, 35, 53)
ANION_SYMBOLS = {P.SYMBOL[a] for a in ANIONS} | {"H"}
INSET_HALF_A = 4.0  # every inset is a square 8 A wide centred on the absorber: one scale in every figure


def select(z, pos, absorber, cation_r=3.5):
    """Indices kept: first shell, cations within cation_r and the hydrogens bonded to a kept atom."""
    d = np.linalg.norm(pos - pos[absorber], axis=1)
    near = np.sort(d[d > 0.1])[0]
    first = (d > 0.1) & (d < near * 1.25)
    cation = ~np.isin(z, ANIONS) & (z != 1) & (d > 0.1) & (d <= cation_r) & ~first
    keep = first | cation
    keep[absorber] = True
    hyd = (z == 1) & ~keep
    for i in np.where(hyd)[0]:
        if (np.linalg.norm(pos[keep] - pos[i], axis=1) < 1.15).any():
            keep[i] = True
    return np.where(keep)[0]


def cluster_job(jid, z, pos, absorber, elev=18.0, azim=28.0, **extra):
    """A render job for the site's cluster (select), coloured by role."""
    rot = P._view_rotation(pos, z, elev, azim)
    idx = select(z, pos, absorber)
    species = [P.SYMBOL[int(t)] for t in z[idx]]
    ab = int(np.where(idx == absorber)[0][0])
    metal = species[ab]
    d = np.linalg.norm(pos[idx] - pos[absorber], axis=1)
    shell = np.where((d > 0.1) & (d < np.sort(d[d > 0.1])[0] * 1.25))[0]

    def by_count(group):  # the most numerous first, then by atomic number
        return sorted(group, key=lambda e: (-species.count(e), P.Z_OF[e]))
    cations = by_count({e for e in species if e not in ANION_SYMBOLS and e != metal})
    anions = by_count({e for e in species if e in ANION_SYMBOLS})
    job = {"id": jid, "species": species, "positions": (pos[idx] @ rot.T).tolist(), "absorber": ab,
           "colors": element_colors(metal, cations, anions), "shell": shell.tolist(), "width": 1600, "height": 1600}
    if species.count(metal) > 1:
        job["others"] = ELEMENT_ROLE["absorber_other"]
    return {**job, **extra}


def render(jobs):
    """Render each job unless this same job, colours included, is already rendered (the cache is keyed on the whole
    job, not its id; see same())."""
    def spec(j):
        return json.dumps(j, sort_keys=True)

    def same(saved, j):
        """The same atoms, colours and view settings, the interatomic distances to 1e-4 angstrom: the released
        clusters are stored in single precision, and for a symmetric first shell (a regular octahedron) the view's
        principal axes, and so the turned positions, may differ by more without changing the structure drawn."""
        rest = lambda d: {k: v for k, v in d.items() if k != "positions"}  # noqa: E731
        dist = lambda p: np.linalg.norm(np.asarray(p)[:, None] - np.asarray(p)[None], axis=-1)  # noqa: E731
        return rest(saved) == json.loads(spec(rest(j))) and np.allclose(dist(saved["positions"]), dist(j["positions"]),
                                                                        atol=1e-4)

    def cached(j):
        sj = RENDERS / f"{j['id']}.job.json"
        return (RENDERS / f"{j['id']}.json").exists() and sj.exists() and same(json.loads(sj.read_text()), j)

    todo = [j for j in jobs if not cached(j)]
    if not todo:
        return
    if not PRC_PY:
        raise FileNotFoundError(f"no render in {RENDERS} for {', '.join(j['id'] for j in todo)}: the site or view differs "
                                "from the paper's; set XASPECTOR_PRETTY_CRYSTAL_PY to Pretty Crystal's Python to render it")
    RENDERS.mkdir(parents=True, exist_ok=True)
    path = RENDERS / "_jobs.json"
    path.write_text(json.dumps(todo))
    subprocess.run([PRC_PY, str(HERE / "render.py"), str(path), str(RENDERS)], check=True,
                   cwd=Path(PRC_PY).parents[2])
    path.unlink()
    for j in todo:
        (RENDERS / f"{j['id']}.job.json").write_text(spec(j))


def meta(jid):
    return json.loads((RENDERS / f"{jid}.json").read_text())


def place(ax, jid, key=True, key_y=0.0, pad=0.03, half_A=None, key_ncol=None):
    """Draw render jid into ax, cropped square around the structure (or, with half_A, a square of that half-width in A
    centred on the absorber, so that insets share one scale), with the element key beneath."""
    m = meta(jid)
    img = mpimg.imread(RENDERS / f"{jid}.png")
    ys, xs = np.where(img[..., 3] > 0.02)
    assert len(xs), f"empty render {jid}"
    if half_A == "figure":  # one scale in every figure
        half_A = INSET_HALF_A
    if half_A is None:
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) * (0.5 + pad)
    else:
        cx, cy = m["absorber_px"][:2]
        half = half_A * m["px_per_A"]
    ax.imshow(img, interpolation="antialiased")
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy + half, cy - half)
    ax.set_aspect("equal")
    ax.axis("off")
    if key:
        handles, labels = key_handles(jid)
        ax.legend(handles=handles, labels=labels, handler_map=KEY_HANDLER, loc="upper center",
                  bbox_to_anchor=(0.5, key_y), ncol=key_ncol or len(handles), frameon=False, fontsize=6.0,
                  handlelength=1.0, handletextpad=0.2, columnspacing=0.5, borderaxespad=0.0, borderpad=0.0)
    return m


def figure_half(jids):
    """One scale for a figure's insets that clips none of them: the fixed half-width, or the smallest square centred on
    the absorbers that holds every render when that is larger, so that no
    structure is cut off."""
    return max(INSET_HALF_A, common_half(jids))


def common_half(jids, pad=0.03):
    """The half-width in A of the smallest square, centred on each absorber, that holds every render in jids: passed
    as place(half_A=...) it gives a figure's insets one scale."""
    out = 0.0
    for jid in jids:
        m = meta(jid)
        img = mpimg.imread(RENDERS / f"{jid}.png")
        ys, xs = np.where(img[..., 3] > 0.02)
        u, v = m["absorber_px"][:2]
        out = max(out, max(np.abs(xs - u).max(), np.abs(ys - v).max()) / m["px_per_A"])
    return out * (1 + pad)


def key_handles(jid):
    """Legend handles in the rendered colours: the absorbing element (its absorbing atom's indigo, with the lighter
    indigo of its other sites beside it when the cluster holds any), then the anions and the other cations, each most
    numerous first (the job's colour order). Pass handler_map=KEY_HANDLER to the legend."""
    job = json.loads((RENDERS / f"{jid}.job.json").read_text())
    ab = job["species"][job["absorber"]]
    colors = dict(job["colors"])
    order = [ab] + [e for e in colors if e != ab and e in ANION_SYMBOLS] + \
            [e for e in colors if e != ab and e not in ANION_SYMBOLS]

    def dot(c, label=None):
        return Line2D([], [], ls="none", marker="o", ms=3.4, mfc=c, mec=GREY, mew=0.45, label=label)
    out = [dot(colors[e], e) for e in order]
    if "others" in job:  # the render's light indigo is indigo at 55% composited over white; a flat disc takes the alpha
        out[0] = (dot(colors[ab]), dot(to_rgba(INDIGO, 0.55)))
    return out, order


class _Pair(HandlerBase):
    """The absorbing element's key entry: its two indigos side by side, apart (overlapping, they look like a
    misprint). The first entry of a key, so the dot left of its box overlaps nothing."""
    def create_artists(self, legend, orig, xdescent, ydescent, width, height, fontsize, trans):
        y = height / 2 - ydescent
        return [Line2D([x], [y], ls="none", marker="o", ms=h.get_markersize(), mfc=h.get_markerfacecolor(),
                       mec=h.get_markeredgecolor(), mew=h.get_markeredgewidth(), transform=trans)
                for x, h in zip((-width * 0.2 - xdescent, width * 0.6 - xdescent), orig)]  # the first reaches left of the box


KEY_HANDLER = {tuple: _Pair()}
