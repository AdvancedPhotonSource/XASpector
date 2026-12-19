"""Drawing pieces shared by the figures: a site's real cluster as a ball-and-stick projection, the neighbour-distance
channel of a site, and the Fourier transform of an EXAFS spectrum for display."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

PERIODIC = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y "
            "Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os "
            "Ir Pt Au Hg Tl Pb Bi").split()
SYMBOL = {i + 1: s for i, s in enumerate(PERIODIC)}
Z_OF = {s: i + 1 for i, s in enumerate(PERIODIC)}
# Display colours of the elements (structure panels only; the series colours of figstyle keep their meanings).
ELEMENT_COLOR = {"O": "#F2A0A6", "H": "#FFFFFF", "Li": "#9BD3A8", "F": "#B9E3A0", "Ba": "#7FC4C9", "Sr": "#7FC4C9",
                 "La": "#7FC4C9", "Na": "#C7B4E8", "K": "#C7B4E8", "Ca": "#A9C6E8", "P": "#F4C27A", "S": "#F2DC7A",
                 "Si": "#D8C49A", "Al": "#C9C9D6", "Mg": "#B5D99C", "C": "#9A9A9A", "N": "#9BB7E8", "B": "#E8C1A0",
                 "Cl": "#A8E0A0", "Sb": "#C9A9DC", "Cs": "#C7B4E8", "Se": "#E8B86A", "Br": "#C98A6A", "I": "#B48AC9"}
METAL_COLOR = "#B8BEC8"
ABSORBER_COLOR = "#2F3747"
# Covalent radii (A, Cordero et al. 2008), Pauling electronegativities, and Z: the channel's four weightings.
COV = {1: 0.31, 3: 1.28, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11,
       15: 1.07, 16: 1.05, 17: 1.02, 19: 2.03, 20: 1.76, 22: 1.60, 23: 1.53, 24: 1.39, 25: 1.39, 26: 1.32, 27: 1.26,
       28: 1.24, 29: 1.32, 30: 1.22, 34: 1.20, 35: 1.20, 38: 1.95, 51: 1.39, 53: 1.39, 55: 2.44, 56: 2.15, 57: 2.07, 74: 1.62}


def element_color(z, absorber=False):
    if absorber:
        return ABSORBER_COLOR
    s = SYMBOL.get(int(z), "")
    return ELEMENT_COLOR.get(s, METAL_COLOR)


def _view_rotation(pos, z, elev=18.0, azim=28.0):
    """Align the first coordination shell's principal axes with x, y, z, then tilt for a readable perspective."""
    d = np.linalg.norm(pos, axis=1)
    first = (d > 0.1) & (d < np.sort(d[d > 0.1])[0] * 1.25)
    if first.sum() >= 3:
        _, _, vt = np.linalg.svd(pos[first] - pos[first].mean(0))
        base = vt
    else:
        base = np.eye(3)
    a, e = np.radians(azim), np.radians(elev)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ rz @ base


def draw_cluster(ax, z, pos, absorber_index, rmax=4.0, slab=None, bond_max=2.45, scale=0.42, elev=18.0, azim=28.0,
                 label_absorber=None, edge_lw=0.4, anions=(8, 9, 16, 17, 7)):
    """Ball-and-stick projection of the atoms within rmax of the absorber (optionally a slab |depth| < slab), drawn
    back to front with lighter far atoms; bonds join the absorber's metal-anion and cation-anion pairs under bond_max."""
    rot = _view_rotation(pos, z, elev, azim)
    p = pos @ rot.T
    d = np.linalg.norm(pos, axis=1)
    keep = d <= rmax
    if slab is not None:
        keep &= np.abs(p[:, 2]) <= slab
    idx = np.where(keep)[0]
    p, zz = p[idx], z[idx]
    ab = int(np.where(idx == absorber_index)[0][0])
    depth = p[:, 2]
    span = max(depth.max() - depth.min(), 1e-6)
    fade = 0.55 * (depth.max() - depth) / span  # 0 near, 0.55 far
    fade[ab] = 0.0  # the absorber stays at full colour whatever its depth
    anion = np.isin(zz, anions)
    items = []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if anion[i] == anion[j]:
                continue
            r = np.linalg.norm(p[i] - p[j])
            if r < bond_max and zz[i] != 1 and zz[j] != 1:
                items.append(((depth[i] + depth[j]) / 2 - 0.01, "bond", i, j))
            elif r < 1.15 and (zz[i] == 1 or zz[j] == 1):
                items.append(((depth[i] + depth[j]) / 2 - 0.01, "bond", i, j))
    for i in range(len(idx)):
        items.append((depth[i], "atom", i, None))
    items.sort(key=lambda t: t[0])
    for _, kind, i, j in items:
        if kind == "bond":
            f = (fade[i] + fade[j]) / 2
            c = np.array([0.45, 0.47, 0.52]) * (1 - f) + f
            ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color=c, lw=0.9, solid_capstyle="round", zorder=2)
        else:
            rad = scale * (0.55 + 0.45 * COV.get(int(zz[i]), 1.2)) * (1.25 if i == ab else 1.0)
            fc = np.array(matplotlib_rgb(element_color(zz[i], i == ab)))
            fc = fc * (1 - fade[i]) + fade[i]
            ec = np.array([0.18, 0.2, 0.24]) * (1 - fade[i]) + fade[i]
            ax.add_patch(Circle((p[i, 0], p[i, 1]), rad, facecolor=fc, edgecolor=ec, lw=edge_lw,
                                zorder=3.5 if i == ab else 3))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    lim = rmax + 0.6
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    if label_absorber:
        ax.text(p[ab, 0], p[ab, 1], label_absorber, color="white", ha="center", va="center", fontsize=6.0,
                fontweight="bold", zorder=4)
    return p, zz, ab


def element_key(ax, zz, ab, y=0.0):
    """Name the colours of a drawn cluster's other atoms in a row beneath it, one entry per colour."""
    groups = {}
    for i, t in enumerate(zz):
        if i != ab:
            groups.setdefault(element_color(t), set()).add(int(t))
    handles = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc=c, mec="#2E333D", mew=0.4,
                      label=", ".join(SYMBOL[t] for t in sorted(zs)))
               for c, zs in sorted(groups.items(), key=lambda g: min(g[1]))]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(handles), frameon=False,
              fontsize=6.0, handletextpad=0.05, columnspacing=0.5, borderaxespad=0.0, borderpad=0.0)


def cluster_from_structure(entry, element, rmax=4.0):
    """Atoms within rmax of the first site of element in a stored structure (lattice matrix and Cartesian sites):
    atomic numbers and positions with the absorber at the origin, and the absorber's index."""
    lat = np.array(entry["structure"]["lattice"]["matrix"])
    sites = entry["structure"]["sites"]
    z = np.array([Z_OF[s["species"][0]["element"]] for s in sites])
    xyz = np.array([s["xyz"] for s in sites])
    centre = xyz[int(np.where(z == Z_OF[element])[0][0])]
    n = np.ceil(rmax / np.linalg.norm(lat, axis=1)).astype(int) + 1
    shifts = np.array(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij")).reshape(3, -1).T @ lat
    pos = (xyz[None, :, :] + shifts[:, None, :]).reshape(-1, 3) - centre
    zz = np.tile(z, len(shifts))
    keep = np.linalg.norm(pos, axis=1) <= rmax
    pos, zz = pos[keep], zz[keep]
    return zz, pos, int(np.argmin(np.linalg.norm(pos, axis=1)))


def matplotlib_rgb(c):
    from matplotlib.colors import to_rgb
    return to_rgb(c)


def distance_channel(z, pos, weight="count", sigma=0.02, rmin=0.5, rmax=9.0, step=0.02):
    """The neighbour-distance channel of a site: unnormalized Gaussians of width sigma at every neighbour distance in
    (rmin, rmax], each weighted by 1, Z/100, the Pauling electronegativity or the covalent radius."""
    grid = np.arange(rmin + step, rmax + step / 2, step)
    d = np.linalg.norm(pos, axis=1)
    m = (d > rmin) & (d <= rmax)
    w = {"count": np.ones(m.sum()), "Z": z[m] / 100.0, "radius": np.array([COV.get(int(x), 1.2) for x in z[m]])}[weight]
    g = np.exp(-0.5 * ((grid[:, None] - d[m][None, :]) / sigma) ** 2) @ w
    return grid, g


def exafs_ft(k, k2chi, kmin=2.0, kmax=11.5, dk=1.0, rgrid=None):
    """|chi(R)| of k^2 chi(k) with a Hanning-sill window, for display (no phase correction)."""
    if rgrid is None:
        rgrid = np.linspace(0, 6, 301)
    w = np.zeros_like(k)
    up = (k >= kmin) & (k < kmin + dk)
    flat = (k >= kmin + dk) & (k <= kmax - dk)
    down = (k > kmax - dk) & (k <= kmax)
    w[up] = np.sin(np.pi / 2 * (k[up] - kmin) / dk) ** 2
    w[flat] = 1.0
    w[down] = np.cos(np.pi / 2 * (k[down] - (kmax - dk)) / dk) ** 2
    dkk = np.gradient(k)
    ft = (w * k2chi * dkk)[None, :] * np.exp(2j * rgrid[:, None] * k[None, :])
    return rgrid, np.abs(ft.sum(1)) / np.sqrt(np.pi)
