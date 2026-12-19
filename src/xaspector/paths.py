"""Multiple-scattering path inputs, estimated from the positions and elements of the atoms alone (no FEFF quantity).

The paths through two neighbours i and j of the absorber 0, of three kinds:
  DS  0 -> i -> j -> 0          unordered pair, degeneracy 2, R_eff = (r_i + r_j + r_ij) / 2, scattering at i and j
  TS  0 -> i -> j -> i -> 0     ordered pair,   degeneracy 1, R_eff = r_i + r_ij, at i (twice) and at j (backwards)
  TA  0 -> i -> 0 -> j -> 0     unordered pair, degeneracy 2, R_eff = r_i + r_j, at i and j (backwards) and at 0
(R_eff is the half path length.) Each path's amplitude is the plane-wave estimate

    A(k) = deg * prod_scatterings f_Z(beta, k) / prod_legs rho * exp(-2 R_eff / LAMBDA),

with f_Z(beta, k) the first Born amplitude of a screened Coulomb (Thomas-Fermi) atom, set by its atomic number Z, the
scattering angle beta and k alone: f = (2 Z / a0) / (q^2 + a^-2), q = 2 k sin(beta / 2), a = 0.8853 a0 Z^(-1/3).
A path is kept when its half path length is within the region's range and its amplitude reaches KEEP (0.5%) of the
site's strongest single-scattering amplitude at a reference wavenumber (EXAFS: any of 3, 6, 9 and 12 per angstrom;
XANES: 2 per angstrom). Paths through three distinct scatterers and paths of five or more legs are not enumerated.

Inputs (kind-major blocks, DS, TS, TA):
  EXAFS ("K", to 8.5 angstrom): sum_p k A_p(k) sin(2 k R_eff) and the same with cos, on 0.1 to 12 per angstrom every
        0.1: 3 x 2 x 120 = 720 columns. The sine sum is each path's term in the EXAFS equation without its phase shift,
        times k^2 like the target; the cosine lets the network shift the phase of the summed signal.
  XANES ("W", to 6 angstrom): sum_p A_p(2 per angstrom) times a Gaussian of standard deviation 0.02 angstrom at R_eff,
        on 1.5 to 6 angstrom every 0.02 (the RDF's resolution): 3 x 226 = 678 columns.
Controls of the SI: "W" to 8.5 angstrom (XANES), and single scattering from each neighbour in the same form ("SW", one
block on the RDF's grid; "SK", sine and cosine).
"""
from __future__ import annotations

import math

import numpy as np

A0 = 0.529177            # Bohr radius, angstrom
LAMBDA = 8.0             # photoelectron mean free path, angstrom
KEEP = 0.005             # a path is kept at this fraction of the strongest single-scattering amplitude
K_BAND = (3.0, 6.0, 9.0, 12.0)
K_REF = {"EXAFS": 8.0, "XANES": 2.0}
KINDS = ("DS", "TS", "TA")
WIDTH = 0.02
KGRID = np.round(0.1 * np.arange(1, 121), 10)
SS_RMAX = 9.0            # the RDF's atoms and grid end
# The released model's path input of each region: (encoding, range of the half path length in angstrom).
MODEL_PATHS = {"EXAFS": ("K", 8.5), "XANES": ("W", 6.0)}


def rgrid(rmax: float, start: float = 1.5) -> np.ndarray:
    return np.round(start + WIDTH * np.arange(int(round((rmax - start) / WIDTH)) + 1), 10)


SS_GRID = rgrid(SS_RMAX, 0.5)  # the RDF's grid


def width(encoding: str, rmax: float) -> int:
    return {"W": len(KINDS) * len(rgrid(rmax)), "K": len(KINDS) * 2 * len(KGRID), "SW": len(SS_GRID),
            "SK": 2 * len(KGRID)}[encoding]


def gaussians(centres, weights, grid):
    """sum_p weights_p exp(-0.5 ((grid - centres_p) / WIDTH)^2), each Gaussian evaluated within 8 standard deviations of
    its centre (beyond, it is below 1.3e-14 of its peak); grid is evenly spaced by WIDTH."""
    out = np.zeros(len(grid))
    if not len(centres):
        return out
    c = np.rint((centres - grid[0]) / WIDTH).astype(int)
    idx = c[:, None] + np.arange(-8, 9)[None, :]
    ok = (idx >= 0) & (idx < len(grid))
    g = np.exp(-0.5 * ((grid[np.clip(idx, 0, len(grid) - 1)] - centres[:, None]) / WIDTH) ** 2) * weights[:, None]
    return np.bincount(idx[ok], g[ok], minlength=len(grid))


def born(z, beta, k):
    """|f| (angstrom) of a screened Coulomb atom of atomic number z for deflection beta (rad) at wavenumber k (1/A)."""
    z = np.asarray(z, float)
    inv_a2 = (z ** (1.0 / 3.0) / (0.8853 * A0)) ** 2
    return (2.0 * z / A0) / ((2.0 * k * np.sin(beta / 2.0)) ** 2 + inv_a2)


def _geometry(z, xyz, rmax):
    v = np.asarray(xyz, float)[1:] - np.asarray(xyz, float)[0]
    zz = np.asarray(z)[1:].astype(float)
    r = np.linalg.norm(v, axis=1)
    keep = (r > 0.5) & (r <= rmax)
    return v[keep], zz[keep], r[keep], float(np.asarray(z)[0])


def amplitude(zs, beta, legs, deg, reff, k):
    """A_p(k) for scalar k ([paths]) or an array of k ([paths, len(k)]); a zs slot of 0 is an unused scattering."""
    k = np.asarray(k, float)
    used = zs > 0
    zsafe = np.where(used, zs, 1.0)
    c = np.where(used, 2.0 * zsafe / A0, 1.0)
    u = np.where(used, (2.0 * np.sin(beta / 2.0)) ** 2, 0.0)
    v = np.where(used, (zsafe ** (1.0 / 3.0) / (0.8853 * A0)) ** 2, 1.0)
    scale = deg / legs * np.exp(-2 * reff / LAMBDA)
    if k.ndim == 0:
        return scale * np.prod(c / (k * k * u + v), axis=1)
    return scale[:, None] * np.prod(c[:, :, None] / ((k * k)[None, None, :] * u[:, :, None] + v[:, :, None]), axis=1)


def paths(z, xyz, region, rmax, keep=KEEP, band=None):
    """One site's kept paths: kind (0 DS, 1 TS, 2 TA), reff, the scatterers' atomic numbers zs [paths, 3] (0 where a
    slot is unused), the scattering angles beta [paths, 3], the product of leg lengths and the degeneracy; with the
    single-scattering atoms (0.5 < r <= 9 angstrom) and the strongest single-scattering amplitude at the reference k."""
    _, zs9, r9, _ = _geometry(z, xyz, SS_RMAX)
    ss = {"r": r9, "z": zs9}
    v, zz, r, z0 = _geometry(z, xyz, rmax)
    kref = K_REF[region]
    ks = np.asarray(band if band is not None else (kref,), float)
    empty = {"kind": np.zeros(0, int), "reff": np.zeros(0), "zs": np.zeros((0, 3)), "beta": np.zeros((0, 3)),
             "legs": np.zeros(0), "deg": np.zeros(0)}
    if len(r) == 0:
        return empty, ss, 0.0
    refs = (born(zz[:, None], math.pi, ks[None, :]) / r[:, None] ** 2 * np.exp(-2 * r[:, None] / LAMBDA)).max(0)
    ref = float((born(zz, math.pi, kref) / r ** 2 * np.exp(-2 * r / LAMBDA)).max())
    if len(r) < 2:
        return empty, ss, ref
    d = v[None, :, :] - v[:, None, :]  # d[i, j] = v_j - v_i
    rij = np.linalg.norm(d, axis=2)
    np.fill_diagonal(rij, 1.0)
    cos_i = np.einsum("ik,ijk->ij", -v, d) / (r[:, None] * rij)  # interior angle at i between 0 and j
    at_i = np.arccos(np.clip(cos_i, -1.0, 1.0))
    at_0 = np.arccos(np.clip((v @ v.T) / np.outer(r, r), -1.0, 1.0))
    i, j = np.triu_indices(len(r), 1)
    oi, oj = np.concatenate([i, j]), np.concatenate([j, i])
    pi = math.pi
    parts = [  # kind, reff, zs (3 slots), beta (3 slots), product of legs, degeneracy
        (0, (r[i] + r[j] + rij[i, j]) / 2, np.stack([zz[i], zz[j], np.zeros(len(i))], 1),
         np.stack([pi - at_i[i, j], pi - at_i[j, i], np.zeros(len(i))], 1), r[i] * rij[i, j] * r[j], 2.0),
        (1, r[oi] + rij[oi, oj], np.stack([zz[oi], zz[oi], zz[oj]], 1),
         np.stack([pi - at_i[oi, oj], pi - at_i[oi, oj], np.full(len(oi), pi)], 1), (r[oi] * rij[oi, oj]) ** 2, 1.0),
        (2, r[i] + r[j], np.stack([zz[i], np.full(len(i), z0), zz[j]], 1),
         np.stack([np.full(len(i), pi), pi - at_0[i, j], np.full(len(i), pi)], 1), (r[i] * r[j]) ** 2, 2.0),
    ]
    out = {key: [] for key in empty}
    for kind, reff, zs, beta, legs, deg in parts:
        ok = reff <= rmax
        a = amplitude(zs[ok], beta[ok], legs[ok], np.full(ok.sum(), deg), reff[ok], ks)  # [paths, len(ks)]
        ok_idx = np.flatnonzero(ok)[(a >= keep * refs[None, :]).any(axis=1)]
        for key, x in (("kind", np.full(len(ok_idx), kind)), ("reff", reff[ok_idx]), ("zs", zs[ok_idx]),
                       ("beta", beta[ok_idx]), ("legs", legs[ok_idx]), ("deg", np.full(len(ok_idx), deg))):
            out[key].append(x)
    return {key: np.concatenate(x) for key, x in out.items()}, ss, ref


def row(z, xyz, region: str, encoding: str | None = None, rmax: float | None = None) -> np.ndarray:
    """One site's path input from its cluster (atomic numbers z, positions xyz, absorber first). Without encoding and
    rmax, the released model's input of the region (MODEL_PATHS)."""
    if encoding is None:
        encoding, rmax = MODEL_PATHS[region]
    if encoding in ("SW", "SK"):  # single scattering only
        _, zz, r, _ = _geometry(z, xyz, SS_RMAX)
        p, ss = None, {"r": r, "z": zz}
    else:
        p, ss, _ = paths(z, xyz, region, rmax, band=K_BAND if encoding == "K" else None)
    if encoding in ("W", "SW"):
        kref = K_REF[region]
        if encoding == "SW":
            a = born(ss["z"], math.pi, kref) / ss["r"] ** 2 * np.exp(-2 * ss["r"] / LAMBDA)
            return gaussians(ss["r"], a, SS_GRID)
        grid = rgrid(rmax)
        out = np.zeros((len(KINDS), len(grid)))
        if len(p["reff"]):
            a = amplitude(p["zs"], p["beta"], p["legs"], p["deg"], p["reff"], kref)
            for kind in range(len(KINDS)):
                sel = p["kind"] == kind
                out[kind] = gaussians(p["reff"][sel], a[sel], grid)
        return out.ravel()
    if encoding == "SK":
        if not len(ss["r"]):
            return np.zeros(2 * len(KGRID))
        a = (born(ss["z"][:, None], math.pi, KGRID[None, :]) / ss["r"][:, None] ** 2
             * np.exp(-2 * ss["r"][:, None] / LAMBDA)) * KGRID[None, :]
        ph = 2 * ss["r"][:, None] * KGRID[None, :]
        return np.concatenate([(a * np.sin(ph)).sum(0), (a * np.cos(ph)).sum(0)])
    out = np.zeros((len(KINDS), 2, len(KGRID)))
    for kind in range(len(KINDS)):
        sel = np.flatnonzero(p["kind"] == kind)
        for s in range(0, len(sel), 4096):  # chunks bound the [paths, k] arrays
            c = sel[s:s + 4096]
            a = amplitude(p["zs"][c], p["beta"][c], p["legs"][c], p["deg"][c], p["reff"][c], KGRID) * KGRID[None, :]
            e = np.exp(2j * p["reff"][c, None] * KGRID[None, :])  # cos + i sin of 2 k R_eff
            sc = (a * e).sum(0)
            out[kind, 0] += sc.imag
            out[kind, 1] += sc.real
    return out.ravel()


def _row(cluster, region, encoding, rmax):
    return row(*cluster, region=region, encoding=encoding, rmax=rmax)


def rows(clusters, region: str, encoding: str | None = None, rmax: float | None = None, workers: int = 1) -> np.ndarray:
    """[sites, columns] path inputs of (z, xyz) clusters."""
    if encoding is None:
        encoding, rmax = MODEL_PATHS[region]
    if workers <= 1:
        return np.stack([row(z, x, region, encoding, rmax) for z, x in clusters])
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    import multiprocessing
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return np.stack(list(pool.map(partial(_row, region=region, encoding=encoding, rmax=rmax), clusters,
                                      chunksize=64)))


def row_by_hand(z, xyz, region, encoding, rmax, keep=KEEP):
    """The W or K row by a second route, loops over atoms with math and no shared arrays (a known answer)."""
    o = [float(c) for c in xyz[0]]
    atoms = []
    for zi, p in zip(z[1:], xyz[1:]):
        q = [float(c) - oc for c, oc in zip(p, o)]
        rr = math.sqrt(sum(c * c for c in q))
        if 0.5 < rr <= rmax:
            atoms.append((float(zi), q, rr))
    z0, kref = float(z[0]), K_REF[region]

    def f(zz, beta, k):
        a = 0.8853 * A0 * zz ** (-1.0 / 3.0)
        return (2 * zz / A0) / ((2 * k * math.sin(beta / 2)) ** 2 + 1 / a ** 2)

    def ang(a, b):
        c = sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        return math.acos(max(-1.0, min(1.0, c)))

    if not atoms:
        return np.zeros(width(encoding, rmax))
    ks = list(K_BAND) if encoding == "K" else [kref]
    refs = [max(f(zz, math.pi, k) / rr ** 2 * math.exp(-2 * rr / LAMBDA) for zz, _, rr in atoms) for k in ks]
    found = []  # (kind, reff, amplitude as a function of k)
    for m in range(len(atoms)):
        for n in range(len(atoms)):
            if m == n:
                continue
            (zm, qm, rm), (zn, qn, rn) = atoms[m], atoms[n]
            mn = [b - a for a, b in zip(qm, qn)]
            rmn = math.sqrt(sum(c * c for c in mn))
            b_m = ang(qm, mn)  # TS: at m from 0 toward n, at n backwards, at m from n toward 0 (the same angle)
            found.append((1, rm + rmn, lambda k, zm=zm, zn=zn, b=b_m, rm=rm, rmn=rmn:
                          f(zm, b, k) ** 2 * f(zn, math.pi, k) / (rm * rmn) ** 2 * math.exp(-2 * (rm + rmn) / LAMBDA)))
            if m < n:
                b_n = ang(mn, [-c for c in qn])  # DS 0 -> m -> n -> 0, both directions
                reff = (rm + rn + rmn) / 2
                found.append((0, reff, lambda k, zm=zm, zn=zn, b1=b_m, b2=b_n, rm=rm, rn=rn, rmn=rmn, reff=reff:
                              2 * f(zm, b1, k) * f(zn, b2, k) / (rm * rmn * rn) * math.exp(-2 * reff / LAMBDA)))
                b0 = ang([-c for c in qm], qn)  # TA 0 -> m -> 0 -> n -> 0
                found.append((2, rm + rn, lambda k, zm=zm, zn=zn, b0=b0, rm=rm, rn=rn:
                              2 * f(zm, math.pi, k) * f(z0, b0, k) * f(zn, math.pi, k) / (rm * rn) ** 2
                              * math.exp(-2 * (rm + rn) / LAMBDA)))
    kept = [(kind, reff, amp) for kind, reff, amp in found
            if reff <= rmax and any(amp(k) >= keep * ref for k, ref in zip(ks, refs))]
    if encoding == "W":
        grid = rgrid(rmax)
        out = [[0.0] * len(grid) for _ in KINDS]
        for kind, reff, amp in kept:
            a = amp(kref)
            for g, centre in enumerate(grid):
                out[kind][g] += a * math.exp(-0.5 * ((reff - centre) / WIDTH) ** 2)
        return np.asarray(out).ravel()
    out = [[[0.0] * len(KGRID) for _ in range(2)] for _ in KINDS]
    for kind, reff, amp in kept:
        for g, k in enumerate(KGRID):
            a = k * amp(float(k))
            out[kind][0][g] += a * math.sin(2 * k * reff)
            out[kind][1][g] += a * math.cos(2 * k * reff)
    return np.asarray(out).ravel()


def checks(clusters) -> dict:
    """Known answers: (1) the Born amplitude's limits; (2) a straight V=O...V chain (O at 1.7, V at 3.8 angstrom) has one
    DS path (3.8 angstrom, forward at O, backwards at V), two TS paths (3.8 and 5.9) and one TA path (5.5, backwards
    at the absorber); (3) rows unchanged by a rotation and by reordering the neighbours; (4) the first sites' W and K
    rows equal the looped route."""
    z_o, k = 8.0, 6.0
    a = 0.8853 * A0 * z_o ** (-1 / 3)
    limits = {"forward": float(born(z_o, 0.0, k) / (2 * z_o * a ** 2 / A0) - 1),
              "backward": float(born(z_o, math.pi, k) / ((2 * z_o / A0) / (4 * k * k + a ** -2)) - 1)}
    z, xyz = np.array([23, 8, 23]), np.array([[0.0, 0, 0], [1.7, 0, 0], [3.8, 0, 0]])
    p, _, _ = paths(z, xyz, "EXAFS", 8.5, keep=0.0)
    ds, ts, ta = (p["kind"] == 0), (p["kind"] == 1), (p["kind"] == 2)
    chain = {"DS": int(ds.sum()), "TS": int(ts.sum()), "TA": int(ta.sum()), "DS_reff": p["reff"][ds].tolist(),
             "DS_beta_deg": np.degrees(p["beta"][ds][0, :2]).round(6).tolist(),
             "TS_reff": sorted(np.round(p["reff"][ts], 6).tolist()), "TA_reff": p["reff"][ta].tolist(),
             "TA_beta0_deg": np.degrees(p["beta"][ta][:, 1]).round(6).tolist()}
    t = np.deg2rad(37.0)
    rot = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
    worst = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))  # noqa: E731
    zs, xs = clusters[0]
    order = np.r_[0, np.arange(len(zs) - 1, 0, -1)]
    out = {"born_limits": limits, "chain": chain}
    for enc in ("W", "K"):
        base = row(zs, xs, "EXAFS", enc, 8.5)
        out[f"{enc}_rotation"] = worst(row(zs, xs @ rot.T, "EXAFS", enc, 8.5), base)
        out[f"{enc}_neighbour_order"] = worst(row(zs[order], xs[order], "EXAFS", enc, 8.5), base)
        out[f"{enc}_first_sites_vs_by_hand"] = max(worst(row(zc, xc, reg, enc, 6.0), row_by_hand(zc, xc, reg, enc, 6.0))
                                                   for zc, xc in clusters[:3] for reg in ("EXAFS", "XANES"))
    out["passed"] = bool(max(abs(v) for v in limits.values()) < 1e-12 and chain["DS"] == 1 and chain["TS"] == 2
                         and chain["TA"] == 1 and np.allclose(chain["TA_reff"], [5.5])
                         and np.allclose(chain["TA_beta0_deg"], [180.0]) and abs(chain["DS_reff"][0] - 3.8) < 1e-9
                         and np.allclose(chain["DS_beta_deg"], [0.0, 180.0], atol=1e-6)
                         and np.allclose(chain["TS_reff"], [3.8, 5.9], atol=1e-6)
                         and all(out[f"{e}_{c}"] < 1e-9 for e in ("W", "K")
                                 for c in ("rotation", "neighbour_order", "first_sites_vs_by_hand")))
    return out
