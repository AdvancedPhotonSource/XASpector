"""The hand-built comparison: weighted atom-centred symmetry functions (wACSFs), averaged in the same shells.

Each atom's wACSF vector follows the definition and public default parameters of XANESNET (Gastegger et al., J. Chem.
Phys. 148, 241709 (2018); Rankine and Penfold, XANESNET): within a 6 angstrom cosine cutoff, one G1 term (the summed
cutoff), 16 radial G2 terms weighted by Z / 10 (centres from 1.5 to 5.5 angstrom) and 32 angular G4 terms (16 widths,
lambda +1 and -1, zeta 1). This is an independent implementation; no XANESNET code is included. A site's row is the
absorber's vector, the mean vectors of the other atoms in the shells 0-3, 3-5, 5-7 and 7-9 angstrom, and the shell
counts (249 columns), read by the same readout as the potential features.
"""
from __future__ import annotations

import numpy as np

from .constants import SHELL_EDGES

R_MIN, CUTOFF, N_G2, N_G4, Z_SCALE = 1.0, 6.0, 16, 32, 0.1
G2_MU = np.linspace(R_MIN + 0.5, CUTOFF - 0.5, N_G2)
G2_ETA = np.full(N_G2, 0.5 / (G2_MU[1] - G2_MU[0]) ** 2)
G4_ETA = 0.5 / np.linspace(R_MIN + 1.0, CUTOFF - 0.5, N_G4)[:N_G4 // 2] ** 2


def _cutoff(d):
    return 0.5 * (np.cos(np.pi * d / CUTOFF) + 1.0)


def site_row(structure, index: int, atol: float = 1e-8) -> np.ndarray:
    """The 249-column descriptor row of one absorbing site of a periodic structure."""
    lattice = np.asarray(structure.lattice.matrix, np.float64)
    cart = np.asarray(structure.frac_coords, np.float64) @ lattice
    weight = np.array([sum(float(o) * e.Z for e, o in s.species.items()) for s in structure]) * Z_SCALE
    occupancy = np.array([sum(float(o) for o in s.species.values()) for s in structure])
    reach = np.ceil(10.0 * np.linalg.norm(np.linalg.inv(lattice), axis=0)).astype(int) + 1  # images past 9 angstrom
    shifts = np.stack(np.meshgrid(*[np.arange(-r, r + 1) for r in reach], indexing="ij"), -1).reshape(-1, 3) @ lattice
    every = (cart[None] + shifts[:, None]).reshape(-1, 3)
    base = np.tile(np.arange(len(structure)), len(shifts))

    def around(i, keep):
        d = np.linalg.norm(every - cart[i], axis=1)
        chosen = keep(d) & (d > atol)
        return base[chosen], every[chosen] - cart[i], d[chosen]

    def node(i):
        j, v, d = around(i, lambda d: d < CUTOFF)
        f = _cutoff(d)
        g1 = np.sum(occupancy[j] * f)
        g2 = (weight[j] * f * np.exp(-G2_ETA[:, None] * (d[None] - G2_MU[:, None]) ** 2)).sum(axis=1)
        cos = np.clip((v @ v.T) / np.outer(d, d), -1.0, 1.0)
        djk = np.linalg.norm(v[:, None] - v[None], axis=2)
        pair = np.outer(weight[j] * f, weight[j] * f) * np.where(djk < CUTOFF, _cutoff(djk), 0.0)
        upper = np.triu(np.ones((len(d), len(d)), bool), 1)
        g4 = [np.sum((pair * np.exp(-eta * (d[:, None] ** 2 + d[None] ** 2 + djk ** 2)) * (1.0 + lam * cos))[upper])
              for eta in G4_ETA for lam in (1.0, -1.0)]
        return np.concatenate([[g1], g2, g4])

    j, _, d = around(index, lambda d: d <= SHELL_EDGES[-1] + atol)
    shell = np.searchsorted(np.asarray(SHELL_EDGES[1:]) + atol, d, side="left")
    nodes = {k: node(k) for k in set(j.tolist()) | {index}}
    width = 1 + N_G2 + N_G4
    means = [np.mean([nodes[k] for k in j[shell == s]], axis=0) if (shell == s).any() else np.zeros(width)
             for s in range(len(SHELL_EDGES) - 1)]
    counts = np.bincount(shell, minlength=len(SHELL_EDGES) - 1).astype(np.float64)
    return np.concatenate([nodes[index], *means, counts])
