"""Site representations: frozen potential features pooled in shells, and the absorber's radial distribution function.

site_features: the absorber's own blocks, the mean blocks of the other atoms in the shells 0-3, 3-5, 5-7 and 7-9
angstrom, then the number of atoms in each shell. The absorber is left out of the shell means; its periodic images are
not. This is the raw row; the readout standardizes it and reduces it to 256 principal components.

rdf: every atom within 9 angstrom of the absorber (other than the absorber itself) at distance r in (0.5, 9.0] adds a
Gaussian of unit height and standard deviation 0.02 angstrom on a grid from 0.5 to 9.0 angstrom in 0.02 steps, once
unweighted and once weighted by each of Z / 100, the Pauling electronegativity and the covalent radius of the atom;
then the absorber's own four values. Width 0.25 gives the broad control.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .constants import CLUSTER_RADIUS, ELECTRONEGATIVITY_FILL, RDF_GRID, RDF_RANGE, RDF_WIDTH, SHELL_EDGES


def site_features(structure, indices, blocks) -> np.ndarray:
    """[sites, columns] float32 rows of the given absorbing sites from per-atom blocks (potentials.load(...)(structure))."""
    edges = SHELL_EDGES
    names = tuple(blocks)
    rows = []
    for index in indices:
        sums = [{name: np.zeros(blocks[name].shape[1], np.float32) for name in names} for _ in edges[1:]]
        counts = np.zeros(len(edges) - 1, np.int32)
        for neighbour in structure.get_sites_in_sphere(structure[index].coords, edges[-1], include_index=True):
            r = float(neighbour.nn_distance)
            if int(neighbour.index) == index and r <= 1e-8:
                continue  # the absorber itself
            shell = _shell(r, edges)
            if shell is None:
                continue
            counts[shell] += 1
            for name in names:
                sums[shell][name] += blocks[name][int(neighbour.index)].astype(np.float32)
        parts = [blocks[name][index] for name in names]
        for shell, total in enumerate(sums):
            parts += [total[name] / float(counts[shell]) if counts[shell] else total[name] for name in names]
        parts.append(counts.astype(np.float32))
        rows.append(np.concatenate([np.asarray(p, np.float32).ravel() for p in parts]))
    return np.stack(rows)


def _shell(r, edges, atol=1e-8):
    if r <= edges[0] + atol or r > edges[-1] + atol:
        return None
    for i, right in enumerate(edges[1:]):
        if r <= right + atol:
            return i
    return None


@lru_cache(None)
def element_weights() -> dict[int, np.ndarray]:
    """The four RDF weights of each element: 1, Z / 100, Pauling electronegativity (filled where undefined), covalent
    radius (ASE's table)."""
    from ase.data import covalent_radii
    from pymatgen.core.periodic_table import Element
    table = {}
    for z in range(1, 104):
        x = Element.from_Z(z).X
        x = float(x) if x is not None and np.isfinite(x) and x > 0 else ELECTRONEGATIVITY_FILL
        table[z] = np.array([1.0, z / 100.0, x, float(covalent_radii[z])])
    return table


def rdf_from_cluster(z, xyz, width: float = RDF_WIDTH) -> np.ndarray:
    """[4 x 426 + 4] RDF row of one site from its cluster: atomic numbers z and positions xyz, absorber first."""
    weights = element_weights()
    z, xyz = np.asarray(z), np.asarray(xyz, np.float64)
    r = np.linalg.norm(xyz[1:] - xyz[0], axis=1)
    keep = (r > RDF_RANGE[0]) & (r <= RDF_RANGE[1])
    g = np.exp(-0.5 * ((r[keep, None] - RDF_GRID[None, :]) / width) ** 2)
    w = np.stack([weights[int(a)] for a in z[1:][keep]]) if keep.any() else np.zeros((0, 4))
    return np.concatenate([(g.T @ w).T.ravel(), weights[int(z[0])]])


def cluster(structure, index, radius: float = CLUSTER_RADIUS):
    """Atomic numbers and positions of the atoms within radius of a site, absorber first, centred on the absorber."""
    centre = structure[index].coords
    found = structure.get_sites_in_sphere(centre, radius + 1e-4, include_index=True)
    found = [n for n in found if n.nn_distance <= radius + 1e-6 and not (int(n.index) == index and n.nn_distance < 1e-8)]
    z = np.array([structure[index].specie.Z] + [n.specie.Z for n in found])
    xyz = np.vstack([np.zeros(3), np.array([n.coords for n in found]).reshape(-1, 3) - centre])
    # as the training clusters were stored (pipeline/exafs_labels.py): rounded to 1e-6 angstrom, float32, so a
    # neighbour at the RDF's 9 angstrom edge is cut the same way in training and in prediction
    return z, xyz.round(6).astype(np.float32)


def rdf(structure, indices, width: float = RDF_WIDTH) -> np.ndarray:
    """[sites, 4 x 426 + 4] RDF rows of the given absorbing sites."""
    return np.stack([rdf_from_cluster(*cluster(structure, i), width=width) for i in indices])
