"""The paper's sites, splits and targets.

Sites are the K-edge absorbing sites of Ti to Cu in the OmniXAS release, named <Materials Project id>_<site index>.
sites.npz (in the source data) lists all 68,673 with their metal, material, released split and membership of the
reduced training set (the training sites of the first tenth of each metal's training materials). XANES targets are
the OmniXAS FEFF9 spectra (fetched, pipeline/fetch_omnixas.py); EXAFS targets are our FEFF10 k^2 chi(k), with each
site's 9 angstrom cluster, in exafs_labels.npz.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np

from .constants import K_GRID, METALS, MIN_TRAIN_SITES, TENTH_FRACTION, TENTH_SALT


def load_sites(source: Path) -> dict:
    with np.load(Path(source) / "sites.npz", allow_pickle=False) as d:
        return {k: d[k].astype(str) if d[k].dtype.kind in "US" else d[k] for k in d.files}


def tenth(names, metals, mpids, splits) -> np.ndarray:
    """Membership of the reduced training set: per metal, the training sites of the first ceil(0.1 n) training
    materials in a fixed hash order."""
    metals, mpids, splits = map(np.asarray, (metals, mpids, splits))
    member = np.zeros(len(names), bool)
    for m in np.unique(metals):
        train = (metals == m) & (splits == "train")
        materials = sorted(set(mpids[train]), key=lambda p: hashlib.sha256((TENTH_SALT + p).encode()).hexdigest())
        member |= train & np.isin(mpids, materials[:math.ceil(TENTH_FRACTION * len(materials))])
    short = [m for m in np.unique(metals) if (member & (metals == m)).sum() < MIN_TRAIN_SITES]
    return member & ~np.isin(metals, short)


def split_indices(sites: dict, size: str) -> dict:
    """Train, validation and test indices of a training size ('all' or 'tenth'). With a tenth, validation and test keep
    the sites of the metals that have reduced training sites."""
    split = sites["split"]
    if size == "all":
        return {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    member = sites["tenth"].astype(bool)
    supported = np.isin(sites["metal"], np.unique(sites["metal"][member & (split == "train")]))
    return {"train": np.flatnonzero(member & (split == "train")), "val": np.flatnonzero(supported & (split == "val")),
            "test": np.flatnonzero(supported & (split == "test"))}


@lru_cache(None)
def _omnixas(omnixas: str, code: str = "FEFF") -> dict:
    root, rows = Path(omnixas), {}
    for m in METALS if code == "FEFF" else ("Ti", "Cu"):  # OmniXAS's VASP spectra are of Ti and Cu
        for s in ("train", "val", "test"):
            ids = (root / "material_id_and_site" / f"{m}_{code}_{s}.txt").read_text().split()
            y = np.loadtxt(root / "ml_data" / f"{m}_{code}_{s}_y.txt", dtype=np.float64).astype(np.float32)
            if len(ids) != len(y):
                raise ValueError(f"{m} {s}: {len(ids)} ids against {len(y)} spectra")
            rows.update(zip(ids, y))
    return rows


def xanes_labels(omnixas, names, code: str = "FEFF") -> np.ndarray:
    """FEFF9 (or, for Ti and Cu, VASP) XANES of the named sites from the extracted OmniXAS Zenodo record, on its
    141-point grids."""
    rows = _omnixas(str(omnixas), code)
    missing = [n for n in names if n not in rows]
    if missing:
        raise KeyError(f"{len(missing)} sites are not in the OmniXAS record, e.g. {missing[:3]}")
    return np.stack([rows[n] for n in names]).astype(np.float64)


@lru_cache(None)
def _exafs(source: str):
    with np.load(Path(source) / "exafs_labels.npz", allow_pickle=False) as d:
        if not np.allclose(d["k"], K_GRID):
            raise ValueError("EXAFS labels are not on the paper's k grid")
        return {n: i for i, n in enumerate(d["name"].astype(str))}, d["k2chi"].astype(np.float64), d["offsets"], d["z"], d["positions"]


def exafs_labels(source, names) -> np.ndarray:
    index, y, *_ = _exafs(str(source))
    return y[[index[n] for n in names]]


def clusters(source, names) -> list:
    """Each site's 9 angstrom cluster: atomic numbers and positions, absorber first, as FEFF10 was given it."""
    index, _, offsets, z, xyz = _exafs(str(source))
    out = []
    for n in names:
        i = index[n]
        out.append((z[offsets[i]:offsets[i + 1]], xyz[offsets[i]:offsets[i + 1]]))
    return out


def feature_rows(folder, names, metals) -> np.ndarray:
    """Raw feature rows of the named sites from a folder of <potential features>/P9_<metal>.npz (name, X)."""
    rows = {}
    for m in sorted(set(metals)):
        with np.load(Path(folder) / f"P9_{m}.npz", allow_pickle=False) as d:
            rows.update(zip(d["name"].astype(str), np.asarray(d["X"], np.float64)))
    missing = [n for n in names if n not in rows]
    if missing:
        raise KeyError(f"{folder} lacks {len(missing)} sites, e.g. {missing[:3]}")
    return np.stack([rows[n] for n in names])
