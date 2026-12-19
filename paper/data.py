"""The paper's source data, as the rebuild reads it.

XASPECTOR_DATA (default ./data) holds source_data/ (the unpacked xaspector-source-data archive) and omnixas/ (the OmniXAS
Zenodo record, `pixi run fetch-omnixas`). Every per-site array below is in the order of test_sites(), the 6,854
released test sites.

    predictions/<model>_<region>_<size>.npz   models: see source_data/models.json; region XANES or EXAFS; size all
                                              or tenth (the training sites of a tenth of each metal's materials)
    predictions/single/<model>_<region>_<size>_seed<s>.npz   the single training runs behind the comparisons of
                                              single models
    analyses/<group>/<run>/                    the saved outputs of the other analyses (analyses/index.json)
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from xaspector import data as D
from xaspector.stats import Resampler

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
SOURCE = DATA / "source_data"
OMNIXAS = DATA / "omnixas"
POTENTIALS = {"sevennet": "SevenNet-Omni", "mace": "MACE-MPA-0", "uma": "UMA-s 1.1"}
DRAWS = (42, 43, 44)


@lru_cache(None)
def sites() -> dict:
    return D.load_sites(SOURCE)


@lru_cache(None)
def test_sites() -> np.ndarray:
    s = sites()
    return s["name"][s["split"] == "test"]


@lru_cache(None)
def _test_column(key):
    s = sites()
    return s[key][s["split"] == "test"]


def test_metals():
    return _test_column("metal")


def test_materials():
    return _test_column("mpid")


@lru_cache(None)
def labels(region) -> np.ndarray:
    """Simulated spectra of the test sites: OmniXAS FEFF9 XANES, or our FEFF10 k^2 chi(k)."""
    names = test_sites()
    return D.exafs_labels(SOURCE, names) if region == "EXAFS" else D.xanes_labels(OMNIXAS, names)


@lru_cache(None)
def prediction(model, region, size="all") -> np.ndarray:
    with np.load(SOURCE / "predictions" / f"{model}_{region}_{size}.npz", allow_pickle=False) as d:
        row = {n: i for i, n in enumerate(d["name"].astype(str))}
        return np.asarray(d["y_pred"], np.float64)[[row[n] for n in test_sites()]]


@lru_cache(None)
def single(model, region, size, seed) -> np.ndarray:
    """The prediction of one training run (seed 42, 123 or 2026) of a model compared run by run."""
    with np.load(SOURCE / "predictions" / "single" / f"{model}_{region}_{size}_seed{seed}.npz", allow_pickle=False) as d:
        row = {n: i for i, n in enumerate(d["name"].astype(str))}
        return np.asarray(d["y_pred"], np.float64)[[row[n] for n in test_sites()]]


def error(y, p, axis=-1):
    """The site error: sum (y - p)^2 / sum y^2 over the points of the spectrum."""
    return ((y - p) ** 2).sum(axis) / (y ** 2).sum(axis)


@lru_cache(None)
def site_error(model, region, size="all") -> np.ndarray:
    return error(labels(region), prediction(model, region, size))


@lru_cache(None)
def untrained_error(model, region, size="all") -> np.ndarray:
    """The per-site error averaged over the three draws of untrained weights; model names the draws with {d}."""
    return np.mean([site_error(model.format(d=d), region, size) for d in DRAWS], axis=0)


@lru_cache(None)
def resampler() -> Resampler:
    return Resampler(test_materials())


def compare(x, y, region, size="all", mask=None):
    """D(x, y) on the test sites, or on the sites a mask selects, whose own materials are then resampled; x and y are
    model names or per-site error arrays."""
    ex = site_error(x, region, size) if isinstance(x, str) else x
    ey = site_error(y, region, size) if isinstance(y, str) else y
    if mask is None:
        return resampler().compare(ex, ey, test_materials())
    mask = np.asarray(mask, bool)
    return Resampler(test_materials()[mask]).compare(ex[mask], ey[mask], test_materials()[mask])


def cluster(name):
    """A site's 9 angstrom cluster as FEFF10 was given it: atomic numbers and positions, absorber first at the origin."""
    return D.clusters(SOURCE, [name])[0]


def k_grid():
    with np.load(SOURCE / "exafs_labels.npz", allow_pickle=False) as d:
        return np.asarray(d["k"], np.float64)


def analysis(group, run=None) -> Path:
    """The folder of a saved analysis (analyses/index.json lists them); with one run in the group, run may be left out."""
    root = SOURCE / "analyses" / group
    if run is None:
        runs = sorted(p for p in root.iterdir() if p.is_dir())
        if len(runs) != 1:
            raise ValueError(f"{group} holds {len(runs)} runs; name one")
        return runs[0]
    return root / run
