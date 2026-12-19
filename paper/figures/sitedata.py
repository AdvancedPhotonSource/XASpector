"""The figures' view of the released source data: per-site test predictions, labels, errors and clusters.

The figure scripts name models as the study did (B_D: SevenNet-Omni features with the RDF, B_D_K: with the RDF and the
paths, A_L: the from-scratch network compared with, ...); NAMES maps each to its entry of source_data/models.json. A
prediction is the three-seed mean; a site's error is sum (y - p)^2 / sum y^2 on the label's grid (paper/data.py).
"""
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data as D  # noqa: E402  (paper/data.py)
from xaspector.constants import METALS as _METALS, xanes_energy  # noqa: E402,F401

METALS = list(_METALS)
SEEDS = (42, 123, 2026)
POTENTIAL = {"": "sevennet", "_M": "mace", "_U": "uma"}
NAMES = {"A_L": "scratch", "A": "scratch_published", "A_L@xs": "scratch", "A_L@pm": "scratch",
         "D": "rdf", "D_K": "rdf_paths", "W_D": "descriptor_rdf", "W_D_K": "descriptor_rdf_paths",
         "B_C": "sevennet_broad_rdf", "B_r": "sevennet"}
for _s, _p in POTENTIAL.items():  # B[0][_D][_M|_U][_s43|_s44][_K]: untrained, RDF, potential, draw, paths
    NAMES.update({f"B{_s}": _p, f"B_D{_s}": f"{_p}_rdf", f"B_D{_s}_K": f"{_p}_rdf_paths"})
    for _d, _t in ((42, ""), (43, "_s43"), (44, "_s44")):
        NAMES.update({f"B0{_s}{_t}": f"{_p}_untrained{_d}", f"B0_D{_s}{_t}": f"{_p}_rdf_untrained{_d}",
                      f"B0_D{_s}{_t}_K": f"{_p}_rdf_paths_untrained{_d}"})
MODELS = NAMES  # membership tests in the scripts


def source(model):
    """models.json name of a study name; a suffix such as '@pm' named the study's fit and is dropped."""
    return NAMES.get(model, NAMES.get(model.split("@")[0], model))


@lru_cache(None)
def sites():
    return D.sites()


@lru_cache(None)
def labels(region):
    """Test-site names, labels and the label grid (EXAFS k; None for XANES)."""
    return D.test_sites(), D.labels(region), (D.k_grid() if region == "EXAFS" else None)


def prediction(model, region):
    return D.prediction(source(model), region)


def site_error(model, region):
    return D.site_error(source(model), region)


def metal_of(names):
    s = sites()
    lookup = dict(zip(s["name"], s["metal"]))
    return np.array([lookup[n] for n in names])


def cluster(name):
    """A site's cluster: atomic numbers and positions (angstrom), absorber first at the origin, and its index (0)."""
    z, pos = D.cluster(name)
    return np.asarray(z), np.asarray(pos), 0


def material(name):
    return re.sub(r"_\d+$", "", name)
