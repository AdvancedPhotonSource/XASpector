"""The figures' contrasts, computed from the released test predictions with the paper's estimator (data.compare):
the roles each figure draws, and lazily filled tables in the layout the figure scripts read.
"""
import re

import sitedata as S
from sitedata import D

OURS = {"XANES": "B_D", "EXAFS": "B_D_K@pm"}
SCRATCH = {"XANES": "A_L@xs", "EXAFS": "A_L@pm"}
SIZE = {"all": "all", "10": "tenth"}


class Contrasts(dict):
    """'D(x, y)' -> {'D', 'ci_materials'} in percent, computed when first read."""

    def __init__(self, region, size):
        super().__init__()
        self.region, self.size = region, size

    def __missing__(self, key):
        x, y = re.fullmatch(r"D\((\S+), (\S+)\)", key).groups()
        c = D.compare(err(x, self.region, self.size), err(y, self.region, self.size), self.region, self.size)
        self[key] = {"D": 100 * c.point, "ci_materials": [100 * c.low, 100 * c.high]}
        return self[key]


def err(model, region, size):
    return D.site_error(S.source(model), region, size)


def final(region):
    """{'<region> all'|'<region> 10': {'rival', 'rows'}}: every model against the from-scratch network used."""
    return {f"{region} {z}": {"rival": "A_L", "rows": Contrasts(region, SIZE[z])} for z in SIZE}


def reading(region="EXAFS"):
    return {"sizes": {z: {"comparisons": Contrasts(region, SIZE[z])} for z in SIZE}}


def draw(arm, d):
    """The untrained arm of initialization draw d (42: as named; 43, 44: _s<d> before any _K)."""
    if d == 42:
        return arm
    base, k = (arm[:-2], "_K") if arm.endswith("_K") else (arm, "")
    return f"{base}_s{d}{k}"


def register(size="all"):
    """Every released model is available by name; nothing to register."""
    return []
