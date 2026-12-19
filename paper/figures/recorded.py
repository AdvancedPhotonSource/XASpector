"""Values the figure scripts draw as points, computed from the released test predictions (data.compare): Fig. 4b's
pretrained against untrained weights, per potential, region, training size and draw of untrained weights (percent).
"""
from sitedata import D

POTENTIALS = ["SevenNet-Omni", "MACE-MPA-0", "UMA-s 1.1"]
SETTINGS = [("XANES", "all"), ("XANES", "10"), ("EXAFS", "all"), ("EXAFS", "10")]
_P = {"SevenNet-Omni": "sevennet", "MACE-MPA-0": "mace", "UMA-s 1.1": "uma"}
_SIZE = {"all": "all", "10": "tenth"}


def _table(rdf):
    out = {}
    for name, p in _P.items():
        for region, size in SETTINGS:
            pre = f"{p}_rdf" if rdf and region == "XANES" else (f"{p}_rdf_paths" if rdf else p)
            un = pre + "_untrained{d}" if pre != p else p + "_untrained{d}"
            out[(name, region, size)] = tuple(
                100 * D.compare(pre, un.format(d=d), region, _SIZE[size]).point for d in (42, 43, 44))
    return out


def __getattr__(name):
    if name == "PRE_VS_UNTRAINED_PLAIN":
        return _table(False)
    if name == "PRE_VS_UNTRAINED_DIST":
        return _table(True)
    raise AttributeError(name)
