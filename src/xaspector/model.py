"""The paper's model, end to end: structure -> frozen potential features + RDF (+ multiple-scattering paths for EXAFS)
-> MLP -> XANES and EXAFS.

    from pymatgen.core import Structure
    from xaspector.model import SpectrumModel

    model = SpectrumModel("weights", potential="sevennet")          # the released weights folder
    xanes = model.predict(structure, [0], "XANES")                  # [1, 141] on xaspector.constants.xanes_energy(metal)
    exafs = model.predict(structure, [0], "EXAFS")                  # [1, 240] k^2 chi(k) on xaspector.constants.K_GRID

A prediction is the mean of the three training seeds' MLPs, as in the paper. The absorbing site must be one of the
eight metals Ti to Cu; its K edge is predicted. The released XANES readouts take the potential's features and the RDF;
the EXAFS readouts also take the k-space path signal to 8.5 angstrom (xaspector.paths).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import features as F
from . import paths as P
from .constants import METALS, SEEDS
from .readout import Readout

REGIONS = ("XANES", "EXAFS")


def path_form(region: str, columns: int):
    """The path encoding and range of a readout from its number of path columns."""
    for encoding, rmax in (P.MODEL_PATHS[region], ("W", 8.5), ("K", 8.5), ("W", 6.0)):
        if P.width(encoding, rmax) == columns:
            return encoding, rmax
    raise ValueError(f"No path form of {region} has {columns} columns")


class SpectrumModel:
    def __init__(self, weights_dir, potential: str = "sevennet", device: str = "cpu"):
        self.root = Path(weights_dir) / potential
        if not self.root.is_dir():
            raise FileNotFoundError(f"No weights for {potential} under {weights_dir} (see MODEL_CARD.md)")
        self.potential, self.device = potential, device
        self.readouts = {region: [Readout(self.root / region / f"seed{s}", device) for s in SEEDS] for region in REGIONS}
        self._blocks = None  # the frozen potential, loaded on first use

    def blocks(self):
        if self._blocks is None:
            from .potentials import load
            self._blocks = load(self.potential, "pretrained", device=self.device)
        return self._blocks

    def inputs(self, structure, sites) -> dict:
        """Raw feature rows, RDF rows and clusters (atomic numbers and positions, absorber first) of the given sites."""
        per_atom = self.blocks()(structure)
        clusters = [F.cluster(structure, i) for i in sites]
        return {"features": F.site_features(structure, sites, per_atom),
                "rdf": np.stack([F.rdf_from_cluster(*c) for c in clusters]), "clusters": clusters}

    def predict(self, structure, sites, region: str, inputs: dict | None = None) -> np.ndarray:
        metals = [structure[i].specie.symbol for i in sites]
        unknown = sorted(set(metals) - set(METALS))
        if unknown:
            raise ValueError(f"Absorbers {unknown} are outside the trained metals {METALS}")
        inputs = inputs if inputs is not None else self.inputs(structure, sites)
        readouts = self.readouts[region]
        paths = None
        if readouts[0].path_columns:
            encoding, rmax = path_form(region, readouts[0].path_columns)
            paths = np.stack([P.row(z, xyz, region, encoding, rmax) for z, xyz in inputs["clusters"]])
        return np.mean([r.predict(metals, inputs["features"], inputs["rdf"], paths) for r in readouts], axis=0)
