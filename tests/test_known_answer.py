"""End-to-end known answer: on one test site per metal, a fresh installation must reproduce the paper's saved results.

The fixture (tests/data/known_answer.npz) holds each site's periodic structure, the raw feature rows the study saved for
each potential (pretrained and untrained, seed 42) and the saved three-seed mean test predictions of the released
models. Failures this catches: a potential or library version that changes the features, a broken shell pooling or
RDF, released weights that are not the paper's, or a readout transform applied out of order.

Needs the released weights (XASPECTOR_WEIGHTS, default ./weights). UMA runs only in the `uma` environment (fairchem).
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from xaspector import features as F
from xaspector.model import SpectrumModel
from xaspector.potentials import load

FIXTURE = Path(__file__).parent / "data" / "known_answer.npz"
WEIGHTS = Path(os.environ.get("XASPECTOR_WEIGHTS", Path(__file__).resolve().parents[1] / "weights"))
DEVICE = os.environ.get("XASPECTOR_DEVICE", "cpu")
FEATURE_TOL = 1e-4      # of each row's largest absolute value
PREDICTION_TOL = 1e-4   # of each spectrum's range
AVAILABLE = [p for p, module in (("sevennet", "sevenn"), ("mace", "mace"), ("uma", "fairchem"))
             if importlib.util.find_spec(module) is not None]


@pytest.fixture(scope="module")
def fixture():
    from pymatgen.core import Structure
    with np.load(FIXTURE, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    data["structures"] = [Structure.from_dict(json.loads(s)) for s in data["structure"]]
    return data


def site_rows(blocks, data):
    return np.concatenate([F.site_features(s, [int(i)], blocks(s)) for s, i in zip(data["structures"], data["site_index"])])


def worst_gap(got, expected, scale):
    return float(np.max(np.abs(got - expected).max(axis=1) / scale))


def test_a_potential_is_installed():
    assert AVAILABLE, "None of sevenn, mace or fairchem is installed: install an extra (README, Install)"


@pytest.mark.parametrize("potential", AVAILABLE)
def test_structure_to_spectrum_matches_saved_fits(fixture, potential):
    if not WEIGHTS.is_dir():
        pytest.fail(f"Released weights not found at {WEIGHTS}; set XASPECTOR_WEIGHTS (README, Install)")
    model = SpectrumModel(WEIGHTS, potential, device=DEVICE)  # the public path: the potential loads on first use
    x = site_rows(model.blocks(), fixture)
    saved = fixture[f"features_{potential}_pretrained"]
    gap = worst_gap(x, saved, np.abs(saved).max(axis=1))
    assert gap <= FEATURE_TOL, f"{potential} features differ from the saved rows by {gap:.2e} of their largest value"
    for region in ("XANES", "EXAFS"):
        got = np.concatenate([model.predict(s, [int(i)], region)
                              for s, i in zip(fixture["structures"], fixture["site_index"])])
        expected = fixture[f"prediction_{potential}_{region}"]
        gap = worst_gap(got, expected, np.ptp(expected, axis=1))
        assert gap <= PREDICTION_TOL, f"{potential} {region} predictions differ from the saved ones by {gap:.2e} of range"


@pytest.mark.parametrize("potential", AVAILABLE)
def test_untrained_features_match_saved_rows(fixture, potential):
    state = WEIGHTS / "untrained" / "mace_seed42.pt" if potential == "mace" else None
    x = site_rows(load(potential, "untrained", seed=42, device=DEVICE, untrained_state=state), fixture)
    saved = fixture[f"features_{potential}_untrained"]
    gap = worst_gap(x, saved, np.abs(saved).max(axis=1))
    assert gap <= FEATURE_TOL, f"untrained {potential} features differ from the saved rows by {gap:.2e}"
