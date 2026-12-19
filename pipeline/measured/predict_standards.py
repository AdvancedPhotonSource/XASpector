#!/usr/bin/env python3
"""Predict the measured standards' absorbing sites with saved readouts.

    pixi run -e gpu python pipeline/measured/predict_standards.py --region EXAFS --name B_D \
        --models runs/sevennet_rdf_exafs/models --potential sevennet [--weights untrained --seed 42] \
        [--out data/measured/predictions]
    python pipeline/measured/predict_standards.py --region EXAFS --name D --models runs/rdf_exafs/models --potential none

--models is a folder of seed<seed>/ readouts, as pipeline/train_readout.py writes them (models/) or as the released
weights hold them (weights/<potential>/<REGION>/). Each standard's sites (prepare.py's structures_<El>.json) get the
inputs the readout was trained on: the potential's raw feature rows (xaspector.features.site_features, the potential
run once per structure, with the weights the readout was trained on) and/or the RDF of the 9 angstrom cluster
(xaspector.features.rdf, --rdf-width as in training). The transforms and target scaling saved with each fit are applied
unchanged; nothing is refitted.

The paper's names: EXAFS B (SevenNet-Omni features alone), B_D (features with the RDF), D (the RDF alone), B_r
(features alone, refitted beside B_D); XANES B_D and B0_D (untrained SevenNet-Omni, seed 42, with the RDF).
Outputs: out/<REGION>/<name>/predictions_standards_seed<seed>.npz (name <El>|<nn>|<site>, y_pred), summary.json there.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from standards_feff import read_standards  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", choices=("XANES", "EXAFS"), required=True, help="the region the readouts predict")
    p.add_argument("--name", required=True, help="the predictor's name in the scoring")
    p.add_argument("--models", type=Path, required=True, help="folder of seed<seed>/ readouts")
    p.add_argument("--potential", choices=("sevennet", "mace", "uma", "none"), required=True)
    p.add_argument("--weights", choices=("pretrained", "untrained"), default="pretrained")
    p.add_argument("--seed", type=int, default=42, help="the untrained draw")
    p.add_argument("--untrained-state", type=Path)
    p.add_argument("--rdf-width", type=float, default=0.02)
    p.add_argument("--device", default="cpu")
    p.add_argument("--measured", type=Path, default=DATA / "measured")
    p.add_argument("--out", type=Path, default=DATA / "measured" / "predictions")
    args = p.parse_args()
    from pymatgen.core import Structure
    from xaspector import features as F
    from xaspector.readout import Readout
    fits = sorted(args.models.glob("seed*"))
    if not fits:
        raise SystemExit(f"No seed*/ readouts in {args.models}")
    readouts = {f.name: Readout(f, args.device) for f in fits}
    uses_features = {r.uses_features for r in readouts.values()}
    uses_rdf = {r.uses_rdf for r in readouts.values()}
    if len(uses_features) != 1 or len(uses_rdf) != 1:
        raise ValueError("The seeds' readouts differ in their inputs")
    uses_features, uses_rdf = uses_features.pop(), uses_rdf.pop()
    if uses_features == (args.potential == "none"):
        raise ValueError(f"The readouts {'need' if uses_features else 'take no'} potential features")
    blocks = None
    if uses_features:
        from xaspector import potentials
        blocks = potentials.load(args.potential, weights=args.weights, seed=args.seed, device=args.device,
                                 untrained_state=str(args.untrained_state) if args.untrained_state else None)
    names, metals, x_rows, c_rows = [], [], [], []
    for el, i, _, _, structure_dict, sites in read_standards(args.measured):
        structure = Structure.from_dict(structure_dict)
        indices = [index for index, _ in sites]
        names += [f"{el}|{i:02d}|{index}" for index in indices]
        metals += [el] * len(indices)
        if uses_features:
            x_rows.append(F.site_features(structure, indices, blocks(structure)))
        if uses_rdf:
            c_rows.append(F.rdf(structure, indices, args.rdf_width))
    x = np.concatenate(x_rows).astype(np.float64) if uses_features else None
    c = np.concatenate(c_rows).astype(np.float64) if uses_rdf else None
    width = next(iter(readouts.values())).fit_info["width_out"]
    if width != {"XANES": 141, "EXAFS": 240}[args.region]:
        raise ValueError(f"The readouts predict {width} points, not the {args.region} grid")
    out = args.out / args.region / args.name
    out.mkdir(parents=True, exist_ok=True)
    for seed, readout in readouts.items():
        y = readout.predict(metals, x, c)
        if not np.isfinite(y).all():
            raise ValueError(f"{args.name} {seed}: nonfinite predictions")
        np.savez_compressed(out / f"predictions_standards_{seed}.npz", name=np.asarray(names), y_pred=y)
    (out / "summary.json").write_text(json.dumps({
        "name": args.name, "models": str(args.models), "seeds": sorted(readouts), "potential": args.potential,
        "weights": args.weights, "untrained_seed": args.seed if args.weights == "untrained" else None,
        "rdf_width": args.rdf_width if uses_rdf else None, "sites": len(names),
        "region": args.region}, indent=1) + "\n")
    print(f"{args.name}: {len(names)} sites, {len(readouts)} seeds -> {out}")


if __name__ == "__main__":
    main()
