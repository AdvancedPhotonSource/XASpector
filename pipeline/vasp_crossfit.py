#!/usr/bin/env python3
"""FEFF against VASP labels: pretrained against untrained SevenNet-Omni features on the sites both OmniXAS releases hold,
cross-fitted in five material folds under each label set.

    python pipeline/structures.py --theory VASP --out data/structures_vasp
    pixi run -e gpu python pipeline/extract_features.py --potential sevennet --structures data/structures_vasp \
        --all-sites --out data/features_vasp/sevennet                                      (and --weights untrained
        --seed 42, 43, 44 into data/features_vasp/sevennet_untrained_s<seed>)
    pixi run -e gpu python pipeline/vasp_crossfit.py [--device cuda] [--out runs/vasp_crossfit]

Sites: the Ti and Cu VASP sites whose name is also in the released FEFF list of the same metal, without 18 sites where
the two releases' structures differ (nine renumbered between releases, nine with different neighbours; found by comparing
the VASP and FEFF structures) - 4,244 sites (Ti 2,408, Cu 1,836). Each site has its VASP XANES and its FEFF9 XANES
(OmniXAS, 141 points each). Inputs, the same for both label sets: each site's raw feature rows from its VASP structure
(absorber at index 0), pretrained (B) or untrained at seeds 42, 43, 44 (B0, B0_s43, B0_s44), alone or followed by the
RDF of its 9 angstrom cluster (B_D, B0_D, B0_D_s43, B0_D_s44).

Folds: fold = sha256("a26-folds:" + mpid) mod 5; per test fold, validation is the other folds' materials with
(hash // 5) mod 8 = 0, training the rest. Per fold, each input's transform (standardization and PCA of the features;
the RDF standardized and clipped at the largest absolute standardized training value) is fitted on the fold's training
sites and shared by both label sets; the target scaling is per label set and metal; MLP seeds 42, 123 and 2026. Every
site is predicted once, by its own fold's fits.

Reading: per label set, each predictor's three-seed mean prediction, the site error on the 141 points, and
D(B_D, B0_D^s) = mean error of B_D / mean error of B0_D^s - 1 (and the same without the RDF) with 95% intervals from
10,000 resamples of materials (xaspector.stats). Outputs (out/): sites.npz (name, metal, mpid, fold, validation,
y_FEFF, y_VASP), predictions/<predictor>_<labels>_seed<seed>.npz (name, y_pred, all folds), summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from xaspector import features as F
from xaspector import readout as R
from xaspector.constants import SEEDS
from xaspector.stats import Resampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from structures import read_catalog  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
METALS, SPLITS, FOLDS, VAL_EVERY, SALT = ("Ti", "Cu"), ("train", "val", "test"), 5, 8, "a26-folds:"
LABELS = ("FEFF", "VASP")
# The shared names whose VASP and FEFF structures differ: renumbered between the releases, or different neighbours.
RELEASE_RENUMBERED = ("mp-1194267_002", "mp-1194267_004", "mp-1204591_006", "mp-1204591_008", "mp-1218859_008",
                      "mp-1228151_010", "mp-1228239_010", "mp-1228365_008", "mp-1228365_010")
RELEASE_DIFFERS = ("mp-1177884_012", "mp-1201073_004", "mp-1201073_006", "mp-1201073_008", "mp-1201073_010",
                   "mp-1221952_008", "mp-1276363_009", "mp-1315810_011", "mp-763993_006")
FEATURES = {"B": "sevennet", "B0": "sevennet_untrained_s42", "B0_s43": "sevennet_untrained_s43",
            "B0_s44": "sevennet_untrained_s44"}
WITH_RDF = {"B_D": "B", "B0_D": "B0", "B0_D_s43": "B0_s43", "B0_D_s44": "B0_s44"}


def released(omnixas: Path, theory: str) -> dict:
    """(metal, name) -> spectrum for every released Ti and Cu site of a theory."""
    out = {}
    for m in METALS:
        for s in SPLITS:
            ids = (omnixas / "material_id_and_site" / f"{m}_{theory}_{s}.txt").read_text().split()
            y = np.loadtxt(omnixas / "ml_data" / f"{m}_{theory}_{s}_y.txt", ndmin=2).astype(np.float32).astype(np.float64)
            if len(ids) != len(y) or len(set(ids)) != len(ids) or y.shape[1] != 141 or not np.isfinite(y).all():
                raise ValueError(f"{theory} {m} {s}: identifiers and spectra fail the checks")
            out.update({(m, i): row for i, row in zip(ids, y)})
    return out


def material_hash(mpid):
    return int(hashlib.sha256((SALT + mpid).encode()).hexdigest(), 16)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--omnixas", type=Path, default=DATA / "omnixas")
    p.add_argument("--structures", type=Path, default=DATA / "structures_vasp")
    p.add_argument("--features", type=Path, default=DATA / "features_vasp", help="folder of the four feature folders")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-epochs", type=int, help="override, for a smoke only")
    p.add_argument("--out", type=Path, default=Path("runs/vasp_crossfit"))
    args = p.parse_args()
    from pymatgen.core import Structure
    vasp, feff = released(args.omnixas, "VASP"), released(args.omnixas, "FEFF")
    excluded = set(RELEASE_RENUMBERED) | set(RELEASE_DIFFERS)
    keys = sorted(k for k in vasp if k in feff and k[1] not in excluded)
    names = np.asarray([n for _, n in keys])
    metals = np.asarray([m for m, _ in keys])
    mpid = np.asarray([n.rsplit("_", 1)[0] for n in names])
    y = {"FEFF": np.stack([feff[k] for k in keys]), "VASP": np.stack([vasp[k] for k in keys])}
    h = [material_hash(q) for q in mpid]
    fold = np.asarray([v % FOLDS for v in h])
    validation = np.asarray([(v // FOLDS) % VAL_EVERY == 0 for v in h])
    print(json.dumps({"sites": len(names), "by_metal": {m: int((metals == m).sum()) for m in METALS}}), flush=True)

    structures, site_map = read_catalog(args.structures)
    by_metal_name = {(r["element"], n): r for n, r in site_map.items()}
    rdf = np.stack([F.rdf(Structure.from_dict(structures[by_metal_name[k]["structure_key"]]), [0])[0] for k in keys])
    rows = {}
    for predictor, folder in FEATURES.items():
        table = {}
        for m in METALS:
            with np.load(args.features / folder / f"P9_{m}.npz", allow_pickle=False) as d:
                table.update({(m, n): x for n, x in zip(d["name"].astype(str), np.asarray(d["X"], np.float64))})
        rows[predictor] = np.stack([table[k] for k in keys])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions").mkdir(exist_ok=True)
    np.savez_compressed(args.out / "sites.npz", name=names, metal=metals, mpid=mpid, fold=fold, validation=validation,
                        y_FEFF=y["FEFF"], y_VASP=y["VASP"])

    predictors = list(FEATURES) + list(WITH_RDF)
    pred = {(a, L, s): np.full((len(names), 141), np.nan) for a in predictors for L in LABELS for s in SEEDS}
    capped = {}
    t0 = time.time()
    for k in range(FOLDS):
        te = np.flatnonzero(fold == k)
        va = np.flatnonzero((fold != k) & validation)
        tr = np.flatnonzero((fold != k) & ~validation)
        c_t = R.fit_transform(rdf=rdf, train=tr)
        z_c = (rdf - c_t["channel_mean"]) / c_t["channel_scale"]
        c_t["channel_cap"] = np.float64(np.abs(z_c[tr]).max())
        capped[k] = {s: int((np.abs(z_c[i]).max(1) > c_t["channel_cap"]).sum()) for s, i in (("val", va), ("test", te))}
        for predictor in predictors:
            source = WITH_RDF.get(predictor, predictor)
            t = R.fit_transform(features=rows[source], train=tr)
            if predictor in WITH_RDF:
                t.update(c_t)
            z = R.apply_transform(t, rows[source], rdf if predictor in WITH_RDF else None)
            for L in LABELS:
                scaler = R.TargetScaler.fit(metals[tr], y[L][tr])
                for seed in SEEDS:
                    model, _, _ = R.fit(z[tr], scaler.transform(metals[tr], y[L][tr]), z[va],
                                        scaler.transform(metals[va], y[L][va]), seed, args.device,
                                        **({"max_epochs": args.max_epochs} if args.max_epochs else {}))
                    import torch
                    with torch.no_grad():
                        out = model(torch.tensor(z[te], dtype=torch.float32, device=args.device)).cpu().numpy()
                    pred[predictor, L, seed][te] = scaler.inverse(list(metals[te]), out.astype(np.float64))
            print(json.dumps({"fold": k, "predictor": predictor, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
    for (predictor, L, seed), v in pred.items():
        if not np.isfinite(v).all():
            raise ValueError(f"{predictor} {L} seed {seed}: a site was not predicted")
        np.savez_compressed(args.out / "predictions" / f"{predictor}_{L}_seed{seed}.npz", name=names, y_pred=v.astype(np.float32))

    resampler = Resampler(mpid)
    error = {(a, L): R.site_error(y[L], np.mean([pred[a, L, s] for s in SEEDS], axis=0)) for a in predictors for L in LABELS}
    summary = {"sites": len(names), "by_metal": {m: int((metals == m).sum()) for m in METALS},
               "rdf_inputs_beyond_cap": capped, "mean_error": {f"{a}_{L}": float(e.mean()) for (a, L), e in error.items()},
               "contrasts": {}}
    for L in LABELS:
        for draw in ("", "_s43", "_s44"):
            for x, base in (("B_D", "B0_D"), ("B", "B0")):
                c = resampler.compare(error[x, L], error[base + draw, L], mpid)
                summary["contrasts"][f"D_{L}({x}, {base}{draw})"] = {"D": c.point, "ci95": [c.low, c.high]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary["contrasts"], indent=1, default=float))


if __name__ == "__main__":
    main()
