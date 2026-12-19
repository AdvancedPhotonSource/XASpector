#!/usr/bin/env python3
"""Train the MLP readout on frozen features, the RDF and the paths, as in the paper, and predict the test sites.

    python pipeline/train_readout.py --region EXAFS --features <folder of P9_<metal>.npz> --rdf --paths --size all \
        --out runs/sevennet_rdf_paths_exafs [--seeds 42 123 2026] [--rdf-width 0.02] [--onehot] [--setting 1] \
        [--metals Ti Fe] [--workers 8] [--device cuda]

Inputs: the source data folder (XASPECTOR_DATA/source_data: sites.npz, exafs_labels.npz with the clusters) and, for XANES,
the extracted OmniXAS record (XASPECTOR_DATA/omnixas). Feature folders hold one P9_<metal>.npz per metal (name, X), as
pipeline/extract_features.py writes them. --features none trains on the RDF alone. --paths adds the summed
multiple-scattering paths of the region (xaspector.paths: the k-space signal to 8.5 angstrom for EXAFS, peaks at the
half path length to 6 angstrom for XANES), computed from the clusters with --workers processes. --onehot appends the
absorbing metal (the paper does so for the RDF alone and the wACSFs, which carry no atom types).

Settings: XANES trains at learning rate 2.2819e-3 without dropout. EXAFS tries the four settings of SETTINGS at the
first seed and trains the one with the lowest mean validation error at the other seeds; --setting fixes one (the paper
reuses the first draw's setting for the second and third draws of untrained weights).

The input transform is fitted on all training sites (also for a tenth), the target scaling on the run's own training
sites. Each seed's fit is saved as a readout folder (models/seed<seed>/) and its test predictions as
predictions/seed<seed>_test.npz (name, y_pred); mean_test_error.json gives the three-seed mean prediction's error.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from xaspector import data as D
from xaspector import features as F
from xaspector import paths as P
from xaspector import readout as R
from xaspector.constants import LEARNING_RATE, RDF_WIDTH, SEEDS

SETTINGS = {0: (LEARNING_RATE, 0.0), 1: (7e-4, 0.0), 2: (LEARNING_RATE, 0.2), 3: (7e-4, 0.2)}  # (learning rate, dropout)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", choices=("XANES", "EXAFS"), required=True)
    p.add_argument("--features", required=True, help="folder of P9_<metal>.npz, or 'none'")
    p.add_argument("--rdf", action="store_true")
    p.add_argument("--rdf-width", type=float, default=RDF_WIDTH)
    p.add_argument("--paths", action="store_true")
    p.add_argument("--onehot", action="store_true")
    p.add_argument("--setting", type=int, choices=sorted(SETTINGS), help="EXAFS: train this setting, no search")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--size", choices=("all", "tenth"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--metals", nargs="+", help="restrict to these absorbers (a smaller check)")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--source", type=Path, default=Path(os.environ.get("XASPECTOR_DATA", "data")) / "source_data")
    p.add_argument("--omnixas", type=Path, default=Path(os.environ.get("XASPECTOR_DATA", "data")) / "omnixas")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.features == "none" and not (args.rdf or args.paths):
        p.error("nothing to train on: give --features, --rdf, --paths or several")

    sites = D.load_sites(args.source)
    if args.metals:
        keep = np.isin(sites["metal"], args.metals)
        sites = {k: v[keep] for k, v in sites.items()}
    names, metals = sites["name"], sites["metal"]
    pool = np.flatnonzero(sites["split"] == "train")       # the input transform's training rows
    idx = D.split_indices(sites, args.size)
    y = D.exafs_labels(args.source, names) if args.region == "EXAFS" else D.xanes_labels(args.omnixas, names)
    x = None if args.features == "none" else D.feature_rows(args.features, names, metals)
    clusters = D.clusters(args.source, names) if (args.rdf or args.paths) else None
    c = np.stack([F.rdf_from_cluster(z, xyz, args.rdf_width) for z, xyz in clusters]) if args.rdf else None
    q = P.rows(clusters, args.region, workers=args.workers) if args.paths else None
    blocks = 3 if args.paths and P.MODEL_PATHS[args.region][0] == "W" else 0  # peak form: one scale per kind of path
    onehot = metals if args.onehot else None
    transform = R.fit_transform(x, c, pool, paths=q, path_kind_blocks=blocks, metals=onehot)
    z = R.apply_transform(transform, x, c, q, onehot)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    scaler = R.TargetScaler.fit(metals[tr], y[tr])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions").mkdir(exist_ok=True)
    preds, record = [], {"args": {k: str(v) for k, v in vars(args).items()}, "train_sites": int(len(tr)),
                         "test_sites": int(len(te)), "fits": []}
    extra = {"max_epochs": args.max_epochs} if args.max_epochs else {}

    def train(seed, setting, folder):
        lr, dropout = SETTINGS[setting]
        model, best, epoch = R.fit(z[tr], scaler.transform(metals[tr], y[tr]), z[va], scaler.transform(metals[va], y[va]),
                                   seed, args.device, lr=lr, dropout=dropout, **extra)
        R.save(folder, model, transform, scaler, dropout=dropout, seed=seed, best_epoch=epoch, best_val_loss=best,
               region=args.region, size=args.size, setting=setting, lr=lr)
        readout = R.Readout(folder, args.device)
        rows = lambda i: dict(features=None if x is None else x[i], rdf=None if c is None else c[i],  # noqa: E731
                              paths=None if q is None else q[i])
        val_error = float(R.site_error(y[va], readout.predict(metals[va], **rows(va))).mean())
        return readout, best, epoch, val_error, rows

    chosen = args.setting if args.setting is not None else 0
    if args.region == "EXAFS" and args.setting is None:  # the search at the first seed
        record["settings"] = {}
        for setting in SETTINGS:
            *_, val_error, _ = train(args.seeds[0], setting, args.out / "models" / f"seed{args.seeds[0]}_setting{setting}")
            record["settings"][setting] = val_error
            print(json.dumps({"setting": setting, "val_error": val_error}), flush=True)
        chosen = min(record["settings"], key=record["settings"].get)
        (args.out / "models" / f"seed{args.seeds[0]}_setting{chosen}").rename(args.out / "models" / f"seed{args.seeds[0]}")
    record["setting"] = chosen
    for seed in args.seeds:
        start = time.time()
        if seed == args.seeds[0] and "settings" in record:
            readout = R.Readout(args.out / "models" / f"seed{seed}", args.device)
            best, epoch = readout.fit_info["best_val_loss"], readout.fit_info["best_epoch"]
            rows = lambda i: dict(features=None if x is None else x[i], rdf=None if c is None else c[i],  # noqa: E731
                                  paths=None if q is None else q[i])
        else:
            readout, best, epoch, _, rows = train(seed, chosen, args.out / "models" / f"seed{seed}")
        p_test = readout.predict(metals[te], **rows(te))
        np.savez_compressed(args.out / "predictions" / f"seed{seed}_test.npz", name=names[te], y_pred=p_test.astype(np.float32))
        preds.append(p_test)
        record["fits"].append({"seed": seed, "best_epoch": epoch, "best_val_loss": best, "seconds": round(time.time() - start),
                               "test_error": float(R.site_error(y[te], p_test).mean())})
        print(json.dumps(record["fits"][-1]), flush=True)
    record["mean_test_error"] = float(R.site_error(y[te], np.mean(preds, axis=0)).mean())
    (args.out / "mean_test_error.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"mean_test_error": record["mean_test_error"]}))


if __name__ == "__main__":
    main()
