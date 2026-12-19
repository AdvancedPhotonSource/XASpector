#!/usr/bin/env python3
"""Score predictions of the measured standards' XANES against their measured spectra, with a held-out calibration.

    python pipeline/measured/score_xanes.py [--predictors B_D B0_D] [--measured data/measured] \
        [--out data/measured/score_xanes]

Inputs: prepare.py's normalized XANES (measured_<El>.npz, the element's 141-point OmniXAS grid), reduce_exafs.py's
eligibility and standards_feff.py's membership (the same standards, groups and clusters as the EXAFS scoring),
predict_standards.py's XANES predictions, and the OmniXAS record for T.

Predictors, each normalized as the measured spectra are compared (the first four points' mean as the pre-edge level,
the last twenty's mean minus it as the step; a nonpositive step is an error): the named models (sites averaged with
their multiplicities, then the three seeds averaged; each seed also alone as <name>_s<seed>); T, the mean OmniXAS
FEFF9 XANES of the element's training sites; M and M_R, the mean and the inverse-squared-norm weighted mean of the
other standards' measured spectra; Z, zero (error 1).

Calibration: Gaussian broadening (sigma 0 to 4 eV), a shift (-12 to 12 eV; positive moves the spectrum to higher
energy, constant extension at the ends), an amplitude (0.5 to 1.5) and a linear background (intercept within 0.5, slope
within 0.02 per eV about the grid's centre), fitted by least squares (trust region, nine starts over shift -6, 0, 6 eV
and sigma 0, 1.5, 3 eV, the lowest cost kept) to the element's other standards outside the held-out standard's
cluster, each donor's residual divided by its own norm, then applied unchanged to the held-out standard. Error, Q,
contrasts and the 10,000 within-element cluster resamples (seed 20261023) as in score_exafs.py. Population: matched,
the standards eligible for EXAFS (the paper's), and full_panel, every standard; groups primary and every_scored.
Known answer: perturbing a held-out standard's own spectrum leaves its calibration unchanged.
Outputs (out/): summary.json (readings.<population>_<group>.contrasts.<p>_vs_<q>), standards.csv, fits.npz.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

from xaspector import data as XD

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_exafs import boot_element, contrast, ELEMENTS, SEEDS, BOOT_SEED, RESAMPLES  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
LOWER = np.asarray([-12., 0., .5, -.5, -.02])
UPPER = np.asarray([12., 4., 1.5, .5, .02])
STARTS = tuple(itertools.product((-6., 0., 6.), (0., 1.5, 3.)))
POPULATIONS = {"matched": lambda s: s["exafs_eligible"], "full_panel": lambda s: True}
GROUPS = {"primary": lambda s: s["group"] in ("absent", "released_test"), "every_scored": lambda s: True}


def normalize(values):
    values = np.asarray(values, np.float64)
    baseline = values[..., :4].mean(axis=-1, keepdims=True)
    step = values[..., -20:].mean(axis=-1, keepdims=True) - baseline
    if np.any(step <= 0):
        raise ValueError(f"Nonpositive normalization step: {step.ravel()}")
    return (values - baseline) / step


def apply_nuisance(prediction, energy, parameters):
    from scipy.ndimage import gaussian_filter1d
    values, grid = np.asarray(prediction, np.float64), np.asarray(energy, np.float64)
    shift, sigma, amplitude, intercept, slope = parameters
    step = float(np.diff(grid).mean())
    broadened = gaussian_filter1d(values, sigma / step, axis=-1, mode="nearest") if sigma > 0 else values
    shifted_grid = np.clip(grid - shift, grid[0], grid[-1])
    idx = np.clip(np.searchsorted(grid, shifted_grid, side="right") - 1, 0, len(grid) - 2)
    frac = (shifted_grid - grid[idx]) / (grid[idx + 1] - grid[idx])
    shifted = broadened[..., idx] * (1 - frac) + broadened[..., idx + 1] * frac
    return amplitude * shifted + intercept + slope * (grid - grid.mean())


def calibrate(donor_y, donor_p, energy):
    from scipy.optimize import least_squares
    donor_y, donor_p = np.atleast_2d(donor_y), np.atleast_2d(donor_p)
    norms = np.linalg.norm(donor_y, axis=1)

    def residual(theta):
        return ((apply_nuisance(donor_p, energy, theta) - donor_y) / norms[:, None]).ravel() / np.sqrt(len(donor_y))
    runs = [least_squares(residual, [s, g, 1., 0., 0.], bounds=(LOWER, UPPER), method="trf", x_scale="jac",
                          ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=4000) for s, g in STARTS]
    good = [r for r in runs if r.success and np.isfinite(r.cost)]
    return None if not good else min(good, key=lambda r: (float(r.cost), *r.x.tolist())).x


def job(args):
    el, standards, predictors, energy, population, perturb = args
    pool = [s for s in standards if s["element"] == el and POPULATIONS[population](s)]
    y = {s["name"]: s["y"].copy() for s in pool}
    if perturb is not None:
        y[perturb] = y[perturb] * 1.7 + 0.2 * np.sin(np.arange(141) / 5.0)
    cluster = {s["name"]: s["cluster"] for s in pool}
    inv = {n: 1.0 / float(np.sum(v ** 2)) for n, v in y.items()}
    out = {}
    for i in y:
        donors = [j for j in y if cluster[j] != cluster[i]]
        for p in list(predictors) + ["M", "M_R"]:
            if p in ("M", "M_R"):
                if len({cluster[j] for j in donors}) < 2:
                    continue

                def mean_of(members):
                    w = np.asarray([inv[j] if p == "M_R" else 1.0 for j in members])
                    return (np.stack([y[j] for j in members]) * w[:, None]).sum(0) / w.sum()
                pred_i = mean_of(donors)
                donor_pred = {j: mean_of([q for q in donors if cluster[q] != cluster[j]]) for j in donors}
            else:
                pred_i, donor_pred = predictors[p][i], {j: predictors[p][j] for j in donors}
            theta = calibrate(np.stack([y[j] for j in donors]), np.stack([donor_pred[j] for j in donors]), energy[el])
            if theta is None:
                out[i, p] = {"failed": True}
                continue
            fit = apply_nuisance(pred_i, energy[el], theta)
            out[i, p] = {"theta": theta.tolist(), "y_fit": fit, "R": float(np.sum((y[i] - fit) ** 2) / np.sum(y[i] ** 2))}
    return el, y, out


def load(args):
    with np.load(args.measured / "reduced" / "reduced.npz", allow_pickle=False) as d:
        eligible = dict(zip(d["name"].astype(str), d["eligible"].astype(bool)))
    membership = json.loads((args.measured / "standards_feff" / "membership.json").read_text())
    standards, energy, sites = [], {}, {}
    for el in ELEMENTS:
        with np.load(args.measured / f"measured_{el}.npz", allow_pickle=False) as m:
            energy[el], ys, compounds = np.asarray(m["energy_grid"], np.float64), np.asarray(m["y"], np.float64), m["compound"].astype(str)
        entries = json.loads((args.measured / f"structures_{el}.json").read_text())
        if [e["compound"] for e in entries] != list(compounds):
            raise ValueError(f"{el}: measured XANES and structures disagree in order")
        for i, entry in enumerate(entries):
            name = f"{el}|{i:02d}"
            sites[name] = [(f"{name}|{int(s['index'])}", int(s["multiplicity"])) for s in entry["absorber_sites"]]
            standards.append({"name": name, "element": el, "compound": entry["compound"], "y": ys[i],
                              "exafs_eligible": eligible[name], "group": membership[name]["group"],
                              "cluster": membership[name]["cluster"]})
    predictors = {}
    for model in args.predictors:
        per_seed = []
        for seed in SEEDS:
            with np.load(args.measured / "predictions" / "XANES" / model / f"predictions_standards_seed{seed}.npz", allow_pickle=False) as d:
                rows = dict(zip(d["name"].astype(str), np.asarray(d["y_pred"], np.float64)))
            per_seed.append({n: np.average(np.stack([rows[q] for q, _ in s]), axis=0, weights=[w for _, w in s])
                             for n, s in sites.items()})
            predictors[f"{model}_s{seed}"] = {n: normalize(v) for n, v in per_seed[-1].items()}
        predictors[model] = {n: normalize(np.mean([t[n] for t in per_seed], axis=0)) for n in sites}
    s = XD.load_sites(args.source)
    train = s["split"] == "train"
    y = XD.xanes_labels(args.omnixas, s["name"][train])
    t_mean = {el: y[s["metal"][train] == el].mean(0) for el in ELEMENTS}
    predictors["T"] = {n: normalize(t_mean[n.split("|")[0]]) for n in sites}
    return standards, predictors, energy


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictors", nargs="+", default=["B_D", "B0_D"])
    p.add_argument("--measured", type=Path, default=DATA / "measured")
    p.add_argument("--source", type=Path, default=DATA / "source_data")
    p.add_argument("--omnixas", type=Path, default=DATA / "omnixas")
    p.add_argument("--out", type=Path, default=DATA / "measured" / "score_xanes")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    standards, predictors, energy = load(args)
    results, ys, summary = {}, {}, {"readings": {}}
    for label, member in POPULATIONS.items():
        probes = {el: next(s["name"] for s in standards if s["element"] == el and member(s)) for el in ELEMENTS}
        tasks = [(el, standards, predictors, energy, label, None) for el in ELEMENTS]
        tasks += [(el, standards, predictors, energy, label, probes[el]) for el in ELEMENTS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            done = list(pool.map(job, tasks))
        fits = {}
        for _, y, res in done[:len(ELEMENTS)]:
            fits.update(res)
            ys.update(y)
        for el, _, res in done[len(ELEMENTS):]:
            i = probes[el]
            mine = {q for n, q in fits if n == i}
            if mine != {q for n, q in res if n == i} or not all(
                    fits[i, q].get("theta") == res[i, q].get("theta") for q in mine):
                raise SystemExit(f"Perturbing {i}'s own spectrum moved its held-out calibration ({label})")
        results[label] = fits
        names_p = sorted({q for _, q in fits})
        r = {"predictors": names_p + ["Z"], "cluster": {s["name"]: s["cluster"] for s in standards}}
        for (n, q), f in fits.items():
            if not f.get("failed"):
                r[n, q] = f["R"]
        for s in standards:
            r[s["name"], "Z"] = 1.0
        contrasts = {f"{q}_vs_M": (q, "M") for q in names_p + ["Z"] if q != "M"}
        if {"B_D", "B0_D"} <= set(args.predictors):
            contrasts["B_D_vs_B0_D"] = ("B_D", "B0_D")
        scored = [s for s in standards if member(s)]
        for group, in_group in GROUPS.items():
            groups = {el: [s["name"] for s in scored if s["element"] == el and in_group(s)] for el in ELEMENTS}
            lacking = [f"{n} {q}" for el in ELEMENTS for n in groups[el] for q in names_p if (n, q) not in r]
            if lacking:
                raise SystemExit(f"{label}/{group}: missing or failed fits: {lacking[:10]}")
            avail = [el for el in ELEMENTS if groups[el]]
            rng = np.random.default_rng(BOOT_SEED)
            nc = {el: len({r["cluster"][n] for n in groups[el]}) for el in avail}
            draws = {el: rng.integers(0, nc[el], size=(RESAMPLES, nc[el])) for el in avail}
            point = {q: float(np.mean([np.mean([r[n, q] for n in groups[el]]) for el in avail])) for q in r["predictors"]}
            boot = {q: np.mean([boot_element(r, q, groups[el], draws[el]) for el in avail], axis=0) for q in r["predictors"]}
            summary["readings"][f"{label}_{group}"] = {
                "elements": avail, "standards": {el: len(groups[el]) for el in avail}, "Q": point,
                "contrasts": {c: contrast(point[a], point[b], boot[a], boot[b]) for c, (a, b) in contrasts.items()}}
    with open(args.out / "standards.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        names_p = sorted({q for fits in results.values() for _, q in fits})
        w.writerow(["population", "name", "element", "compound", "group", "cluster", "exafs_eligible"]
                   + [f"{q}_R" for q in names_p] + [f"{q}_theta" for q in names_p])
        for label, fits in results.items():
            for s in standards:
                if not POPULATIONS[label](s):
                    continue
                ok = {q: fits.get((s["name"], q), {}) for q in names_p}
                w.writerow([label, s["name"], s["element"], s["compound"], s["group"], s["cluster"], s["exafs_eligible"]]
                           + [ok[q].get("R", "") for q in names_p] + [json.dumps(ok[q]["theta"]) if "theta" in ok[q] else ""
                                                                      for q in names_p])
    keys = sorted(results["matched"])
    np.savez_compressed(args.out / "fits.npz", name=np.asarray([n for n, _ in keys]), predictor=np.asarray([q for _, q in keys]),
                        y_fit=np.stack([results["matched"][k].get("y_fit", np.full(141, np.nan)) for k in keys]))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    c = summary["readings"]["matched_primary"]["contrasts"]
    print(json.dumps({k: [v["delta"], v["ci95"]] for k, v in c.items()}, indent=1))


if __name__ == "__main__":
    main()
