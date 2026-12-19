#!/usr/bin/env python3
"""Score predictions of the measured standards' EXAFS against their measured chi(k), with a held-out calibration.

    python pipeline/measured/score_exafs.py [--predictors B B_D D B_r] [--measured data/measured] \
        [--out data/measured/score_exafs]

Inputs: reduce_exafs.py (reduced/), standards_feff.py (standards_feff/: FEFF10 of the standards' structures and the
membership), predict_standards.py (predictions/EXAFS/<name>/predictions_standards_seed<seed>.npz), and the source data
(sites.npz, exafs_labels.npz) for T.

Predictors, each a k^2 chi(k) per standard (sites averaged with their multiplicities, models also over their three
seeds; each seed is also scored alone as <name>_s<seed>): the named models; F, FEFF10 on the standard's structure; M, the
mean measured chi of the element's other eligible standards; M_R, the same weighted by inverse squared norm; T, the mean
training label of the element; Z, zero (error 1).

Calibration: y_fit(k) = a k^2 chi_pred(k') exp(-2 s k^2), k' = sqrt(k^2 - 0.2625 dE0), with a in [0.5, 1.5], dE0 in
[-25, 25] eV, s in [0, 0.02] angstrom^2, scored on k = 3.00 to 11.70 per angstrom (175 points). For fixed (dE0, s), a is
the bounded least-squares amplitude; (dE0, s) by L-BFGS-B from nine starts, the lowest objective kept. Held out: for
standard i, (a, dE0, s) minimize the mean error over the element's other eligible standards outside i's cluster, then
apply unchanged to i; every measured quantity excludes i (a donor j's own M is the mean over donors other than i and j).
Error per standard: R = sum (y - y_fit)^2 / sum y^2. Q_p: the mean over elements of the mean R of predictor p over the
element's standards of a group; delta(p, q) = Q_p / Q_q - 1; 95% intervals from 10,000 resamples of clusters within
each element (seed 20261023), the same draws for every predictor. An element needs three eligible clusters.
Known answers before any score: a known shift, amplitude and damping applied to a FEFF spectrum is recovered; and
perturbing a held-out standard's own spectrum leaves its calibration and prediction unchanged.

Groups: primary (absent or released_test, the paper's), absent, released_test, every_eligible. Outputs (out/):
summary.json (readings.<group>.contrasts.<p>_vs_<q>: delta, ci95), standards.csv (<p>_R per standard), fits.npz.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

import numpy as np

from xaspector import data as XD
from xaspector.constants import K_GRID

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
ELEMENTS, SEEDS = ("Ti", "Fe", "Co", "Ni", "Cu"), (42, 123, 2026)
ETOK, A_BOUNDS, E_BOUNDS, S_BOUNDS, S_SCALE = 0.2625, (0.5, 1.5), (-25.0, 25.0), (0.0, 0.02), 1000.0
STARTS = [(-20, 0), (-10, 0), (0, 0), (10, 0), (20, 0), (-20, .005), (-10, .005), (10, .005), (20, .005)]
K_SCORE = np.round(3.0 + 0.05 * np.arange(175), 10)
K_MODEL, K_MEASURED = K_GRID, np.round(0.05 * np.arange(1, 251), 10)
RESAMPLES, BOOT_SEED, LOW, HIGH = 10000, 20261023, -0.10, 1 / 0.9 - 1
POPULATIONS = {"primary": lambda s: s["group"] in ("absent", "released_test"), "absent": lambda s: s["group"] == "absent",
               "released_test": lambda s: s["group"] == "released_test", "every_eligible": lambda s: True}


# --- calibration -----------------------------------------------------------------------------------------------------

def transform(chi, native, d_e0, s):
    """k^2 chi(k') exp(-2 s k^2) on K_SCORE for rows of chi on their native grid (a = 1)."""
    kp = np.sqrt(K_SCORE ** 2 - ETOK * d_e0)
    j = np.clip(np.searchsorted(native, kp) - 1, 0, len(native) - 2)
    w = (kp - native[j]) / (native[j + 1] - native[j])
    return K_SCORE ** 2 * (chi[..., j] * (1 - w) + chi[..., j + 1] * w) * np.exp(-2 * s * K_SCORE ** 2)


def best_a(y, g):
    n = np.sum(y ** 2, axis=-1)
    den = np.sum(np.sum(g ** 2, axis=-1) / n)
    a = np.sum(np.sum(y * g, axis=-1) / n) / den if den > 0 else 1.0
    return float(np.clip(a, *A_BOUNDS))


def mean_r(y, g, a):
    return float(np.mean(np.sum((y - a * g) ** 2, axis=-1) / np.sum(y ** 2, axis=-1)))


def fit(y, chi, native):
    """(a, dE0, s) and the objective: the nine-start bounded fit of the mean R of rows y by rows chi."""
    from scipy.optimize import minimize
    y, chi = np.atleast_2d(y), np.atleast_2d(chi)

    def objective(x):
        g = transform(chi, native, x[0], x[1] / S_SCALE)
        return mean_r(y, g, best_a(y, g))
    best = None
    for start in STARTS:
        res = minimize(objective, [start[0], start[1] * S_SCALE], method="L-BFGS-B",
                       bounds=[E_BOUNDS, (S_BOUNDS[0] * S_SCALE, S_BOUNDS[1] * S_SCALE)])
        if best is None or res.fun < best.fun:  # ties go to the first start
            best = res
    d_e0, s = float(best.x[0]), float(best.x[1] / S_SCALE)
    return (best_a(y, transform(chi, native, d_e0, s)), d_e0, s), float(best.fun), bool(best.success)


def target(chi):
    return K_SCORE ** 2 * np.interp(K_SCORE, K_MEASURED, chi)


def element_job(job):
    """Every predictor's held-out fit for the eligible standards of one element."""
    el, standards, predictors, perturb = job
    mine = [s for s in standards if s["element"] == el and s["eligible"]]
    y = {s["name"]: target(s["chi"]) for s in mine}
    chi_meas = {s["name"]: s["chi"] for s in mine}
    if perturb is not None:
        y[perturb] = y[perturb] * 3.0 + 5.0 * np.sin(K_SCORE)
        chi_meas[perturb] = np.interp(K_MEASURED, K_SCORE, y[perturb] / K_SCORE ** 2)
    cluster = {s["name"]: s["cluster"] for s in mine}
    inv_norm = {n: 1.0 / np.sum(y[n] ** 2) for n in y}
    out = {}
    for i in y:
        donors = [j for j in y if cluster[j] != cluster[i]]
        for p in list(predictors) + ["M", "M_R"]:
            if p in ("M", "M_R"):
                if len({cluster[j] for j in donors}) < 2:
                    continue

                def m_of(pool):
                    w = np.asarray([inv_norm[j] if p == "M_R" else 1.0 for j in pool])
                    return (np.stack([chi_meas[j] for j in pool]) * w[:, None]).sum(0) / w.sum()
                pred_i, native = m_of(donors), K_MEASURED
                donor_pred = {j: m_of([q for q in donors if cluster[q] != cluster[j]]) for j in donors}
            else:
                if i not in predictors[p] or any(j not in predictors[p] for j in donors):
                    continue
                pred_i, native = predictors[p][i], K_MODEL
                donor_pred = {j: predictors[p][j] for j in donors}
            params, objective, ok = fit(np.stack([y[j] for j in donors]), np.stack([donor_pred[j] for j in donors]), native)
            out[i, p] = {"held_out": params, "objective": objective, "success": ok, "donors": len(donors),
                         "y_fit": params[0] * transform(pred_i, native, params[1], params[2])}
    return el, y, out


def known_answer(chi):
    truth = (0.8, 6.0, 0.003)
    params, objective, _ = fit(truth[0] * transform(chi, K_MODEL, truth[1], truth[2]), chi, K_MODEL)
    passed = (abs(params[0] - truth[0]) < 1e-3 and abs(params[1] - truth[1]) < 0.05 and abs(params[2] - truth[2]) < 1e-5
              and objective < 1e-8)
    return {"truth": truth, "recovered": params, "objective": objective, "passed": bool(passed)}


# --- statistics ------------------------------------------------------------------------------------------------------

def contrast(point_p, point_q, boot_p, boot_q):
    if not (np.isfinite(point_p) and np.isfinite(point_q)) or point_q == 0:
        return {"delta": None, "ci95": None}
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = boot_p / boot_q - 1
    d = float(point_p / point_q - 1)
    if not np.isfinite(ratio).all():
        return {"delta": d, "ci95": None}
    lo, hi = (float(v) for v in np.quantile(ratio, [0.025, 0.975]))
    return {"delta": d, "ci95": [lo, hi], "direction": "better" if hi < 0 else "worse" if lo > 0 else "unresolved",
            "equivalent": bool(lo >= LOW and hi <= HIGH)}


def boot_element(r, p, members, draws):
    """Resampled mean R of one element: clusters drawn with replacement, every standard of a drawn cluster with it."""
    clusters = {}
    for n in members:
        clusters.setdefault(r["cluster"][n], []).append(n)
    keys = sorted(clusters)
    sums = np.asarray([sum(r[n, p] for n in clusters[c]) for c in keys])
    counts = np.asarray([len(clusters[c]) for c in keys])
    return sums[draws].sum(1) / counts[draws].sum(1)


def readings(scored, r, elements, contrasts):
    out = {}
    for label, member in POPULATIONS.items():
        groups = {el: [s["name"] for s in scored if s["element"] == el and member(s)] for el in elements}
        avail = [el for el in elements if groups[el]]
        if not avail:
            out[label] = {"contrasts": "no element has a standard of this group"}
            continue
        rng = np.random.default_rng(BOOT_SEED)
        n_clusters = {el: len({r["cluster"][n] for n in groups[el]}) for el in avail}
        draws = {el: rng.integers(0, n_clusters[el], size=(RESAMPLES, n_clusters[el])) for el in avail}
        point_el = {(el, q): float(np.mean([r[n, q] for n in groups[el]])) for el in avail for q in r["predictors"]}
        point = {q: float(np.mean([point_el[el, q] for el in avail])) for q in r["predictors"]}
        boot = {q: np.mean([boot_element(r, q, groups[el], draws[el]) for el in avail], axis=0) for q in r["predictors"]}
        out[label] = {"elements": avail, "standards": {el: len(groups[el]) for el in avail}, "Q": point,
                      "contrasts": {c: contrast(point[a], point[b], boot[a], boot[b]) for c, (a, b) in contrasts.items()},
                      "per_element_mean_R": {el: {q: point_el[el, q] for q in r["predictors"]} for el in avail}}
    return out


# --- inputs ----------------------------------------------------------------------------------------------------------

def load(args):
    with np.load(args.measured / "reduced" / "reduced.npz", allow_pickle=False) as d:
        red = {k: d[k] for k in d.files}
    membership = json.loads((args.measured / "standards_feff" / "membership.json").read_text())
    with np.load(args.measured / "standards_feff" / "feff.npz", allow_pickle=False) as d:
        feff = dict(zip(d["name"].astype(str), np.asarray(d["k2chi"], np.float64)))
    sites = {}
    for el in ELEMENTS:
        for i, entry in enumerate(json.loads((args.measured / f"structures_{el}.json").read_text())):
            sites[f"{el}|{i:02d}"] = [(f"{el}|{i:02d}|{int(s['index'])}", int(s["multiplicity"])) for s in entry["absorber_sites"]]

    def site_mean(table, std):
        if any(n not in table for n, _ in sites[std]):
            return None
        w = np.asarray([m for _, m in sites[std]], np.float64)
        return (np.stack([table[n] for n, _ in sites[std]]) * w[:, None]).sum(0) / w.sum()
    standards = [{"name": n, "element": n.split("|")[0], "compound": str(red["compound"][r]), "mp_id": str(red["mp_id"][r]),
                  "eligible": bool(red["eligible"][r]), "group": membership[n]["group"], "cluster": membership[n]["cluster"],
                  "chi": red["chi"][r].astype(np.float64)} for r, n in enumerate(red["name"].astype(str))]
    predictors = {}

    def add(name, table):
        values = {s["name"]: site_mean(table, s["name"]) for s in standards}
        missing = [n for n, v in values.items() if v is None]
        if missing:
            raise ValueError(f"{name}: no prediction for every site of {missing[:5]}")
        predictors[name] = {n: v / K_MODEL ** 2 for n, v in values.items()}
    add("F", feff)
    for model in args.predictors:
        per_seed = []
        for seed in SEEDS:
            with np.load(args.measured / "predictions" / "EXAFS" / model / f"predictions_standards_seed{seed}.npz", allow_pickle=False) as d:
                add(f"{model}_s{seed}", dict(zip(d["name"].astype(str), np.asarray(d["y_pred"], np.float64))))
            per_seed.append(predictors[f"{model}_s{seed}"])
        predictors[model] = {n: np.mean([t[n] for t in per_seed], axis=0) for n in per_seed[0]}
    sites_npz = XD.load_sites(args.source)
    train = sites_npz["split"] == "train"
    y = XD.exafs_labels(args.source, sites_npz["name"][train])
    metal = sites_npz["metal"][train]
    t_mean = {el: y[metal == el].mean(0) / K_MODEL ** 2 for el in ELEMENTS}
    predictors["T"] = {s["name"]: t_mean[s["element"]] for s in standards}
    return standards, predictors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictors", nargs="+", default=["B", "B_D", "D", "B_r"])
    p.add_argument("--measured", type=Path, default=DATA / "measured")
    p.add_argument("--source", type=Path, default=DATA / "source_data")
    p.add_argument("--out", type=Path, default=DATA / "measured" / "score_exafs")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    standards, predictors = load(args)
    eligible = [s for s in standards if s["eligible"]]
    n_clusters = {el: len({s["cluster"] for s in eligible if s["element"] == el}) for el in ELEMENTS}
    elements = [el for el in ELEMENTS if n_clusters[el] >= 3]
    summary = {"unavailable_elements": {el: f"{n_clusters[el]} eligible clusters" for el in ELEMENTS if el not in elements}}
    first = next(s["name"] for s in eligible if s["element"] == elements[0])
    summary["known_answer"] = known_answer(predictors["F"][first])
    if not summary["known_answer"]["passed"]:
        raise SystemExit(f"The calibration does not recover a known transformation: {summary['known_answer']}")
    probes = {el: next(s["name"] for s in eligible if s["element"] == el) for el in elements}
    jobs = [(el, standards, predictors, None) for el in elements] + [(el, standards, predictors, probes[el]) for el in elements]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(element_job, jobs))
    fits, ys = {}, {}
    for _, y, res in results[:len(elements)]:
        fits.update(res)
        ys.update(y)
    for el, _, res in results[len(elements):]:
        i = probes[el]
        mine = sorted(q for n, q in fits if n == i)
        if sorted(q for n, q in res if n == i) != mine or not all(
                np.array_equal(res[i, q]["y_fit"], fits[i, q]["y_fit"]) for q in mine):
            raise SystemExit(f"Perturbing {i}'s own spectrum moved its held-out calibration")
    names_p = sorted({q for _, q in fits})
    scored = [s for s in eligible if s["element"] in elements]
    r = {"predictors": names_p + ["Z"], "cluster": {s["name"]: s["cluster"] for s in scored}}
    for s in scored:
        n = s["name"]
        r[n, "Z"] = 1.0
        for q in names_p:
            f = fits[n, q]
            f["R"] = r[n, q] = float(np.sum((ys[n] - f["y_fit"]) ** 2) / np.sum(ys[n] ** 2))
    contrasts = {f"{q}_vs_M": (q, "M") for q in names_p + ["Z"] if q != "M"}
    contrasts.update({f"{q}_vs_F": (q, "F") for q in args.predictors})
    if {"B_D", "B_r"} <= set(args.predictors):
        contrasts["B_D_vs_B_r"] = ("B_D", "B_r")
    summary.update({"elements": elements, "standards": len(standards), "eligible": len(eligible),
                    "groups": {g: sum(s["group"] == g for s in eligible) for g in ("absent", "released_test", "train_or_val")},
                    "predictors": names_p, "failed_fits": [f"{n} {q}" for (n, q), f in fits.items() if not f["success"]],
                    "readings": readings(scored, r, elements, contrasts)})
    with open(args.out / "standards.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["name", "element", "compound", "mp_id", "eligible", "group", "cluster"]
                   + [f"{q}_{x}" for q in names_p for x in ("R", "a", "dE0", "s")])
        for s in standards:
            n = s["name"]
            w.writerow([n, s["element"], s["compound"], s["mp_id"], s["eligible"], s["group"], s["cluster"]]
                       + sum(([fits[n, q].get("R", ""), *fits[n, q]["held_out"]] if (n, q) in fits else [""] * 4
                              for q in names_p), []))
    keys = sorted(fits)
    np.savez_compressed(args.out / "fits.npz", name=np.asarray([n for n, _ in keys]), predictor=np.asarray([q for _, q in keys]),
                        k=K_SCORE, y=np.stack([ys[n] for n, _ in keys]), y_fit=np.stack([fits[k]["y_fit"] for k in keys]))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    c = summary["readings"]["primary"]["contrasts"]
    print(json.dumps({k: [v["delta"], v["ci95"]] for k, v in c.items()}, indent=1))


if __name__ == "__main__":
    main()
