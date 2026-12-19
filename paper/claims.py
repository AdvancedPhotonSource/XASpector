"""Every quantitative claim of the paper, recomputed from the source data.

    python paper/claims.py        (XASPECTOR_DATA as for paper/data.py)

Writes build/numbers.json: one entry per claim id of expected.csv (a number, a list or dict of numbers, a contrast
{point, low, high} as fractions, a count, a name, or {holds, detail} for a statement), and under "tables" the values of
Table 1 and the Supplementary Tables that tables.py formats. Contrasts on the test sites use the paper's estimator
(data.compare). The analyses that are not test predictions of the models are rebuilt from their saved outputs under
source_data/analyses, recomputing from per-site or per-standard values where those are saved; each section names the
estimator it reproduces.

Models (source_data/models.json): on XANES the features enter with the RDF ({p}_rdf), on EXAFS with the RDF and the
paths ({p}_rdf_paths); "scratch" is the from-scratch network in the version with the lowest validation error for each
region and training size. Untrained entries average the site errors of the three draws of weights.
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import re
from pathlib import Path

import numpy as np

import data as S
from xaspector import data as D
from xaspector import paths as P
from xaspector.constants import METALS, RESAMPLES
from xaspector.stats import Resampler

BUILD = Path(os.environ.get("XASPECTOR_BUILD", Path(__file__).resolve().parent / "build"))
AN = S.SOURCE / "analyses"
POTS = tuple(S.POTENTIALS)
SIZES = ("all", "tenth")
SEEDS = (42, 123, 2026)
OUT: dict = {}
TABLES: dict = {}


def put(cid, value):
    OUT[cid] = value


def con(c):
    return {"point": c.point, "low": c.low, "high": c.high}


def holds(flag, **detail):
    return {"holds": bool(flag), "detail": detail}


def mpid_of(names):
    return np.asarray([n.rsplit("_", 1)[0] for n in names])


def mean_prediction(files, names):
    """Seed-mean prediction of the named sites from npz files holding name and y_pred."""
    out = []
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            row = {n: i for i, n in enumerate(d["name"].astype(str))}
            out.append(np.asarray(d["y_pred"], np.float64)[[row[n] for n in names]])
    return np.mean(out, axis=0)


def ours(p, region):
    """The model of the main text: the features with the RDF on XANES, with the RDF and the paths on EXAFS."""
    return f"{p}_rdf" if region == "XANES" else f"{p}_rdf_paths"


def err(model, region, size="all"):
    """Per-site errors of a model; a name with {d} is an untrained model, averaged over the three draws."""
    return S.untrained_error(model, region, size) if "{d}" in model else S.site_error(model, region, size)


def c(x, y, region, size="all", mask=None):
    return S.compare(err(x, region, size) if isinstance(x, str) else x,
                     err(y, region, size) if isinstance(y, str) else y, region, size, mask)


def d_point(x, y, region, size="all"):
    return float(err(x, region, size).mean() / err(y, region, size).mean() - 1)


# ------------------------------------------------------------------------------------------------ test-site helpers
def windows_k():
    """The 1 per angstrom windows 0-1 to 11-12 of the EXAFS k grid (k = 12 itself falls outside, as in the figures)."""
    bins = np.digitize(S.k_grid(), np.arange(0, 12.01, 1.0)) - 1
    return {b: bins == b for b in range(12)}


def windows_e():
    """The 2.5 eV (10-point) windows of the XANES grid, keyed by their start in eV."""
    edges = np.arange(0, 142, 10)
    return {a * 0.25: slice(a, b) for a, b in zip(edges[:-1], edges[1:])}


def residual(model, region, size="all"):
    return ((S.labels(region) - S.prediction(model, region, size)) ** 2).sum(0)


def window_error(model, region="EXAFS"):
    """Per window: squared residuals summed over test sites and window, over the summed squared simulated spectra."""
    r, y2 = residual(model, region), (S.labels(region) ** 2).sum(0)
    wins = windows_k() if region == "EXAFS" else windows_e()
    return {w: float(r[m].sum() / y2[m].sum()) for w, m in wins.items()}


def window_contrast(x, y, region):
    """Per window: the ratio of the two models' squared residuals summed over test sites and window, minus 1."""
    rx, ry = residual(x, region), residual(y, region)
    wins = windows_k() if region == "EXAFS" else windows_e()
    return {w: float(rx[m].sum() / ry[m].sum() - 1) for w, m in wins.items()}


def damped_error(model, sigma2):
    w = np.exp(-2 * sigma2 * S.k_grid() ** 2)
    return S.error(S.labels("EXAFS") * w, S.prediction(model, "EXAFS") * w)


def per_metal(model, region, size="all"):
    e, m = S.site_error(model, region, size), S.test_metals()
    return {"All": float(e.mean()), **{x: float(e[m == x].mean()) for x in METALS}}


def unseen_mask():
    s = S.sites()
    seen = np.unique(s["mpid"][np.isin(s["split"], ["train", "val"])])
    return ~np.isin(S.test_materials(), seen)


def half_width(con_):
    return max(con_.point - con_.low, con_.high - con_.point)


# ------------------------------------------------------------------------------------------------------- the sites
def sites_and_splits():
    s = S.sites()
    names = S.test_sites()
    put("n_sites", len(s["name"]))
    with np.load(S.SOURCE / "exafs_labels.npz", allow_pickle=False) as d:
        put("n_unbuildable", len(d["name"]) - len(s["name"]))
    put("n_test", len(names))
    put("test_sites_materials", [len(names), len(np.unique(S.test_materials()))])
    rows = {}
    for m in METALS + ("All",):
        sel = np.ones(len(s["name"]), bool) if m == "All" else s["metal"] == m
        row = []
        for part in ("train", "val", "test"):
            p = sel & (s["split"] == part)
            row += [int(p.sum()), len(np.unique(s["mpid"][p]))]
        row.append(int((sel & (s["split"] == "train") & s["tenth"].astype(bool)).sum()))
        rows[m] = row
    TABLES["data"] = rows
    u = unseen_mask()
    put("unseen_sites_materials", [int(u.sum()), len(np.unique(S.test_materials()[u]))])
    put("shared_sites", [int((~u).sum()), len(names)])
    put("path_columns", [P.width("K", 8.5), P.width("W", 6.0)])
    # hematite in the catalog cell (Fig. 1): the six Fe-O distances of the test site's cluster
    z, xyz = S.cluster("mp-19770_000")
    d = np.sort(np.linalg.norm(xyz[z == 8] - xyz[0], axis=1))[:6]
    put("hematite_fe_o", [float(d[:3].mean()), float(d[3:].mean())])


# ----------------------------------------------------------------------------------------- Table 1 and the main text
SUMMARY_ROWS = [("None|RDF", "rdf"), ("None|RDF + paths", "rdf_paths"), ("wACSFs|RDF", "descriptor_rdf"),
                ("wACSFs|RDF + paths", "descriptor_rdf_paths")]
for _p, _n in S.POTENTIALS.items():
    SUMMARY_ROWS += [(f"{_n}|None", _p), (f"{_n}|RDF", f"{_p}_rdf"), (f"{_n}|RDF + paths", f"{_p}_rdf_paths")]
for _p, _n in S.POTENTIALS.items():
    SUMMARY_ROWS += [(f"untrained {_n}|RDF", _p + "_rdf_untrained{d}"),
                     (f"untrained {_n}|RDF + paths", _p + "_rdf_paths_untrained{d}")]
COLUMNS = [("XANES", "all"), ("XANES", "tenth"), ("EXAFS", "all"), ("EXAFS", "tenth")]


def summary_table():
    """Table 1: every model against the from-scratch network, point estimates; the intervals' largest half-width."""
    rows, widths = {}, {"XANES": 0.0, "EXAFS": 0.0}
    for key, model in SUMMARY_ROWS:
        rows[key] = []
        for region, size in COLUMNS:
            con_ = c(model, "scratch", region, size)
            rows[key].append(con_.point)
            widths[region] = max(widths[region], half_width(con_))
    TABLES["summary"] = rows
    put("table1_half_widths", [widths["XANES"], widths["EXAFS"]])
    put("table1_half_width_max", max(widths.values()))


def main_comparisons():
    put("abstract_xanes", {p: d_point(f"{p}_rdf", "scratch", "XANES") for p in POTS})
    put("abstract_exafs", {p: d_point(f"{p}_rdf_paths", "scratch", "EXAFS") for p in POTS})
    put("features_alone_exafs", {p: d_point(p, "scratch", "EXAFS") for p in POTS})
    feat = {p: con(c(p, "scratch", "XANES")) for p in POTS}
    put("features_alone_beat_xanes", holds(feat["sevennet"]["high"] < 0 and feat["uma"]["high"] < 0
                                           and feat["mace"]["point"] > 0, xanes=feat))
    put("rdf_paths_vs_scratch_exafs", d_point("rdf_paths", "scratch", "EXAFS"))
    put("rdf_vs_scratch_xanes", d_point("rdf", "scratch", "XANES"))
    put("features_on_rdf_paths_exafs", {p: d_point(f"{p}_rdf_paths", "rdf_paths", "EXAFS") for p in POTS})
    put("features_on_rdf_xanes", {p: d_point(f"{p}_rdf", "rdf", "XANES") for p in POTS})
    put("xanes_rdf_paths_vs_scratch", [d_point("rdf", "scratch", "XANES"), d_point("rdf_paths", "scratch", "XANES")])
    # XANES paths with the pretrained features, in Table 1's percentage points
    pts = {s: {p: 100 * (d_point(f"{p}_rdf_paths", "scratch", "XANES", s) - d_point(f"{p}_rdf", "scratch", "XANES", s))
               for p in POTS} for s in SIZES}
    put("xanes_paths_points_all", holds(max(abs(v) for v in pts["all"].values()) < 2, points=pts["all"]))
    put("xanes_paths_points_tenth", [-v for v in pts["tenth"].values()])
    # the leads of our models (Fig. 2f, purple)
    for s in SIZES:
        put(f"lead_xanes_{s}", {p: d_point(f"{p}_rdf", "scratch", "XANES", s) for p in POTS})
        put(f"lead_exafs_{s}", {p: d_point(f"{p}_rdf_paths", "scratch", "EXAFS", s) for p in POTS})
    put("vs_omnixas", d_point("sevennet_rdf", "omnixas", "XANES"))
    # wACSFs
    put("wacsf_no_better_xanes", holds(all(c("descriptor_rdf", "scratch", "XANES", s).high > 0 for s in SIZES),
                                       **{s: con(c("descriptor_rdf", "scratch", "XANES", s)) for s in SIZES}))
    put("features_vs_wacsf_xanes", {f"{p}_{s}": d_point(f"{p}_rdf", "descriptor_rdf", "XANES", s)
                                    for p in POTS for s in SIZES})
    put("features_vs_wacsf_exafs", {f"{p}_{s}": d_point(f"{p}_rdf_paths", "descriptor_rdf_paths", "EXAFS", s)
                                    for p in POTS for s in SIZES})
    # site by site (Supplementary Note 1)
    put("site_wins", [float((S.site_error(ours("sevennet", r), r) < S.site_error("scratch", r)).mean())
                      for r in ("XANES", "EXAFS")])
    # the from-scratch versions (Methods, Supplementary Note 2)
    put("published_vs_used", [d_point("scratch_published", "scratch", r) for r in ("XANES", "EXAFS")])
    put("two_layers_test", d_point("scratch_two_layers", "scratch", "EXAFS"))
    put("leads_vs_two_layers", {p: d_point(f"{p}_rdf_paths", "scratch_two_layers", "EXAFS") for p in POTS})
    put("leads_vs_used", {p: d_point(f"{p}_rdf_paths", "scratch", "EXAFS") for p in POTS})
    # validation error averaged over the three training runs: the mean over runs of each run's mean site error
    val = {}
    for arm, folder in (("A_L", "exafs_control"), ("A_L2", "exafs")):
        files = [AN / "scratch_search" / folder / "predictions" / f"{arm}_EXAFS_all_c2_seed{s}_val.npz" for s in SEEDS]
        runs = []
        for f in files:
            with np.load(f, allow_pickle=False) as d:
                names, p = d["name"].astype(str), np.asarray(d["y_pred"], np.float64)
            runs.append(S.error(D.exafs_labels(S.SOURCE, names), p).mean())
        val[arm] = np.mean(runs)
    put("two_layers_val", float(val["A_L2"] / val["A_L"] - 1))
    # per metal (Supplementary Note 3)
    m = S.test_metals()
    put("per_metal_xanes", {x: c("sevennet_rdf", "scratch", "XANES", mask=m == x).point for x in METALS})
    put("per_metal_exafs", {x: c("sevennet_rdf_paths", "scratch", "EXAFS", mask=m == x).point for x in METALS})
    put("paths_every_metal", holds(all(c(f"{p}_rdf_paths", f"{p}_rdf", "EXAFS", mask=m == x).point < 0
                                       for p in POTS for x in METALS)))
    rows = {"XANES": ["scratch", "rdf", "descriptor_rdf", "sevennet", "sevennet_untrained42"]
            + [f"{p}_rdf" for p in POTS] + [f"{p}_rdf_untrained42" for p in POTS],
            "EXAFS": ["scratch", "scratch_paths", "rdf", "rdf_paths", "descriptor_rdf", "descriptor_rdf_paths",
                      "sevennet", "sevennet_untrained42", "sevennet_broad_rdf", "sevennet_rdf", "sevennet_rdf_paths",
                      "mace", "mace_rdf", "mace_rdf_paths", "uma", "uma_rdf", "uma_rdf_paths"]
            + [f"{p}_rdf{k}_untrained42" for p in POTS for k in ("", "_paths")]}
    TABLES["per_metal"] = {r: {k: per_metal(k, r) for k in ks} for r, ks in rows.items()}
    quart = {}
    for region in ("XANES", "EXAFS"):
        e_s, e_o = S.site_error("scratch", region), S.site_error(ours("sevennet", region), region)
        q = {}
        for x in ("All",) + METALS:
            sel = np.ones(len(m), bool) if x == "All" else m == x
            q[x] = {"scratch": np.percentile(e_s[sel], [25, 50, 75]).tolist(),
                    "ours": np.percentile(e_o[sel], [25, 50, 75]).tolist(),
                    "change": float(e_o[sel].mean() / e_s[sel].mean() - 1)}
        quart[region] = q
    TABLES["quartiles"] = quart
    # OmniXAS reproduced (fine-tuned universal model)
    put("omnixas_error", float(S.site_error("omnixas", "XANES").mean()))
    put("omnixas_ours_scratch", [d_point("sevennet_rdf", "omnixas", "XANES"), d_point("scratch", "omnixas", "XANES")])


def single_models():
    """Methods: each single training run of one model against each of the other (nine pairings)."""
    beats = {}
    for p in POTS:
        for region in ("XANES", "EXAFS"):
            for s in SIZES:
                y = S.labels(region)
                mine = [S.error(y, S.single(ours(p, region), region, s, k)).mean() for k in SEEDS]
                theirs = [S.error(y, S.single("scratch", region, s, k)).mean() for k in SEEDS]
                beats[f"{p}_{region}_{s}"] = max(mine) < min(theirs)
    put("single_models_beat", holds(all(beats.values()), **beats))
    y = S.labels("EXAFS")
    pairs = {}
    for p in POTS:
        a = [S.error(y, S.single(f"{p}_rdf_paths", "EXAFS", "all", k)).mean() for k in SEEDS]
        b = [S.error(y, S.single(f"{p}_rdf", "EXAFS", "all", k)).mean() for k in SEEDS]
        pairs[p] = [float(x / z - 1) for x, z in itertools.product(a, b)]
    put("paths_single_pairings", pairs)
    put("paths_single_pairings_all", [x for v in pairs.values() for x in v])
    put("paths_averaged", {p: d_point(f"{p}_rdf_paths", f"{p}_rdf", "EXAFS") for p in POTS})


# ------------------------------------------------------------------------------------------ EXAFS and distances
def exafs_resolution():
    names, k = S.test_sites(), S.k_grid()
    y = S.labels("EXAFS")
    e = {m: S.site_error(m, "EXAFS") for m in ("sevennet", "sevennet_broad_rdf", "sevennet_rdf", "sevennet_rdf_paths")}
    low_b = S.error(y[:, k < 6], S.prediction("sevennet", "EXAFS")[:, k < 6])
    ok = (e["sevennet_rdf_paths"] <= np.quantile(e["sevennet_rdf_paths"], 0.25)) & (low_b <= np.median(low_b))
    step = np.minimum.reduce([e["sevennet"] / e["sevennet_broad_rdf"], e["sevennet_broad_rdf"] / e["sevennet_rdf"],
                              e["sevennet_rdf"] / e["sevennet_rdf_paths"]])
    ok &= unseen_mask()
    i = int(np.where(ok)[0][np.argsort(-step[ok])][0])  # Fig. 3a's site, by the rule of its figure script
    put("fig3_site", names[i].rsplit("_", 1)[0])
    per = {}
    for model in ("sevennet", "sevennet_rdf"):
        p = S.prediction(model, "EXAFS")[i]
        per[model] = {b: float(((y[i, w] - p[w]) ** 2).sum() / (y[i, w] ** 2).sum()) for b, w in windows_k().items()}
    f = per["sevennet"]
    put("fig3_features_alone_to_6", holds(max(f[b] for b in range(6)) < min(f[b] for b in range(6, 12)), windows=f))
    put("fig3_sharp_follows", holds(all(v < 0.5 for v in per["sevennet_rdf"].values())
                                    and e["sevennet_rdf_paths"][i] < e["sevennet_rdf"][i] < e["sevennet_broad_rdf"][i]
                                    < e["sevennet"][i], windows=per["sevennet_rdf"],
                                    errors={m: float(v[i]) for m, v in e.items()}))
    put("phase_drift", [2 * 12 * 0.25, 2 * 12 * 0.02])
    w = window_contrast("sevennet_rdf", "sevennet", "EXAFS")
    put("sharp_vs_features_1_2", w[1])
    put("sharp_vs_features_above_6", [w[b] for b in range(6, 12)])
    wp = window_contrast("sevennet_rdf_paths", "scratch", "EXAFS")
    put("paths_beat_scratch_every_k", holds(all(wp[b] < 0 for b in range(1, 12)), windows=wp))
    put("sharp_vs_broad", d_point("sevennet_rdf", "sevennet_broad_rdf", "EXAFS"))
    put("paths_on_features", {f"{p}_{s}": d_point(f"{p}_rdf_paths", f"{p}_rdf", "EXAFS", s) for p in POTS for s in SIZES})
    tenth = [d_point(f"{p}_rdf_paths", f"{p}_rdf", "EXAFS", "tenth") for p in POTS]
    put("paths_on_features_tenth", tenth)
    put("paths_tenth_about_5", holds(all(-0.06 < v < -0.04 for v in tenth), values=tenth))
    wk = window_contrast("sevennet_rdf_paths", "sevennet_rdf", "EXAFS")
    put("paths_every_k", holds(all(v < 0 for v in wk.values()), windows=wk))
    others = {"rdf": d_point("rdf_paths", "rdf", "EXAFS"),
              "wacsf": d_point("descriptor_rdf_paths", "descriptor_rdf", "EXAFS"),
              **{f"{p}_untrained": d_point(p + "_rdf_paths_untrained{d}", p + "_rdf_untrained{d}", "EXAFS") for p in POTS}}
    mine = [d_point(f"{p}_rdf_paths", f"{p}_rdf", "EXAFS") for p in POTS]
    put("paths_others_alike", holds(all(abs(v - np.mean(mine)) < 0.05 for v in others.values()), others=others,
                                    ours=mine))
    # Table S8 (error by wavenumber) and its statement
    cols = ["scratch", "rdf_paths"] + [f"{p}_rdf_paths" for p in POTS]
    tab = {b: [window_error(m)[b] for m in cols] for b in range(1, 12)}
    TABLES["by_k"] = tab
    put("by_k_below", holds(all(max(v[2:]) < min(v[:2]) for v in tab.values())))


def damping():
    rows = {}
    for s2 in (0.0, 0.003, 0.005, 0.0075, 0.01):
        e = {m: damped_error(m, s2) for m in ("scratch", "sevennet_broad_rdf", "sevennet_rdf", "sevennet_rdf_paths")}
        rows[s2] = {"means": [float(v.mean()) for v in e.values()],
                    "vs_broad": float(e["sevennet_rdf"].mean() / e["sevennet_broad_rdf"].mean() - 1),
                    "vs_scratch": float(e["sevennet_rdf_paths"].mean() / e["scratch"].mean() - 1)}
    TABLES["damping"] = rows
    put("damping_sharp_vs_broad", [rows[s]["vs_broad"] for s in (0.0, 0.005, 0.01)])
    put("damping_paths_vs_scratch", [r["vs_scratch"] for r in rows.values()])
    put("damping_paths_least", max(r["vs_scratch"] for r in rows.values()))
    put("damping_means", [rows[0.0]["means"][3], rows[0.01]["means"][3], rows[0.0]["means"][0], rows[0.01]["means"][0]])


# ---------------------------------------------------------------------------------------- pretrained vs untrained
def pretraining():
    put("pre_features_xanes", {f"{p}_{d}_{s}": d_point(p, f"{p}_untrained{d}", "XANES", s)
                               for p in POTS for d in S.DRAWS for s in SIZES})
    ex = {f"{p}_{d}_{s}": d_point(p, f"{p}_untrained{d}", "EXAFS", s) for p in POTS for d in S.DRAWS for s in SIZES}
    put("pre_features_exafs", holds(all(v < 0 for k, v in ex.items() if not k.startswith("uma")), exafs=ex))
    put("pre_paths_exafs_all", {f"{p}_{d}": d_point(f"{p}_rdf_paths", f"{p}_rdf_paths_untrained{d}", "EXAFS")
                                for p in POTS for d in S.DRAWS})
    put("pre_paths_exafs_tenth", {p: d_point(f"{p}_rdf_paths", p + "_rdf_paths_untrained{d}", "EXAFS", "tenth")
                                  for p in POTS})
    # XANES with the RDF: against each draw, all training data; with the RDF and the paths: against the mean of the
    # three draws, both training sizes; the intervals in whole percent
    xr = {f"{p}_{d}": con(c(f"{p}_rdf", f"{p}_rdf_untrained{d}", "XANES")) for p in POTS for d in S.DRAWS}
    xp = {f"{p}_{s}": con(c(f"{p}_rdf_paths", p + "_rdf_paths_untrained{d}", "XANES", s)) for p in POTS for s in SIZES}
    put("pre_rdf_xanes", {k: v["point"] for k, v in xr.items()})
    put("pre_rdf_paths_xanes", {k: v["point"] for k, v in xp.items()})
    put("pre_xanes_intervals", holds(all(-11 <= round(100 * v["low"]) and round(100 * v["high"]) <= -3
                                         for v in [*xr.values(), *xp.values()]), rdf=xr, rdf_paths=xp))
    alone = {f"{p}_{d}_{r}": con(c(f"{p}_rdf{k}_untrained{d}", f"rdf{k}", r))
             for p in POTS for d in S.DRAWS for r, k in (("XANES", ""), ("EXAFS", "_paths"))}
    put("untrained_beat_inputs_alone", holds(all(v["high"] < 0 for v in alone.values()), **alone))
    # Table S5: the features with the RDF against the RDF alone (EXAFS: both with the paths)
    t = {}
    for p in POTS:
        for label, d in [("pretrained", None), ("untrained 1", 42), ("untrained 2", 43), ("untrained 3", 44)]:
            tag = "" if d is None else f"_untrained{d}"
            cells = [con(c(f"{p}_rdf{tag}", "rdf", "XANES", s)) for s in SIZES]
            cells += [con(c(f"{p}_rdf_paths{tag}", "rdf_paths", "EXAFS", "all"))]
            cells += [con(c(f"{p}_rdf_paths", "rdf_paths", "EXAFS", "tenth")) if d is None else None]
            t[f"{p}|{label}"] = cells
    TABLES["vs_rdf"] = t
    put("vs_rdf_xanes", [x["point"] for v in t.values() for x in v[:2]])
    put("vs_rdf_exafs_all", [v[2]["point"] for v in t.values()])
    put("vs_rdf_exafs_tenth", [v[3]["point"] for v in t.values() if v[3] is not None])
    put("vs_rdf_exafs_tenth_max", max(-v[3]["point"] for v in t.values() if v[3] is not None))  # largest decrease
    # where in the spectrum (Fig. 4c,d; Supplementary Note 5)
    split = {}
    for p in POTS:
        w = window_contrast(f"{p}_rdf", f"{p}_rdf_untrained42", "XANES")
        split[p] = ([v for e, v in w.items() if e < 20], [v for e, v in w.items() if e >= 20])
    below, above = split["sevennet"]
    put("pre_edge_sevennet", holds(max(below) < 0 and min(below) < min(above), below=below, above=above))
    put("pre_windows_sevennet", [100 * min(map(abs, below)), 100 * max(map(abs, below)), 100 * min(above),
                                 100 * max(above)])
    ub, ua = split["uma"]
    put("pre_edge_uma", holds(max(ub) < 0 and min(ub) < min(ua), below=ub, above=ua))
    put("pre_windows_uma_below", ub)
    put("pre_windows_uma_above", ua)
    put("pre_windows_mace_above", split["mace"][1])
    fe = window_contrast("sevennet", "sevennet_untrained42", "EXAFS")
    put("pre_exafs_features_2_7", holds(all(fe[b] < 0 for b in range(2, 7)), windows=fe))
    rd = window_contrast("sevennet_rdf_paths", "sevennet_rdf_paths_untrained42", "EXAFS")
    put("untrained_better_every_k", holds(all(rd[b] > 0 for b in range(1, 12)), windows=rd))


# ------------------------------------------------------------------------------- self-consistent labels (421 sites)
SCF_SHARDS = ("20261029T050405Z/feff_mp_exafs_scf21_s000_205", "20261029T060205Z/feff_mp_exafs_scf21_s205_300",
              "20261029T015018Z/feff_mp_exafs_scf21_s300_395", "20261029T015026Z/feff_mp_exafs_scf21_s395_422",
              "20261029T050731Z/feff_mp_exafs_scf21_s422_480")
SCF_DE = np.round(-25 + 0.05 * np.arange(1001), 10)


def scf_align(y_reg, y_scf, k, lo=3.0, hi=11.5, shift=0.2625):
    """Per site, the energy shift dE in -25..25 eV minimizing the squared difference on 3 <= k <= 11.5 between the
    original label moved by dE and the self-consistent one; the self-consistent label put on the original reference."""
    fit = (k >= lo - 1e-9) & (k <= hi + 1e-9)
    kf = k[fit]
    kq = np.sqrt(kf[None, :] ** 2 - shift * SCF_DE[:, None])
    order = np.lexsort((SCF_DE, np.abs(SCF_DE)))
    aligned = np.empty((len(y_reg), fit.sum()))
    for i, (yr, ys) in enumerate(zip(y_reg, y_scf)):
        loss = ((kf ** 2 * np.interp(kq.ravel(), k, yr / k ** 2).reshape(kq.shape) - ys[fit]) ** 2).sum(1)
        best = order[np.flatnonzero(loss[order] == loss.min())[0]]
        aligned[i] = kf ** 2 * np.interp(np.sqrt(kf ** 2 + shift * SCF_DE[best]), k, ys / k ** 2)
    return aligned, fit


def self_consistent():
    """The ratio of two models' errors with the self-consistent labels over that with the original ones; 10,000
    resamples of the sites (multinomial, seed 20261028)."""
    root = AN / "self_consistent"
    roster = json.loads((root / "20261028T204330Z/scf_roster_a21/roster.json").read_text())["roster"]
    names = [r["name"] for r in roster]
    scf, usable = {}, {}
    for shard in SCF_SHARDS:
        with np.load(root / shard / "labels.npz", allow_pickle=False) as d:
            scf.update(zip(d["name"].astype(str), np.asarray(d["k2chi_scf"], np.float64)))
        usable.update({o["name"]: bool(o["scf"]["usable"]) for o in json.loads((root / shard / "outcomes.json").read_text())})
    if set(scf) != set(names):
        raise ValueError(f"self-consistent shards hold {len(scf)} sites, the roster {len(names)}")
    keep = [n for n in names if usable[n]]
    metal = {r["name"]: r.get("metal", r["name"]) for r in roster}
    per_metal_ = {m: sum(1 for n in names if S.test_metals()[np.flatnonzero(S.test_sites() == n)[0]] == m) for m in METALS}
    put("scf_counts", [len(names), len(keep)])
    put("scf_kept", len(keep))
    put("scf_per_metal", sorted(set(per_metal_.values())))
    put("scf_materials", holds(len(set(mpid_of(names))) == len(names)))
    k = S.k_grid()
    y_reg = D.exafs_labels(S.SOURCE, keep)
    target_scf, fit = scf_align(y_reg, np.stack([scf[n] for n in keep]), k)
    labelled = {"reg": y_reg[:, fit], "scf": target_scf}
    row = {n: i for i, n in enumerate(S.test_sites())}
    idx = [row[n] for n in keep]
    weights = np.random.default_rng(20261028).multinomial(len(keep), np.full(len(keep), 1 / len(keep)),
                                                          size=RESAMPLES).astype(np.float64)

    def pooled(model, label):
        r = S.error(labelled[label], S.prediction(model, "EXAFS")[idx][:, fit])
        return r.mean(), (weights @ r) / weights.sum(1)

    def reading(x, y):
        d = {}
        for label in labelled:
            (px, bx), (py, by) = pooled(x, label), pooled(y, label)
            d[label] = (px / py - 1, bx / by - 1)
        delta = (1 + d["scf"][0]) / (1 + d["reg"][0]) - 1
        boot = (1 + d["scf"][1]) / (1 + d["reg"][1]) - 1
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return float(d["reg"][0]), float(d["scf"][0]), {"point": float(delta), "low": float(lo), "high": float(hi)}

    readings = {p: reading(f"{p}_rdf_paths", "scratch") for p in POTS}
    put("scf_leads", [readings["sevennet"][0], readings["sevennet"][1]])
    put("scf_delta", readings["sevennet"][2])
    put("scf_delta_others", [readings[p][2]["point"] for p in ("mace", "uma")])
    put("scf_direction", holds(all(r[0] < 0 and r[1] < 0 for r in readings.values()),
                               **{p: r[:2] for p, r in readings.items()}))


# ---------------------------------------------------------------------- test sites outside materials of other metals
def overlap():
    u = unseen_mask()
    put("unseen_exafs", con(c("sevennet_rdf_paths", "scratch", "EXAFS", mask=u)))
    put("unseen_xanes", con(c("sevennet_rdf", "scratch", "XANES", mask=u)))
    put("all_leads", [d_point("sevennet_rdf_paths", "scratch", "EXAFS"), d_point("sevennet_rdf", "scratch", "XANES")])
    put("lead_sevennet_exafs", d_point("sevennet_rdf_paths", "scratch", "EXAFS"))
    put("unseen_others", [c(f"{p}_rdf_paths", "scratch", "EXAFS", mask=u).point for p in ("mace", "uma")]
        + [c(f"{p}_rdf", "scratch", "XANES", mask=u).point for p in ("mace", "uma")])
    moves = {f"{p}_{r}": c(ours(p, r), "scratch", r, "tenth", u).point - c(ours(p, r), "scratch", r, "tenth").point
             for p in POTS for r in ("XANES", "EXAFS")}
    put("unseen_tenth_moves", holds(max(abs(v) for v in moves.values()) <= 0.02, moves=moves))
    put("unseen_paths", [c(f"{p}_rdf_paths", f"{p}_rdf", "EXAFS", mask=u).point for p in POTS])


# --------------------------------------------------------------------------------------- the scattering paths (SI 2)
def path_breakdown():
    """FEFF's per-path breakdown: each path's share of its site's signal (inner product with the total over the label
    grid, divided by the total's squared norm), pooled over the randomly drawn sites as sums relative to the summed
    multiple-scattering share."""
    shares, counts = {}, {}
    for part in ("test", "val"):
        root = AN / "path_breakdown" / part
        why = {r["name"]: r["why"] for r in csv.DictReader((root / "sample.csv").open())}
        acc: dict = {}
        for r in csv.DictReader((root / "paths.csv").open()):
            if "random" not in why[r["name"]]:
                continue
            a = acc.setdefault(r["name"], {"all": 0.0, "ms": 0.0, "kept": 0.0})
            s, nleg, angle = float(r["share"]), int(r["nleg"]), float(r["angle"])
            a["all"] += s
            if r["class"] == "single":
                continue
            a["ms"] += s
            if (nleg == 3 or (nleg == 4 and not np.isnan(angle))) and float(r["reff"]) <= 8.5:
                a["kept"] += s
        tot = {k: sum(v[k] for v in acc.values()) for k in ("all", "ms", "kept")}
        shares[part] = {"ms_of_signal": tot["ms"] / tot["all"], "kept_of_ms": tot["kept"] / tot["ms"]}
        counts[part] = {"sites": len(why), "random": sum("random" in w for w in why.values()),
                        "materials": len(set(mpid_of(list(why))))}
    put("breakdown_counts", [counts["test"]["sites"], counts["val"]["random"], counts["test"]["random"]])
    put("breakdown_ms_share", [shares["val"]["ms_of_signal"], shares["test"]["ms_of_signal"]])
    put("breakdown_kept_share", [shares["val"]["kept_of_ms"], shares["test"]["kept_of_ms"]])
    out = ~np.isin(S.test_materials(), sorted(set(mpid_of(list(csv.DictReader(
        (AN / "path_breakdown" / "test" / "sample.csv").open()))[i]["name"] for i in range(counts["test"]["sites"])))))
    put("outside_breakdown", [int(out.sum()), counts["test"]["materials"]])
    put("outside_breakdown_lead", con(c("sevennet_rdf_paths", "scratch", "EXAFS", mask=out)))
    put("outside_breakdown_paths", c("sevennet_rdf_paths", "sevennet_rdf", "EXAFS", mask=out).point)
    put("swapped_paths", d_point("pathforms_rdf_paths", "pathforms_rdf_paths_swapped", "EXAFS"))
    gain = d_point("pathforms_rdf_paths", "pathforms_rdf", "EXAFS")
    single_gain = d_point("pathforms_rdf_single", "pathforms_rdf", "EXAFS")
    put("single_half", holds(gain < 0 and single_gain < 0 and 0.35 <= single_gain / gain <= 0.65,
                             single=single_gain, paths=gain))
    forms = {k: con(c(f"pathforms_rdf_{k}", "pathforms_rdf_setting1", "XANES")) for k in ("ms85", "ms6", "ss6")}
    TABLES["xanes_forms"] = forms
    put("xanes_forms_range", [v["point"] for v in forms.values()])
    put("xanes_forms_include_zero", holds(all(v["low"] < 0 < v["high"] for v in forms.values()), **forms))


# ------------------------------------------------------------------------------------- FEFF against VASP, Ti and Cu
def vasp_crossfit():
    root = AN / "vasp_crossfit/20261030T131040Z/train_a26/s"
    with np.load(root / "sites.npz", allow_pickle=False) as d:
        names, metal, mpid, fold = (d[k].astype(str) if d[k].dtype.kind == "U" else d[k] for k in ("name", "metal", "mpid", "fold"))
    y = {L: D.xanes_labels(S.OMNIXAS, names, L) for L in ("FEFF", "VASP")}  # from the fetched OmniXAS record
    put("vasp_sites", len(names))
    put("vasp_counts", [int((metal == "Ti").sum()), int((metal == "Cu").sum()), len(np.unique(mpid))])

    def error(model, label):
        p = np.empty_like(y[label])
        for k in range(5):
            here = names[fold == k]
            files = [root / f"fold{k}/predictions/{model}_{label}_c0_seed{s}_test.npz" for s in SEEDS]
            p[fold == k] = mean_prediction(files, here)
        return S.error(y[label], p)

    res = Resampler(mpid)
    out = {}
    for label in ("FEFF", "VASP"):
        e = error("B_D", label)
        out[label] = [res.compare(e, error(u, label), mpid).point for u in ("B0_D", "B0_D_s43", "B0_D_s44")]
    put("vasp_feff_gain", out["FEFF"])
    put("vasp_vasp_gain", out["VASP"])
    put("vasp_gap_points", [100 * (abs(v) - abs(f)) for v, f in zip(out["VASP"], out["FEFF"])])


# -------------------------------------------------------------------------------- XANES on its own 141 points (SI 2)
def settings():
    root = AN / "settings"
    names = S.test_sites()
    a_n = mean_prediction([root / "20261025T074051Z/train_a20_graph/predictions/A_n_XANES_c2_seed42_test.npz",
                           root / "20261025T124440Z/train_a20_graph/predictions/A_n_XANES_c2_seed123_test.npz",
                           root / "20261025T124440Z/train_a20_graph/predictions/A_n_XANES_c2_seed2026_test.npz"], names)
    put("native_grid_xanes", con(c(S.error(S.labels("XANES"), a_n), "scratch", "XANES")))


# ------------------------------------------------------------------------- weight updating (Table S4, VASP XANES)
FT_CELLS = {("SevenNet-Omni", "a tenth"): "xanes_sevennet_f10", ("SevenNet-Omni", "all"): "xanes_sevennet_f100",
            ("MACE-MP-0", "a tenth"): "xanes_mace_f10", ("MACE-MP-0", "all"): "xanes_mace_f100"}
FT_ROUTES = {"full": "whole potential", "l2sp": "L2-SP", "last": "last block", "lora": "LoRA"}


def finetuning():
    """Rebuilt from the saved aggregate (full_study_aggregate/<cell>/contrasts.csv): the change of mean test error of
    each weight-updating route against frozen features, equal-weighted over Ti and Cu, materials resampled; the training
    sites are the frozen readout's Ti and Cu training rows."""
    root = AN / "finetuning"
    agg = root / "20261020T013623Z/full_study_aggregate"
    rows = {}
    for (pot, size), cell in FT_CELLS.items():
        got = {}
        with (agg / cell / "contrasts.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                route = r["contrast"].removesuffix("_vs_frozen")
                if (r["split"], r["balance"], r["scope"]) == ("test", "material", "equal_element") and route in FT_ROUTES:
                    g, lo, hi = float(r["gain_percent"]), float(r["ci_low"]), float(r["ci_high"])
                    got[route] = (-g, -hi, -lo)  # percent change of error, negative = updating lowers the error
        sites = 0
        with (agg / cell / "provenance.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                if r["arm"] == "frozen" and r["seed"] == "42":
                    stamp = r["run"].split("-")[0]
                    result = [p for p in (root / stamp).glob(f"*/{r['job']}/result.json")]
                    if len(result) != 1:
                        raise FileNotFoundError(f"{cell}: result.json of {r['job']} in {stamp}: {result}")
                    sites += json.loads(result[0].read_text())["train_rows"]
        best = min(got, key=lambda k: got[k][0])
        rows[f"{pot}|{size}"] = {"sites": sites, "full": got["full"], "l2sp": got["l2sp"], "best": FT_ROUTES[best],
                                 "best_value": got[best]}
    TABLES["finetune"] = rows
    put("finetune_largest", max(-r["best_value"][0] for r in rows.values()))


# ------------------------------------------------- 18 shells and one MLP for all metals (geometric mean over metals)
def crystal_readings(folder, region, pairs, seeds=SEEDS, subset=None, seed=20261017):
    """The study's estimator for these runs: per metal the mean site error of the seed-mean prediction; D is the
    geometric mean over the eight metals of the per-metal ratios minus 1; 10,000 resamples draw the test materials with
    replacement (seed 20261017) and weight every metal's sites by their material's count."""
    metals = sorted(METALS)
    per, mats = {}, {}
    for m in metals:
        with np.load(folder / f"{m}_{region}_{pairs[0][0]}_seed{seeds[0]}.npz", allow_pickle=False) as d:
            names = d["name"].astype(str)
        keep = np.ones(len(names), bool) if subset is None else subset(names)
        y = (D.exafs_labels(S.SOURCE, names) if region == "EXAFS" else D.xanes_labels(S.OMNIXAS, names))[keep]
        for model in {a for pair in pairs for a in pair}:
            p = mean_prediction([folder / f"{m}_{region}_{model}_seed{s}.npz" for s in seeds], names)[keep]
            per[m, model] = S.error(y, p)
        mats[m] = mpid_of(names[keep])
    materials = sorted({p for m in metals for p in mats[m]})
    index = {p: i for i, p in enumerate(materials)}
    material_of = {m: np.asarray([index[p] for p in mats[m]]) for m in metals}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(materials), size=(RESAMPLES, len(materials)))
    weight = np.stack([np.bincount(row, minlength=len(materials)) for row in draws]).astype(np.float64)

    def pooled(m, model):
        s = np.bincount(material_of[m], weights=per[m, model], minlength=len(materials))
        n = np.bincount(material_of[m], minlength=len(materials))
        ws, wn = weight @ s, weight @ n
        return per[m, model].mean(), np.where(wn > 0, ws / np.maximum(wn, 1), np.nan)

    out = {"sites": sum(len(material_of[m]) for m in metals), "materials": len(materials)}
    for a, b in pairs:
        logs, boots, metal_d = [], [], {}
        for m in metals:
            (pa, ba), (pb, bb) = pooled(m, a), pooled(m, b)
            logs.append(np.log(pa / pb)); boots.append(np.log(ba / bb))
            r = ba / bb - 1
            lo, hi = np.percentile(r[np.isfinite(r)], [2.5, 97.5])
            metal_d[m] = {"point": float(pa / pb - 1), "low": float(lo), "high": float(hi)}
        boot = np.mean(boots, axis=0)
        lo, hi = np.expm1(np.quantile(boot, [0.025, 0.975]))
        out[a, b] = {"point": float(np.expm1(np.mean(logs))), "low": float(lo), "high": float(hi), "per_metal": metal_d,
                     "means": [float(np.concatenate([per[m, x] for m in metals]).mean()) for x in (a, b)]}
    return out


def shells_and_one_mlp():
    shells = crystal_readings(AN / "eighteen_shells/20261023T135420Z/crystal_recipe_frozen/predictions", "EXAFS", [("P9f", "P9")])
    r = shells["P9f", "P9"]
    put("shells_means", r["means"])
    put("shells_contrast", {k: r[k] for k in ("point", "low", "high")})
    put("shells_sites", shells["sites"])
    put("shells_no_better", holds(r["point"] >= 0, contrast={k: r[k] for k in ("point", "low", "high")}))
    s = S.sites()
    seen = set(s["mpid"][np.isin(s["split"], ["train", "val"])])
    never = lambda names: ~np.isin(mpid_of(names), sorted(seen))  # noqa: E731
    one = AN / "one_mlp_all_metals"
    ex = crystal_readings(one / "20261023T174950Z/exafs_joint_readout/predictions", "EXAFS",
                          [("P9fJ", "P9f"), ("P9J", "P9")], subset=never)
    xa = crystal_readings(one / "20261024T075217Z/exafs_joint_readout_xanes/predictions", "XANES",
                          [("P9fJ", "P9f"), ("P9J", "P9")], subset=never)
    put("one_mlp_sites", ex["sites"])
    put("one_mlp_xanes", {k: xa["P9fJ", "P9f"][k] for k in ("point", "low", "high")})
    put("one_mlp_exafs", {k: ex["P9fJ", "P9f"][k] for k in ("point", "low", "high")})
    put("one_mlp_xanes_four", {k: xa["P9J", "P9"][k] for k in ("point", "low", "high")})
    put("one_mlp_exafs_four", {k: ex["P9J", "P9"][k] for k in ("point", "low", "high")})
    put("one_mlp_points", [xa["P9fJ", "P9f"]["point"], ex["P9fJ", "P9f"]["point"]])
    pm = ex["P9fJ", "P9f"]["per_metal"]
    put("one_mlp_metals_gain", sum(v["point"] < 0 for v in pm.values()))
    put("one_mlp_cu", pm["Cu"]["point"])


# ------------------------------------------------------------------------------------------- measured standards
MEASURED = AN / "measured"
PATHS_MEASURED = AN / "measured_paths"
ELEMENTS5 = ("Ti", "Fe", "Co", "Ni", "Cu")
MEASURED_SEED = 20261023


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def measured_contrasts(rows, pairs):
    """The study's estimator for the standards: the mean error over each element's standards, then over elements;
    10,000 resamples draw each element's clusters of related standards with replacement (seed 20261023, one generator
    per population, elements in the order Ti, Fe, Co, Ni, Cu)."""
    groups = {el: [r for r in rows if r["element"] == el] for el in ELEMENTS5}
    avail = [el for el in ELEMENTS5 if groups[el]]
    rng = np.random.default_rng(MEASURED_SEED)
    draws = {}
    for el in avail:
        keys = sorted({r["cluster"] for r in groups[el]})
        draws[el] = (keys, rng.integers(0, len(keys), size=(RESAMPLES, len(keys))))

    def point(col):
        return float(np.mean([np.mean([float(r[col]) for r in groups[el]]) for el in avail]))

    def boot(col):
        out = []
        for el in avail:
            keys, d = draws[el]
            sums = np.array([sum(float(r[col]) for r in groups[el] if r["cluster"] == c_) for c_ in keys])
            counts = np.array([sum(r["cluster"] == c_ for r in groups[el]) for c_ in keys], np.float64)
            out.append(sums[d].sum(1) / counts[d].sum(1))
        return np.mean(out, axis=0)

    res = {}
    for a, b in pairs:
        ratio = boot(f"{a}_R") / boot(f"{b}_R") - 1
        lo, hi = np.quantile(ratio, [0.025, 0.975])
        res[a, b] = {"point": point(f"{a}_R") / point(f"{b}_R") - 1, "low": float(lo), "high": float(hi)}
    return res


def has_oxygen(formula):
    return "O" in re.findall(r"[A-Z][a-z]?", formula)


def measured():
    keep = ("absent", "released_test")
    xanes = [r for r in read_csv(MEASURED / "20261101T203327Z/measured_xanes_score_v6/standards.csv")
             if r["population"] == "matched" and r["group"] in keep]
    exafs = [r for r in read_csv(PATHS_MEASURED / "measured_exafs_score_paths/standards.csv")
             if r["eligible"] == "True" and r["group"] in keep]
    if {r["name"] for r in xanes} != {r["name"] for r in exafs}:
        raise ValueError("the XANES and EXAFS standards differ")
    n = len(xanes)
    put("n_standards", n)
    x = measured_contrasts(xanes, [("B_D", "M"), ("B0_D", "M"), ("B_D", "B0_D")])
    put("measured_xanes", x["B_D", "M"]["point"])
    put("measured_xanes_wins", [sum(float(r["B_D_R"]) < float(r["M_R"]) for r in xanes), n])
    put("measured_untrained", holds(x["B_D", "B0_D"]["low"] < 0 < x["B_D", "B0_D"]["high"]
                                    and x["B0_D", "M"]["high"] < 0,
                                    untrained_vs_measured=x["B0_D", "M"], pretrained_vs_untrained=x["B_D", "B0_D"]))
    e = measured_contrasts(exafs, [("F", "M"), ("B_r_pm", "M"), ("B_D_K_pm", "M"), ("D_K_pm", "M")])
    put("measured_feff", e["F", "M"]["point"])
    three = {k: e[k, "M"] for k in ("B_r_pm", "B_D_K_pm", "D_K_pm")}
    put("measured_exafs_unresolved", holds(all(v["low"] < 0 < v["high"] for v in three.values()), **three))
    formula = {k: v["formula"] for k, v in json.loads((MEASURED / "20261023T145725Z/standards_exafs_feff/membership.json").read_text()).items()}
    oxy = {r["name"]: has_oxygen(formula[r["name"]]) for r in exafs}
    put("standards_oxygen", [sum(not v for v in oxy.values()), n, sum(oxy.values())])
    put("measured_vs_feff_oxygen", [measured_contrasts([r for r in exafs if oxy[r["name"]] == o], [("B_D_K_pm", "F")])
                                    ["B_D_K_pm", "F"]["point"] for o in (True, False)])
    index, _, offsets, z, _ = D._exafs(str(S.SOURCE))
    s = S.sites()
    train = s["name"][s["split"] == "train"]
    has_o = np.logical_or.reduceat(z == 8, offsets[:-1])
    put("training_oxygen", holds(bool(has_o[[index[t] for t in train]].all()), training_sites=len(train)))
    # the model against FEFF of the kept standards' own structures (each absorbing site, named <standard>|<site>) and
    # on the five metals' test sites (Fig. 5b), both means over sites
    kept = {r["name"] for r in exafs}
    with np.load(MEASURED / "20261023T145725Z/standards_exafs_feff/feff.npz", allow_pickle=False) as d:
        on = np.array(["|".join(n.split("|")[:2]) in kept for n in d["name"].astype(str)])
        sites, y = d["name"].astype(str)[on], np.asarray(d["k2chi"], np.float64)[on]
    p = mean_prediction([PATHS_MEASURED / "predict_standards_paths/B_D_K" / f"predictions_standards_seed{s_}.npz"
                         for s_ in SEEDS], sites)
    five = np.isin(S.test_metals(), ELEMENTS5)
    put("standards_vs_test", [float(S.error(y, p).mean()), float(S.site_error("sevennet_rdf_paths", "EXAFS")[five].mean())])
    order = sorted(xanes, key=lambda r: (METALS.index(r["element"]), r["compound"].lower()))
    by = {r["name"]: r for r in exafs}
    TABLES["standards"] = [{"element": r["element"], "compound": r["compound"], "mp_id": by[r["name"]]["mp_id"],
                            "in_test": r["group"] == "released_test",
                            "values": [float(r["B_D_R"]), float(r["M_R"]), float(by[r["name"]]["B_D_K_pm_R"]),
                                       float(by[r["name"]]["F_R"]), float(by[r["name"]]["M_R"])]} for r in order]


# ------------------------------------------------------------------------------- worst tenth by chemistry (Table S9)
BINS = (("0", 0, 0), ("1--5", 1, 5), ("6--20", 6, 20), ("21--100", 21, 100), ("more than 100", 101, None))


def worst_sites():
    """Familiarity (training materials with the same element set) from the saved worst_sites table; the worst tenth
    recomputed: the tenth of test sites (686) with the largest error of our model in each region."""
    rows = read_csv(AN / "worst_sites/20261121T220137Z/worst_sites/sites.csv")
    count = {r["name"]: int(r["training_materials_same_elements"]) for r in rows if r["region"] == "EXAFS"}
    names = S.test_sites()
    fam = np.asarray([count[n] for n in names])
    worst = {}
    for region in ("EXAFS", "XANES"):
        e = S.site_error(ours("sevennet", region), region)
        w = np.zeros(len(e), bool)
        w[np.argsort(e)[::-1][:int(np.ceil(0.1 * len(e)))]] = True
        worst[region] = w
    table = {}
    for label, lo, hi in BINS + (("All", 0, None),):
        sel = (fam >= lo) & ((fam <= hi) if hi is not None else True)
        table[label] = [int(sel.sum()), float(worst["EXAFS"][sel].mean()), float(worst["XANES"][sel].mean())]
    TABLES["worst"] = table
    put("worst_unfamiliar_sites", table["0"][0])
    put("worst_unfamiliar", [table["0"][1], table["0"][2]])
    put("worst_familiar", [table["more than 100"][1], table["more than 100"][2]])
    put("worst_familiar_sites", table["more than 100"][0])
    put("worst_main", [table["0"][1], table["more than 100"][1]])


# --------------------------------------------------------------------------------- the sites of Fig. 2a-d (rule)
def fig2_sites():
    """The rule of Fig. 2: per percentile 10, 50, 90, the sites within 5 percentile points in both regions, ranked by
    how close their error ratios (from scratch over ours) are to the median ratios, one metal per column."""
    from scipy.stats import rankdata
    names, met = S.test_sites(), S.test_metals()
    pr = {r: rankdata(S.site_error(ours("sevennet", r), r)) / len(names) * 100 for r in ("XANES", "EXAFS")}
    lr = {r: np.log(S.site_error("scratch", r) / S.site_error(ours("sevennet", r), r)) for r in ("XANES", "EXAFS")}
    score = sum(np.abs(lr[r] - np.median(lr[r])) for r in lr)
    out, used = [], set()
    for q in (10, 50, 90):
        ok = np.where((np.abs(pr["XANES"] - q) < 5) & (np.abs(pr["EXAFS"] - q) < 5))[0]
        for i in ok[np.argsort(score[ok])]:
            if met[i] not in used:
                used.add(met[i])
                out.append(int(i))
                break
    put("fig2_metals", " ".join(str(met[i]) for i in out))
    with (AN / "path_breakdown" / "test" / "sample.csv").open() as f:
        sample = {r["name"] for r in csv.DictReader(f)}
    put("fig2_in_breakdown", sum(names[i] in sample for i in out))
    z, _ = S.cluster(names[out[2]])
    from ase.data import chemical_symbols
    put("fig2_third_elements", " ".join(sorted({chemical_symbols[int(a)] for a in z} - {"O"})))


# ------------------------------------------------------------------------------------- refinement of hematite (Fig. 5)
S_GRID_FE_XANES = tuple(round(1 + j / 1000, 3) for j in range(-40, 41, 5))
T_FE_XANES = (0.960, 0.970, 0.980, 0.990, 1.000, 1.010, 1.020, 1.030, 1.040)
S_EXAFS = (0.960, 0.970, 0.985, 1.000, 1.015, 1.030, 1.040)
T_EXAFS = (0.960, 0.970, 0.984, 1.000, 1.016, 1.030, 1.040)
INNER = np.arange(12, 129)
SHIFTS = np.round(-3.0 + 0.05 * np.arange(121), 4)


def eps1(y, p):
    return float(np.sum((y - p) ** 2) / np.sum(y ** 2))


def at(grid, x):
    j = int(np.argmin(np.abs(grid - x)))
    if abs(grid[j] - x) > 1e-9:
        raise ValueError(f"{x} is not on the grid")
    return j


def recover(grid, model, target):
    """Grid minimum of the error (ties: nearest 1, then smaller), refined by the parabola through its neighbours."""
    r = np.array([eps1(target, m) for m in model])
    ties = np.flatnonzero(r == r.min())
    i = int(min(ties, key=lambda j: (abs(grid[j] - 1), grid[j])))
    x = float(grid[i])
    if 0 < i < len(grid) - 1:
        y0, y1, y2 = r[i - 1], r[i], r[i + 1]
        den = y0 - 2 * y1 + y2
        if den > 0 and abs(0.5 * (y0 - y2) / den) <= 0.5:
            x = float(grid[i] + 0.5 * (grid[i + 1] - grid[i]) * (y0 - y2) / den)
    return x


def recover_shift(grid, model, target):
    """Joint grid minimum over structure and an energy shift of -3..3 eV on the inner XANES points."""
    f = target[INNER]
    norm = float(np.sum(f ** 2))
    r = []
    for dE in SHIFTS:
        p = INNER - dE / 0.25
        i0 = np.clip(np.floor(p).astype(int), 0, model.shape[1] - 2)
        frac = p - i0
        r.append(np.sum((f - ((1 - frac) * model[:, i0] + frac * model[:, i0 + 1])) ** 2, axis=1) / norm)
    r = np.array(r)
    js, iz = np.nonzero(r == r.min())
    j, i = min(zip(js, iz), key=lambda c_: (abs(SHIFTS[c_[0]]), SHIFTS[c_[0]], abs(grid[c_[1]] - 1), grid[c_[1]]))
    return float(grid[i])


def refinement():
    """XANES: the worked example's predictions and FEFF targets (features with the RDF). EXAFS: the path model's
    predictions (features with the RDF and the paths) and the FEFF targets of the refinement with paths, the bond
    targets those with each trio of O neighbours at one distance."""
    run = AN / "refinement/20261122T045903Z/worked_example"
    a = np.load(run / "arrays.npz", allow_pickle=False)
    b = np.load(AN / "refinement_paths/arrays.npz", allow_pickle=False)
    rows = {}
    for coord, label, xanes_x, exafs_x in (("s", "Lattice", S_GRID_FE_XANES, S_EXAFS), ("t", "Bonds", T_FE_XANES, T_EXAFS)):
        grids = {"xanes": a[f"Fe_{coord}_grid"], "exafs": b[f"Fe_{coord}_grid"]}
        models = {"xanes": a[f"Fe_{coord}_xanes_model"], "exafs": b[f"Fe_{coord}_exafs_model_B_D_K_pm"]}
        targets = {"xanes": {x: a[f"Fe_{coord}_xanes_target{x:.3f}"] for x in xanes_x},
                   "exafs": {x: b[f"Fe_{coord}_exafs_target{x:.3f}"] for x in exafs_x}}
        errors, slope_xy, forward, rising = {}, None, {}, {}
        for signal in ("xanes_shift", "xanes", "exafs"):
            region = "exafs" if signal == "exafs" else "xanes"
            grid, model = grids[region], models[region]
            hats = {x: (recover_shift(grid, model, f) if signal == "xanes_shift" else recover(grid, model, f))
                    for x, f in targets[region].items()}
            errors[signal] = float(np.median([abs(100 * (h - x)) for x, h in hats.items() if abs(x - 1) > 1e-9]))
            rising[signal] = bool(np.all(np.diff([hats[x] for x in sorted(hats)]) > 0))
            if signal == "xanes_shift":
                slope_xy = float(np.polyfit(list(hats), list(hats.values()), 1)[0])
        for region in ("xanes", "exafs"):
            grid, model, f1 = grids[region], models[region], targets[region][1.0]
            cos, size = [], []
            for x, f in targets[region].items():
                if abs(x - 1) < 1e-9:
                    continue
                dm, df = model[at(grid, x)] - model[at(grid, 1.0)], f - f1
                cos.append(float(dm @ df / np.linalg.norm(dm) / np.linalg.norm(df)))
                size.append(float(np.linalg.norm(dm) / np.linalg.norm(df)))
            forward[region] = (float(np.median(cos)), float(np.median(size)))
        rows[label] = {"errors": [errors["xanes_shift"], errors["xanes"], errors["exafs"]],
                       "forward": [*forward["xanes"], *forward["exafs"]], "slope_shift": slope_xy, "rising": rising}
    TABLES["refinement"] = rows
    lat, bon = rows["Lattice"], rows["Bonds"]
    put("refinement_size_ratios", [lat["forward"][1], bon["forward"][1], lat["forward"][3], bon["forward"][3]])
    put("refinement_recovered", holds(max(bon["errors"][0], bon["errors"][2], lat["errors"][2]) < 0.3
                                      and bon["rising"]["xanes_shift"] and bon["rising"]["exafs"]
                                      and lat["rising"]["exafs"],
                                      bonds_xanes=bon["errors"][0], bonds_exafs=bon["errors"][2],
                                      lattice_exafs=lat["errors"][2], rising_bonds=bon["rising"],
                                      rising_lattice=lat["rising"]))
    put("refinement_lattice_xanes_short", holds(lat["slope_shift"] < 1 and lat["errors"][0] > 1,
                                                median=lat["errors"][0], slope=lat["slope_shift"]))
    summary = json.loads((run / "summary.json").read_text())
    put("refinement_cost", [summary["cost"]["model_seconds_per_structure_one_core"],
                            summary["cost"]["feff_xanes_core_hours_median"],
                            float(np.median([o["seconds"] for o in summary["feff_exafs_outcomes"].values()]))])
    trio = json.loads((AN / "refinement/20261122T224241Z/hematite_bond_symmetric/summary.json").read_text())
    shell = np.sort(trio["targets"]["exafs_Fe_t1.000"]["first_shell_before"])
    put("refinement_cell", [float(shell[:3].mean()), float(shell[3:].mean())])
    put("refinement_trio_spread", float(max(np.ptp(shell[:3]), np.ptp(shell[3:]))))
    refit = json.loads((MEASURED / "20261101T200641Z/train_v6_xanes_B_D/summary.json").read_text())
    put("refinement_refit_correlation", min(v["per_site_R_correlation"] for v in refit["refit_checks"].values()))


def main():
    BUILD.mkdir(exist_ok=True)
    for step in (sites_and_splits, summary_table, main_comparisons, single_models, exafs_resolution, damping,
                 pretraining, self_consistent, overlap, path_breakdown, vasp_crossfit, settings, finetuning,
                 shells_and_one_mlp, measured, worst_sites, fig2_sites, refinement):
        step()
        print(f"{step.__name__}: done", flush=True)
    tables = {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in TABLES.items()}
    (BUILD / "numbers.json").write_text(json.dumps({**dict(sorted(OUT.items())), "tables": tables}, indent=1,
                                                   default=float) + "\n")


if __name__ == "__main__":
    main()
