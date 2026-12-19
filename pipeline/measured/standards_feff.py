#!/usr/bin/env python3
"""FEFF10 EXAFS of the measured standards' structures, and each standard's relation to the training data.

    XASPECTOR_FEFF=<FEFF10 build> python pipeline/measured/standards_feff.py [--measured data/measured] \
        [--out data/measured/standards_feff] [--workers 8]

Every absorbing site of every standard (prepare.py's structures_<El>.json) is computed exactly as the EXAFS labels are
(pipeline/exafs_labels.py: MPEXAFSSet, 10 angstrom cluster, no SCF, S0^2 of AI-EXAFS, K edge; the same FEFF10 known
answer first), keeping feff.inp, chi.dat and xmu.dat (the reduction's known answer reads them).

Membership: each standard's Materials Project id, and every catalog material of the same reduced formula that pymatgen's
StructureMatcher (default tolerances) matches, are looked up in the released OmniXAS FEFF splits (any metal). Group:
train_or_val if any of them is in a training or validation split, released_test if only in test, absent otherwise. The
paper's primary comparison uses the absent and released_test standards. Standards of one element that match each other,
directly or through others, form one cluster; the scoring resamples clusters and never calibrates a standard on its
own cluster.

Outputs (out/): feff.npz (name <El>|<nn>|<site>, element, compound, mp_id, site_index, multiplicity, k, k2chi),
membership.json, sites/<El>/<nn>_<site>/{feff.inp, chi.dat, xmu.dat}, failures.json, known_answer.json, summary.json.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exafs_labels as X  # noqa: E402
from structures import read_catalog  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
ELEMENTS = ("Ti", "Fe", "Co", "Ni", "Cu")


def read_standards(measured: Path, elements=ELEMENTS):
    """[(element, index, compound, mp_id, structure dict, [(site index, multiplicity)])] in file order."""
    out = []
    for el in elements:
        for i, entry in enumerate(json.loads((measured / f"structures_{el}.json").read_text())):
            sites = [(int(s["index"]), int(s["multiplicity"])) for s in entry["absorber_sites"]]
            if not sites or sum(m for _, m in sites) != int(entry["n_absorbers"]):
                raise ValueError(f"{el} {entry['compound']}: multiplicities do not add up")
            out.append((el, i, entry["compound"], entry["mp_id"], entry["structure"], sites))
    return out


def membership(standards, structures_folder: Path):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    catalog_structures, site_map = read_catalog(structures_folder)
    splits = collections.defaultdict(set)
    for r in site_map.values():
        splits[r["mpid"]].add(r["split"])
    elements = lambda d: frozenset(sp["element"] for site in d["sites"] for sp in site["species"])  # noqa: E731
    wanted = {elements(s[4]) for s in standards}
    catalog = {}
    for key, d in sorted(catalog_structures.items()):
        mpid = key.split("/")[-1]
        if mpid not in catalog and elements(d) in wanted:
            catalog[mpid] = Structure.from_dict(d)
    matcher = StructureMatcher()
    out, mine = {}, {}
    for el, i, compound, mp_id, structure_dict, _ in standards:
        structure = Structure.from_dict(structure_dict)
        formula = structure.composition.reduced_formula
        aliases = sorted(m for m, s in catalog.items() if m != mp_id and s.composition.reduced_formula == formula
                         and matcher.fit(structure, s))
        seen = set().union(*(splits[m] for m in [mp_id, *aliases]))
        group = "train_or_val" if seen & {"train", "val"} else "released_test" if seen else "absent"
        key = f"{el}|{i:02d}"
        mine[key] = (el, structure)
        out[key] = {"compound": compound, "mp_id": mp_id, "formula": formula, "splits": sorted(splits[mp_id]),
                    "aliases": {m: sorted(splits[m]) for m in aliases}, "group": group}
    parent = {key: key for key in mine}

    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key
    keys = sorted(mine)
    for x, a in enumerate(keys):
        for b in keys[x + 1:]:
            (ea, sa), (eb, sb) = mine[a], mine[b]
            if ea == eb and sa.composition.reduced_formula == sb.composition.reduced_formula and matcher.fit(sa, sb):
                parent[max(root(a), root(b))] = min(root(a), root(b))
    for key in keys:
        out[key]["cluster"] = root(key)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measured", type=Path, default=DATA / "measured")
    p.add_argument("--structures", type=Path, default=DATA / "structures")
    p.add_argument("--out", type=Path, default=DATA / "measured" / "standards_feff")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    standards = read_standards(args.measured)
    groups = membership(standards, args.structures)
    (args.out / "membership.json").write_text(json.dumps(groups, indent=1) + "\n")
    print(json.dumps({"membership": collections.Counter(g["group"] for g in groups.values())}), flush=True)
    with tempfile.TemporaryDirectory(prefix="xaspector_feff_") as tmp:
        work = Path(tmp)
        bin_dir = X.feff_binaries(work)
        known = X.known_answer(bin_dir, work)
        (args.out / "known_answer.json").write_text(json.dumps(known, indent=2) + "\n")
        if not known["passed"]:
            raise SystemExit(f"FEFF10 known answer failed: {known}")
        jobs, meta = [], []
        for el, i, compound, mp_id, structure, sites in standards:
            for index, multiplicity in sites:
                name = f"{el}|{i:02d}|{index}"
                site = {"ml_ready_id": name, "element": el, "split": "standard", "mpid": mp_id, "site_index": index}
                jobs.append((str(bin_dir), str(work / name.replace("|", "_")), site, structure, "registered",
                             X.MODULE_TIMEOUT, True))
                meta.append((name, el, compound, mp_id, index, multiplicity))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(X.one_site, jobs))
    failures, keep = {}, []
    for (name, el, compound, mp_id, index, multiplicity), row in zip(meta, rows):
        if not row["ok"]:
            failures[name] = {"compound": compound, "error": row["error"]}
            continue
        folder = args.out / "sites" / el / name.split("|", 1)[1].replace("|", "_")
        folder.mkdir(parents=True, exist_ok=True)
        for key, file in (("feff_inp", "feff.inp"), ("chi_dat", "chi.dat"), ("xmu_dat", "xmu.dat")):
            if key in row:
                (folder / file).write_text(row[key])
        keep.append((name, el, compound, mp_id, index, multiplicity, row["k2chi"]))
    np.savez_compressed(args.out / "feff.npz", name=np.asarray([r[0] for r in keep]), element=np.asarray([r[1] for r in keep]),
                        compound=np.asarray([r[2] for r in keep]), mp_id=np.asarray([r[3] for r in keep]),
                        site_index=np.asarray([r[4] for r in keep], int), multiplicity=np.asarray([r[5] for r in keep], int),
                        k=X.K_GRID, k2chi=np.asarray([r[6] for r in keep], np.float32))
    (args.out / "failures.json").write_text(json.dumps(failures, indent=1) + "\n")
    summary = {"standards": len(standards), "sites": len(jobs), "computed": len(keep), "failed": len(failures),
               "membership": dict(collections.Counter(g["group"] for g in groups.values()))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
