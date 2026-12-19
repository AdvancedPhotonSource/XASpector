#!/usr/bin/env python3
"""Read the crystal structure of every OmniXAS FEFF site from the published FEFF inputs.

    python pipeline/structures.py [--omnixas data/omnixas] [--out data/structures]
    python pipeline/structures.py --theory VASP --out data/structures_vasp      (the VASP comparison: Ti and Cu)

The OmniXAS FEFF9 inputs (Materials Cloud, FEFF.tar.bz2, fetched by `pixi run fetch-omnixas --structures`) were written
by pymatgen, whose feff.inp carries the periodic structure as comments: "TITLE abc:", "TITLE angles:", "TITLE sites: N"
and N lines "* <i> <species> <a> <b> <c>" of fractional coordinates. Each material's structure is read from the first
feff.inp of that material in the archive (all of a material's inputs carry the same structure), at the path
FEFF/<metal>/<mpid>/FEFF-XANES/<site>_<absorber>/feff.inp, where <site> is the zero-based pymatgen site index. The
sites read are those of the released FEFF splits (material_id_and_site/<metal>_FEFF_<split>.txt, identifiers
<mpid>_<site>); the absorber's species is checked at its index.

Outputs (out/):
    catalog.jsonl   one structure per (metal, mpid): structure_key "FEFF/<metal>/<mpid>", element, mpid, n_sites,
                    source_member, structure (pymatgen as_dict)
    site_map.csv    one row per site: ml_ready_id (the OmniXAS site name), element, mpid, site_index, absorber, split,
                    structure_key, site_member
The paper mapped all 68,681 released FEFF sites, with no species mismatch. Eight of them cannot be built by AI-EXAFS's
graph code and are left out of every model (pipeline/graph_network.py lists them), which leaves the 68,673 of sites.npz.

--theory VASP: the OmniXAS VASP sites (Ti and Cu, VASP.tar.bz2). Each VASP site has its own POSCAR
(VASP/<metal>/<mpid>/VASP/<site>_<absorber>/POSCAR, the absorber placed first), so each site is its own structure
("VASP/<metal>/<mpid>/<site>_<absorber>") and its site_index is 000.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile

from xaspector.constants import METALS

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
SITE_DIR = re.compile(r"^(?P<index>\d{3})_(?P<absorber>[A-Z][a-z]?)$")
TITLE_SITE = re.compile(r"^\*\s+(\d+)\s+([A-Z][a-z]?)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)")
NOISE = ("__MACOSX", ".DS_Store", ".ipynb_checkpoints")


def is_noise(name):
    return any(p in NOISE or p.startswith("._") for p in PurePosixPath(name).parts)


def title_structure(text):
    """The periodic structure in a pymatgen feff.inp's TITLE block."""
    from pymatgen.core import Lattice, Structure
    abc = angles = expected = None
    species, frac = [], []
    for line in text.splitlines():
        for key in ("abc", "angles"):
            if line.startswith(f"TITLE {key}:"):
                values = tuple(float(v) for v in line.split(":", 1)[1].split())
                if len(values) != 3:
                    raise ValueError(f"Expected three values in {line!r}")
                if key == "abc" and abc is None:
                    abc = values
                if key == "angles" and angles is None:
                    angles = values
        if line.startswith("TITLE sites:"):
            expected = int(line.split(":", 1)[1])
            continue
        if expected is not None and len(species) < expected:
            m = TITLE_SITE.match(line)
            if m:
                species.append(m.group(2))
                frac.append(tuple(float(v) for v in m.group(3, 4, 5)))
                if len(species) == expected:
                    break
    if abc is None or angles is None or expected is None or len(species) != expected:
        raise ValueError(f"Incomplete TITLE block: abc {abc}, angles {angles}, {len(species)} of {expected} sites")
    return Structure(Lattice.from_parameters(*abc, *angles), species, frac, coords_are_cartesian=False)


def released_sites(omnixas: Path, theory="FEFF") -> dict:
    """(metal, mpid, site) -> (OmniXAS site name, split) for every released site of a theory."""
    needed = {}
    for metal in METALS if theory == "FEFF" else ("Ti", "Cu"):
        for split in ("train", "val", "test"):
            for name in (omnixas / "material_id_and_site" / f"{metal}_{theory}_{split}.txt").read_text().split():
                mpid, site = name.rsplit("_", 1)
                key = (metal, mpid, site)
                if key in needed and needed[key][1] != split:
                    raise ValueError(f"{name} ({metal}) is in two splits")
                needed[key] = (name, split)
    return needed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--omnixas", type=Path, default=DATA / "omnixas")
    p.add_argument("--theory", choices=("FEFF", "VASP"), default="FEFF")
    p.add_argument("--out", type=Path, help="default: data/structures, or data/structures_vasp with --theory VASP")
    args = p.parse_args()
    args.out = args.out or DATA / ("structures_vasp" if args.theory == "VASP" else "structures")
    needed = released_sites(args.omnixas, args.theory)
    if args.theory == "VASP":
        records, rows, mismatches = vasp_sites(args.omnixas, needed)
        return write(args.out, needed, records, rows, mismatches)
    structures, records, rows, mismatches = {}, {}, [], []
    with tarfile.open(args.omnixas / "materialscloud" / "FEFF.tar.bz2", "r:bz2") as archive:
        for member in archive:
            if is_noise(member.name) or not member.isfile() or not member.name.endswith("/feff.inp"):
                continue
            parts = [q for q in PurePosixPath(member.name).parts if q not in ("", ".")]
            if len(parts) < 6 or parts[0] != "FEFF" or parts[3] != "FEFF-XANES":
                continue
            m = SITE_DIR.match(parts[4])
            if m is None:
                raise ValueError(f"Malformed site folder in {member.name}")
            metal, mpid = parts[1], parts[2]
            key = (metal, mpid, m["index"])
            if key not in needed:
                continue
            if (metal, mpid) not in structures:
                s = title_structure(archive.extractfile(member).read().decode("utf-8", errors="replace"))
                structures[metal, mpid] = s
                records[metal, mpid] = {"structure_key": f"FEFF/{metal}/{mpid}", "theory": "FEFF", "element": metal,
                                        "mpid": mpid, "source_format": "feff_title", "source_member": member.name,
                                        "n_sites": len(s), "structure": s.as_dict()}
            s, index = structures[metal, mpid], int(m["index"])
            observed = s[index].specie.symbol if index < len(s) else None
            if observed != m["absorber"]:
                mismatches.append(f"{member.name}: site {index} is {observed}, expected {m['absorber']}")
                continue
            name, split = needed[key]
            rows.append({"ml_ready_id": name, "element": metal, "mpid": mpid, "site_index": m["index"],
                         "absorber": m["absorber"], "split": split, "structure_key": f"FEFF/{metal}/{mpid}",
                         "site_member": member.name, "n_sites": len(s)})
    write(args.out, needed, records, rows, mismatches)


def vasp_sites(omnixas: Path, needed: dict):
    """One structure per VASP site, from its own POSCAR (absorber first)."""
    from pymatgen.core import Structure
    records, rows, mismatches = {}, [], []
    with tarfile.open(omnixas / "materialscloud" / "VASP.tar.bz2", "r:bz2") as archive:
        for member in archive:
            if is_noise(member.name) or not member.isfile() or not member.name.endswith("/POSCAR"):
                continue
            parts = [q for q in PurePosixPath(member.name).parts if q not in ("", ".")]
            if len(parts) < 6 or parts[0] != "VASP" or parts[3] != "VASP" or parts[4] == "SCF":
                continue
            m = SITE_DIR.match(parts[4])
            if m is None:
                raise ValueError(f"Malformed site folder in {member.name}")
            metal, mpid = parts[1], parts[2]
            if (metal, mpid, m["index"]) not in needed:
                continue
            s = Structure.from_str(archive.extractfile(member).read().decode("utf-8", errors="replace"), fmt="poscar")
            if s[0].specie.symbol != m["absorber"]:
                mismatches.append(f"{member.name}: site 0 is {s[0].specie.symbol}, expected {m['absorber']}")
                continue
            key = f"VASP/{metal}/{mpid}/{m['index']}_{m['absorber']}"
            records[key] = {"structure_key": key, "theory": "VASP", "element": metal, "mpid": mpid,
                            "original_site_index": m["index"], "source_member": member.name, "n_sites": len(s),
                            "structure": s.as_dict()}
            name, split = needed[metal, mpid, m["index"]]
            rows.append({"ml_ready_id": name, "element": metal, "mpid": mpid, "site_index": "000",
                         "original_site_index": m["index"], "absorber": m["absorber"], "split": split,
                         "structure_key": key, "site_member": member.name, "n_sites": len(s)})
    return records, rows, mismatches


def write(out: Path, needed: dict, records: dict, rows: list, mismatches: list):
    index = "original_site_index" if rows and "original_site_index" in rows[0] else "site_index"
    missing = sorted(set(needed) - {(r["element"], r["mpid"], r[index]) for r in rows})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "catalog.jsonl", "w") as f:
        for key in sorted(records):
            f.write(json.dumps(records[key], sort_keys=True) + "\n")
    rows.sort(key=lambda r: (r["element"], r["mpid"], r[index]))
    with open(out / "site_map.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} of {len(needed)} released sites mapped in {len(records)} structures; "
          f"{len(missing)} missing, {len(mismatches)} species mismatches")
    for line in mismatches[:20] + [f"missing {'/'.join(k)}" for k in missing[:20]]:
        print("  " + line)
    if missing or mismatches:
        raise SystemExit("Not every released site was mapped; see above")


def read_catalog(folder: Path) -> tuple[dict, dict]:
    """(structure_key -> pymatgen Structure dict, site name -> site_map row) from a folder this script wrote."""
    with open(folder / "catalog.jsonl") as f:
        structures = {r["structure_key"]: r["structure"] for r in map(json.loads, f)}
    with open(folder / "site_map.csv", newline="") as f:
        sites = {r["ml_ready_id"]: r for r in csv.DictReader(f)}
    return structures, sites


if __name__ == "__main__":
    main()
