#!/usr/bin/env python3
"""Fetch the measured standards (panel.yaml) and prepare their spectra and structures.

    python pipeline/measured/prepare.py [--out data/measured]

Per compound of panel.yaml: the NIMS MDR record's archive (https://mdr.nims.go.jp/datasets/<record_id>.zip, kept under
out/archives/) and its Materials Project structure from MP's OPTIMADE endpoint (kept under out/optimade/).

Spectrum: within the archive (members whose name contains "ref" excluded), two-column energy/absorbance tables are
preferred to raw scans (Bragg angle with the crystal spacing D, absorbance log(I0/I)); then .txt before other formats,
then the most points, then the name. A table qualifies when it is finite, strictly increasing in energy and covers the
element's 141-point XANES grid (the OmniXAS grid, xaspector.constants.xanes_energy) and both normalization windows.
Normalized XANES: a line fitted to edge - 120 to edge - 30 eV is subtracted, the result divided by its median over
edge + 80 to edge + 150 eV (at least ten points in each window; edge from panel.yaml), and interpolated onto the grid.
A record without a qualifying table is dropped and named, never repaired.

Structure: the OPTIMADE entry must be ordered and periodic, and its space group (spglib, symprec 0.1) must equal the
panel's. The absorbing sites are one representative of each symmetry orbit of the absorbing element (spglib, symprec
0.01, angle tolerance 5 degrees) with the orbit's size as its multiplicity.

Standards are named <element>|<nn> in panel order after drops. Outputs (out/): measured_<El>.npz (compound, record_id,
mp_id, family, energy_grid, y, source_member, edge_step), measured_raw_<El>.npz (compound, offsets, energy,
absorbance: the chosen table), structures_<El>.json (compound, mp_id, formula, spacegroup, structure, absorber_sites
[{index, multiplicity}], n_absorbers), summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import yaml

from xaspector.constants import xanes_energy

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
PANEL = Path(__file__).resolve().parent / "panel.yaml"
HC_EV_ANGSTROM = 12398.419843320026
PRE, POST = (-120.0, -30.0), (80.0, 150.0)
ELEMENTS = ("Ti", "Fe", "Co", "Ni", "Cu")
USER_AGENT = "xaspector-pipeline/1.0"


def download(url, path: Path):
    if path.exists():
        return path.read_bytes()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120) as r:
                payload = r.read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(path.suffix + ".part").write_bytes(payload)
    path.with_suffix(path.suffix + ".part").replace(path)
    return payload


# --- spectra ---------------------------------------------------------------------------------------------------------

def numeric_table(payload):
    rows = []
    for line in payload.decode("utf-8", errors="replace").splitlines():
        fields = line.replace(",", " ").split()
        if len(fields) < 2:
            continue
        try:
            rows.append([float(v) for v in fields])
        except ValueError:
            continue
    if not rows or any(len(r) != 2 for r in rows):
        raise ValueError("Not a two-column energy/absorbance table")
    return np.asarray(rows, np.float64)


def raw_angle_spectrum(payload):
    """A raw scan: commanded Bragg angle and crystal spacing D, absorbance log(I0/I), no offset correction."""
    lines = payload.decode("utf-8", errors="replace").splitlines()
    spacing = offset_index = None
    for index, line in enumerate(lines):
        m = re.search(r"\bD\s*=\s*([0-9.]+)\s*A", line, flags=re.I)
        if m:
            spacing = float(m.group(1))
        if "Offset" in line:
            offset_index = index
    if spacing is None or spacing <= 0 or offset_index is None:
        raise ValueError("Raw angle scan lacks Si spacing or data offset")
    rows = []
    for line in lines[offset_index + 1:]:
        fields = line.replace("\x1a", " ").split()
        if len(fields) < 5:
            continue
        try:
            values = [float(v) for v in fields[:5]]
        except ValueError:
            continue
        if 0 < values[0] < 90 and values[3] > 0 and values[4] > 0:
            rows.append(values)
    if len(rows) < 20:
        raise ValueError("Raw scan has fewer than 20 valid transmission rows")
    values = np.asarray(rows)
    energy = HC_EV_ANGSTROM / (2 * spacing * np.sin(np.deg2rad(values[:, 0])))
    return np.column_stack((energy, np.log(values[:, 3] / values[:, 4])))


def normalize(table, edge, grid):
    energy, intensity = table.T
    if not np.isfinite(table).all() or not np.all(np.diff(energy) > 0):
        raise ValueError("Spectrum must be finite and strictly increasing in energy")
    if energy[0] > min(grid[0], edge + PRE[0]) or energy[-1] < max(grid[-1], edge + POST[1]):
        raise ValueError("Record does not cover the grid and both complete windows")
    pre = (energy >= edge + PRE[0]) & (energy <= edge + PRE[1])
    post = (energy >= edge + POST[0]) & (energy <= edge + POST[1])
    if min(pre.sum(), post.sum()) < 10:
        raise ValueError("Fewer than ten points in a normalization window")
    slope, intercept = np.polyfit(energy[pre], intensity[pre], deg=1)
    corrected = intensity - (slope * energy + intercept)
    step = float(np.median(corrected[post]))
    if not np.isfinite(step) or step <= 0:
        raise ValueError(f"Nonpositive experimental edge step: {step}")
    return np.interp(grid, energy, corrected / step), step


def choose_spectrum(path, edge, grid):
    rejected, processed, raw = [], [], []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = info.filename
            if info.is_dir() or Path(name).suffix.lower() not in {".txt", ".ex3", ".dat", ".csv", ".xy"}:
                continue
            if "ref" in name.lower():
                continue
            if info.file_size > 32 * 1024 * 1024:
                raise ValueError(f"Oversized spectrum member: {name}")
            payload = archive.read(info)
            for parser, found in ((numeric_table, processed), (raw_angle_spectrum, raw)):
                try:
                    table = parser(payload)
                    y, step = normalize(table, edge, grid)
                except ValueError as error:
                    rejected.append(f"{name}: {error}")
                else:
                    found.append((name, table, y, step))
                    break
    candidates = processed or raw
    if not candidates:
        raise LookupError(f"No qualifying spectrum in {path.name}: {rejected}")
    candidates.sort(key=lambda c: (Path(c[0]).suffix.lower() != ".txt", -len(c[1]), c[0]))
    return candidates[0]


# --- structures ------------------------------------------------------------------------------------------------------

def symmetry(structure, symprec, angle_tolerance=-1.0):
    import spglib
    if not structure.is_ordered:
        raise ValueError("Disordered structure")
    data = spglib.get_symmetry_dataset((structure.lattice.matrix, structure.frac_coords, [s.specie.Z for s in structure]),
                                       symprec=symprec, angle_tolerance=angle_tolerance)
    if data is None:
        raise ValueError("spglib could not determine the symmetry")
    return data


def build_structure(row, out: Path):
    from pymatgen.core import Element, Structure
    query = urllib.parse.urlencode({"filter": f'id="{row["mp_id"]}"', "response_fields":
                                    "lattice_vectors,cartesian_site_positions,species_at_sites,species,nsites,dimension_types"})
    payload = download(f"https://optimade.materialsproject.org/v1/structures?{query}", out / "optimade" / f"{row['mp_id']}.json")
    entries = [e for e in json.loads(payload)["data"] if e["id"] == row["mp_id"]]
    if len(entries) != 1:
        raise ValueError(f"Expected one OPTIMADE entry for {row['mp_id']}, found {len(entries)}")
    attrs = entries[0]["attributes"]
    if (attrs.get("dimension_types") or [1, 1, 1]) != [1, 1, 1]:
        raise ValueError("Structure is not periodic in three dimensions")
    species = {}
    for spec in attrs.get("species") or []:
        if len(spec["chemical_symbols"]) != 1 or spec["concentration"] != [1.0]:
            raise ValueError("OPTIMADE species is not fully ordered")
        species[spec["name"]] = spec["chemical_symbols"][0]
    for name in set(attrs["species_at_sites"]) - set(species):
        if not Element.is_valid_symbol(name):
            raise ValueError(f"OPTIMADE species name is not an element symbol: {name}")
        species[name] = name
    structure = Structure(attrs["lattice_vectors"], [species[s] for s in attrs["species_at_sites"]],
                          attrs["cartesian_site_positions"], coords_are_cartesian=True)
    if len(structure) != attrs["nsites"]:
        raise ValueError("OPTIMADE site count mismatch")
    sg = int(symmetry(structure, 0.1).number)
    if sg != row["spacegroup"]:
        raise ValueError(f"{row['compound']}: space group {sg}, panel {row['spacegroup']}")
    equivalent = symmetry(structure, 0.01, angle_tolerance=5.0).equivalent_atoms
    sites = []
    for label in np.unique(equivalent):
        members = np.flatnonzero(equivalent == label)
        if structure[int(members[0])].specie.symbol == row["element"]:
            sites.append({"index": int(members[0]), "multiplicity": len(members)})
    n_absorbers = sum(s.specie.symbol == row["element"] for s in structure)
    if not n_absorbers or sum(s["multiplicity"] for s in sites) != n_absorbers:
        raise ValueError("Absorber orbits do not cover every absorbing atom")
    return {"compound": row["compound"], "mp_id": row["mp_id"], "formula": row["formula"], "spacegroup": sg,
            "structure": structure.as_dict(), "absorber_sites": sites, "n_absorbers": n_absorbers}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", type=Path, default=PANEL)
    p.add_argument("--out", type=Path, default=DATA / "measured")
    args = p.parse_args()
    panel = yaml.safe_load(args.panel.read_text())
    summary = {"dropped": [], "elements": {}}
    for el in ELEMENTS:
        rows = [r for r in panel["compounds"] if r["element"] == el]
        grid, edge = xanes_energy(el), panel["edge_ev"][el]
        kept, ys, raws, members, steps, structures = [], [], [], [], [], []
        for row in rows:
            path = args.out / "archives" / f"{row['record_id']}.zip"
            download(panel["source"]["archive_url"].format(record_id=row["record_id"]), path)
            try:
                member, table, y, step = choose_spectrum(path, edge, grid)
            except LookupError as error:
                summary["dropped"].append({"element": el, "compound": row["compound"], "reason": str(error)})
                continue
            structures.append(build_structure(row, args.out))
            kept.append(row)
            ys.append(y)
            raws.append(table)
            members.append(member)
            steps.append(step)
        meta = {k: np.asarray([r[k] for r in kept], str) for k in ("compound", "record_id", "mp_id", "family")}
        np.savez_compressed(args.out / f"measured_{el}.npz", **meta, energy_grid=grid, y=np.asarray(ys, np.float64),
                            source_member=np.asarray(members), edge_step=np.asarray(steps))
        np.savez_compressed(args.out / f"measured_raw_{el}.npz", compound=meta["compound"],
                            offsets=np.cumsum([0] + [len(t) for t in raws]),
                            energy=np.concatenate([t[:, 0] for t in raws]), absorbance=np.concatenate([t[:, 1] for t in raws]))
        (args.out / f"structures_{el}.json").write_text(json.dumps(structures, indent=1) + "\n")
        summary["elements"][el] = {"compounds": len(kept), "absorbing_sites": sum(len(s["absorber_sites"]) for s in structures)}
        print(el, summary["elements"][el], flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
