#!/usr/bin/env python3
"""The worked refinement example: distort a structure along one coordinate, compute its FEFF10 spectrum as the target,
and recover the coordinate as the minimum of the mismatch between the target and the model evaluated on a grid.

    XASPECTOR_FEFF=<FEFF10 build> python pipeline/refinement.py --site mp-19770_000 --metal Fe \
        --xanes-models weights/sevennet/XANES --exafs-models weights/sevennet/EXAFS [--symmetric-first-shell] \
        [--out runs/refinement_Fe]

Structure: the site's periodic structure from pipeline/structures.py's catalog (--site <mpid>_<index>, --metal), or a
pymatgen JSON file (--structure, with --index). Coordinates:
    s  every length of the periodic cell times s (volume times s^3); grid 0.930 to 1.070 in steps of 0.001
    t  the absorber's oxygens within 1.25 times its shortest metal-O distance moved along their bonds by t, in the
       smallest diagonal supercell (from ceil(12 angstrom / cell width) per direction, all three grown by one until it
       holds) in which no other copy of a moved oxygen lies within 10.5 angstrom of the absorber at either end of the
       grid; grid 0.930 to 1.070 in steps of 0.002
Model: SevenNet-Omni's raw feature rows and the RDF of each grid structure's absorbing site, through the saved XANES
and EXAFS readouts (--xanes-models, --exafs-models: folders of seed<seed>/), averaged over the seeds.
Targets: at s = 0.960, 0.970, 0.985, 1.000, 1.015, 1.030, 1.040 and t = 0.960, 0.970, 0.984, 1.016, 1.030, 1.040
(t = 1 is the s = 1 run):
    EXAFS  FEFF10 with the EXAFS labels' deck (pipeline/exafs_labels.py); with --symmetric-first-shell the six oxygens
           nearest the absorber are moved along their bonds to the mean distance of their trio (the three shorter and
           the three longer bonds) - for haematite, whose trios differ by up to 0.0006 angstrom, so FEFF10 groups them
           into one path at some targets and splits them at others
    XANES  FEFF10 with the OmniXAS deck (the cards of the material's own OmniXAS feff.inp, POTENTIALS numbered by first
           appearance in the cell with the cell's stoichiometry, pymatgen's ATOMS within 9 angstrom), transformed as the
           OmniXAS labels (xmu.dat's fourth column times the xsedge+ normalization over bohr^2, times 1000, onto the
           metal's 141-point grid); a target counts only when FEFF's self-consistency converged; failed targets are
           counted, never rerun
Recovery: eps(x) = sum (F - M(x))^2 / sum F^2; x_hat is the grid minimum (ties nearest 1, then smaller), refined by the
parabola through it and its neighbours when that opens upward with its vertex within half a step. With a fitted energy
shift (XANES): the joint grid minimum over x and a shift of -3 to 3 eV in 0.05 eV steps on the 117 inner points, no
parabola. Verdict per signal and coordinate: inconclusive with fewer than three converged distorted targets or none on
one side; recovered when the median |x_hat - x_true| is at most 1 percentage point with no edge minimum, x_hat increases
strictly with x_true (undistorted included), and x_hat - 1 has the sign of x_true - 1 wherever |x_true - 1| >= 0.015.
Forward diagnostic: the cosine and size ratio of the model's change M(x) - M(1) against FEFF's F(x) - F(1).
Outputs (out/): recovery.csv, forward.csv, arrays.npz (grids, model curves, targets, eps curves), targets.json,
summary.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

from xaspector import features as F
from xaspector.constants import K_GRID, xanes_energy
from xaspector.readout import Readout

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exafs_labels as X  # noqa: E402
from structures import read_catalog  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
S_GRID = np.round(0.930 + 0.001 * np.arange(141), 6)
T_GRID = np.round(0.930 + 0.002 * np.arange(71), 6)
S_TARGETS = (0.960, 0.970, 0.985, 1.000, 1.015, 1.030, 1.040)
T_TARGETS = (0.960, 0.970, 0.984, 1.016, 1.030, 1.040)
ISOLATION, XANES_RADIUS = 10.5, 9.0
INNER = np.arange(12, 129)  # the 117 points at least 3 eV inside both ends of the XANES window
SHIFTS = np.round(-3.0 + 0.05 * np.arange(121), 4)
STEP_EV = 0.25
XANES_MODULE_TIMEOUT = 20 * 3600


# --- coordinates -----------------------------------------------------------------------------------------------------

def scaled(structure, s):
    out = structure.copy()
    out.scale_lattice(structure.volume * s ** 3)
    return out


def shell_supercell(structure, index, metal, n):
    """The diagonal n supercell, its absorber, and the oxygens within 1.25 times the shortest metal-O distance."""
    sup = structure.copy()
    sup.make_supercell(np.diag(n).tolist())
    found = [i for i, site in enumerate(sup) if site.specie.symbol == metal
             and np.linalg.norm(site.coords - structure[index].coords) < 1e-4]
    if len(found) != 1:
        raise ValueError(f"absorber not found once in the {n} supercell")
    a = found[0]
    neighbours = [x for x in sup.get_neighbors(sup[a], 4.0) if x.specie.symbol == "O"]
    dmin = min(x.nn_distance for x in neighbours)
    shell = [x for x in neighbours if x.nn_distance <= 1.25 * dmin]
    return sup, a, [(x.index, float(x.nn_distance), x.coords - sup[a].coords) for x in shell]


def moved_shell(sup, a, shell, t):
    s = sup.copy()
    for index, _, vector in shell:
        s.translate_sites([index], (t - 1) * vector, frac_coords=False, to_unit_cell=True)
    got = sorted(float(s.get_distance(a, index)) for index, _, _ in shell)
    if np.abs(np.asarray(got) - np.asarray(sorted(t * d for _, d, _ in shell))).max() > 1e-6:
        raise AssertionError(f"first shell not scaled by {t}")
    return s


def isolated(sup, a, shell):
    moved = {i for i, _, _ in shell}
    for t in (float(T_GRID[0]), float(T_GRID[-1])):
        s = moved_shell(sup, a, shell, t)
        if len([x for x in s.get_sites_in_sphere(s[a].coords, ISOLATION) if x.index in moved]) != len(shell):
            return False
    return True


def first_shell_supercell(structure, index, metal):
    lattice = structure.lattice
    widths = lattice.volume / np.array([np.linalg.norm(np.cross(lattice.matrix[(i + 1) % 3], lattice.matrix[(i + 2) % 3]))
                                        for i in range(3)])
    n = np.maximum(1, np.ceil(12.0 / widths).astype(int)).tolist()
    for _ in range(6):
        sup, a, shell = shell_supercell(structure, index, metal, n)
        if len({i for i, _, _ in shell}) == len(shell) and isolated(sup, a, shell):
            return sup, a, shell, n
        n = [k + 1 for k in n]
    raise ValueError("no supercell up to the limit isolates the first shell")


# --- FEFF targets ----------------------------------------------------------------------------------------------------

def symmetric_first_shell(deck):
    """The deck with the six O nearest the absorber moved along their bonds to their trio's mean distance."""
    lines = deck.splitlines()
    start = next(n for n, line in enumerate(lines) if line.strip() == "ATOMS")
    rows = []
    for n in range(start + 1, len(lines)):
        w = lines[n].split()
        if not w or w[0].startswith("*"):
            continue
        if w[0] == "END":
            break
        rows.append((n, np.array([float(v) for v in w[:3]]), w))
    first = sorted([r for r in rows if r[2][4] == "O"], key=lambda r: np.linalg.norm(r[1]))[:6]
    d = np.array([np.linalg.norm(r[1]) for r in first])
    if not (d[2] < d[3] - 0.05 and d[5] < 2.5):
        raise ValueError(f"unexpected first shell {d}")
    for trio in (first[:3], first[3:]):
        mean = float(np.mean([np.linalg.norm(r[1]) for r in trio]))
        for n, xyz, w in trio:
            new = xyz * mean / np.linalg.norm(xyz)
            lines[n] = (f"  {new[0]:.6f}  {new[1]:.6f}  {new[2]:.6f}  {w[3]:>8}  {w[4]:<4}  "
                        f"{np.linalg.norm(new):.6f}  {w[6] if len(w) > 6 else ''}")
    return "\n".join(lines) + "\n"


def exafs_deck(structure, site, metal, symmetric):
    from pymatgen.io.feff.sets import MPEXAFSSet
    with tempfile.TemporaryDirectory() as folder:
        MPEXAFSSet(site, structure, edge="K", radius=X.DECK_RADIUS, user_tag_settings={"S02": X.S02[metal]}).write_input(folder)
        deck = (Path(folder) / "feff.inp").read_text().splitlines()
    deck = "\n".join(line for line in deck if line.split()[:1] != ["SCF"]) + "\n"
    return symmetric_first_shell(deck) if symmetric else deck


def omnixas_cards(omnixas: Path, member: str):
    """The cards of an OmniXAS feff.inp (between pymatgen's header and POTENTIALS)."""
    with tarfile.open(omnixas / "materialscloud" / "FEFF.tar.bz2", "r:bz2") as archive:
        lines = archive.extractfile(member).read().decode("utf-8", errors="replace").splitlines()
    p = next(i for i, line in enumerate(lines) if line.strip() == "POTENTIALS")
    start = max(i for i, line in enumerate(lines[:p]) if line.startswith(("*", "TITLE"))) + 1
    return tuple(" ".join(line.split()) for line in lines[start:p] if line.strip())


def xanes_deck(structure, site, cards):
    """A deck as the OmniXAS generator wrote it: elements numbered by first appearance in the cell, the cell's
    stoichiometry in POTENTIALS, pymatgen's ATOMS relabelled with the same numbers."""
    from pymatgen.core import Element
    from pymatgen.io.feff.inputs import Atoms, Header
    from tabulate import tabulate
    numbers = {}
    for s in structure:
        numbers.setdefault(s.specie.symbol, len(numbers) + 1)
    centre = Element(structure[site].specie.symbol)
    rows = [[0, centre.Z, centre.symbol, -1, -1, 0.0001, 0]]
    rows += [[numbers[el.symbol], el.Z, el.symbol, -1, -1, amount, 0] for el, amount in structure.composition.items()]
    headers = ["*ipot", "Z", "tag", "lmax1", "lmax2", "xnatph(stoichometry)", "spinph"]
    atoms = Atoms(structure, site, XANES_RADIUS)
    atoms.pot_dict = numbers
    return "\n".join([str(Header(structure)), "", *cards, "",
                      "POTENTIALS \n" + tabulate(rows, headers=headers).replace("--", "**"), "", str(atoms)])


def xanes_target(text, metal):
    """xmu.dat to the OmniXAS label: column 3 times the xsedge+ normalization over bohr^2 times 1000, on the grid."""
    from scipy import constants
    norm_lines = [line for line in text.splitlines() if "xsedge+" in line]
    if len(norm_lines) != 1:
        raise ValueError("expected one xsedge+ line")
    normalization = float(norm_lines[0].split()[-1])
    data = np.loadtxt(io.StringIO(text))
    energy, intensity = data[:, 0], data[:, 3]
    bohr = constants.physical_constants["Bohr radius"][0] / constants.angstrom
    y = intensity * normalization / bohr ** 2 * 1000.0
    pos = np.flatnonzero(y > 0)
    energy, y = energy[pos[0]:pos[-1] + 1], y[pos[0]:pos[-1] + 1]
    grid = xanes_energy(metal)
    inside = np.flatnonzero((energy > grid[0]) & (energy < grid[-1]))
    return np.interp(grid, energy[inside[0]:inside[-1] + 1], y[inside[0]:inside[-1] + 1])


def one_target(job):
    bin_dir, folder, key, kind, deck, metal = job
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / "feff.inp").write_text(deck)
    out = {"key": key, "kind": kind, "y": None}
    try:
        X.run_feff(Path(bin_dir), folder, X.MODULE_TIMEOUT if kind == "exafs" else XANES_MODULE_TIMEOUT,
                   "chi.dat" if kind == "exafs" else "xmu.dat")
        if kind == "exafs":
            k, chi = X.read_chi((folder / "chi.dat").read_text())
            y = np.interp(K_GRID, k, chi) * K_GRID ** 2
        else:
            log = (folder / "feff.log").read_text(errors="replace")
            converged = X.CONVERGED.search(log) and X.NOT_CONVERGED not in log
            if not converged:
                raise RuntimeError("self-consistency not converged")
            y = xanes_target((folder / "xmu.dat").read_text(), metal)
        if not np.isfinite(y).all():
            raise RuntimeError("non-finite spectrum")
        out["y"] = y.tolist()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError, ValueError, OSError) as error:
        out["error"] = f"{type(error).__name__}: {error}"
    shutil.rmtree(folder, ignore_errors=True)
    return out


# --- recovery --------------------------------------------------------------------------------------------------------

def eps(y, p):
    return float(np.sum((y - p) ** 2) / np.sum(y ** 2))


def at(grid, x):
    j = int(np.argmin(np.abs(np.asarray(grid) - x)))
    if abs(grid[j] - x) > 1e-9:
        raise ValueError(f"{x} is not on the grid")
    return j


def recover(grid, model, target):
    r = np.array([eps(target, m) for m in model])
    i = int(min(np.flatnonzero(r == r.min()), key=lambda j: (abs(grid[j] - 1), grid[j])))
    edge = i in (0, len(grid) - 1)
    x = float(grid[i])
    if not edge:
        y0, y1, y2 = r[i - 1], r[i], r[i + 1]
        denom = y0 - 2 * y1 + y2
        if denom > 0 and abs(0.5 * (y0 - y2) / denom) <= 0.5:
            x = float(grid[i] + 0.5 * (grid[i + 1] - grid[i]) * (y0 - y2) / denom)
    return x, edge, r


def shifted(model, d_e):
    p = INNER - d_e / STEP_EV
    i0 = np.clip(np.floor(p).astype(int), 0, model.shape[1] - 2)
    frac = p - i0
    return (1 - frac) * model[:, i0] + frac * model[:, i0 + 1]


def recover_shift(grid, model, target):
    f = np.asarray(target)[INNER]
    r = np.array([np.sum((f - shifted(model, d)) ** 2, axis=1) / np.sum(f ** 2) for d in SHIFTS])
    js, iz = np.nonzero(r == r.min())
    j, i = min(zip(js, iz), key=lambda c: (abs(SHIFTS[c[0]]), SHIFTS[c[0]], abs(grid[c[1]] - 1), grid[c[1]]))
    return float(grid[i]), bool(i in (0, len(grid) - 1)), float(SHIFTS[j]), r.min(axis=0)


def judge(rows, planned):
    done = sorted(rows, key=lambda r: r["x_true"])
    distorted = [r for r in done if abs(r["x_true"] - 1) > 1e-9]
    out = {"planned_distorted": planned, "converged_distorted": len(distorted)}
    hats = [r["x_hat"] for r in done]
    if distorted:
        err = np.array([abs(r["error_points"]) for r in distorted])
        edge = any(r["edge"] for r in distorted)
        out.update(median_abs_error_points=float(np.median(err)), edge_minimum=edge,
                   accuracy=bool(np.median(err) <= 1.0 and not edge),
                   magnitude=bool(all(b > a for a, b in zip(hats, hats[1:]))),
                   direction=bool(all(np.sign(r["x_hat"] - 1) == np.sign(r["x_true"] - 1) for r in distorted
                                      if abs(r["x_true"] - 1) >= 0.015 - 1e-9)))
    undistorted = any(abs(r["x_true"] - 1) <= 1e-9 for r in done)
    if (not undistorted or len(distorted) < 3 or not any(r["x_true"] < 1 for r in distorted)
            or not any(r["x_true"] > 1 for r in distorted)):
        out["verdict"] = "inconclusive"
    else:
        out["verdict"] = "recovered" if out["accuracy"] and out["magnitude"] and out["direction"] else "not recovered"
    return out


def cosine(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return None if na == 0 or nb == 0 else float(a @ b / (na * nb))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", help="<mpid>_<index> of the catalog")
    p.add_argument("--metal", required=True)
    p.add_argument("--structure", type=Path, help="a pymatgen Structure JSON instead of the catalog's")
    p.add_argument("--index", type=int, help="the absorber's index in --structure")
    p.add_argument("--cards-from", help="OmniXAS feff.inp member for the XANES cards (default: the site's own)")
    p.add_argument("--xanes-models", type=Path, required=True)
    p.add_argument("--exafs-models", type=Path, required=True)
    p.add_argument("--symmetric-first-shell", action="store_true", help="EXAFS decks: each O trio at one distance")
    p.add_argument("--structures", type=Path, default=DATA / "structures")
    p.add_argument("--omnixas", type=Path, default=DATA / "omnixas")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    from pymatgen.core import Structure
    from xaspector import potentials
    structures, sites = read_catalog(args.structures)
    if args.structure:
        base, index = Structure.from_dict(json.loads(args.structure.read_text())), args.index
        member = args.cards_from
    else:
        row = sites[args.site]
        base, index = Structure.from_dict(structures[row["structure_key"]]), int(row["site_index"])
        member = args.cards_from or row["site_member"]
    if base[index].specie.symbol != args.metal:
        raise ValueError(f"site {index} is {base[index].specie.symbol}, not {args.metal}")
    sup, a, shell, n = first_shell_supercell(base, index, args.metal)
    layout = {"s": (S_GRID, lambda x: scaled(base, x), index), "t": (T_GRID, lambda x: moved_shell(sup, a, shell, x), a)}
    summary = {"metal": args.metal, "site": args.site, "supercell": n, "moved_oxygens": len(shell),
               "first_shell_A": sorted(round(d, 4) for _, d, _ in shell), "verdicts": {}, "forward": {}}

    # the model on both grids
    blocks = potentials.load("sevennet", "pretrained", device=args.device)
    readouts = {r: [Readout(f, args.device) for f in sorted(path.glob("seed*"))]
                for r, path in (("xanes", args.xanes_models), ("exafs", args.exafs_models))}
    arrays, models = {}, {}
    for coord, (grid, make, site) in layout.items():
        x_rows, c_rows = [], []
        for x in grid:
            s = make(float(x))
            x_rows.append(F.site_features(s, [site], blocks(s))[0])
            c_rows.append(F.rdf(s, [site])[0])
        xf, cf = np.asarray(x_rows, np.float64), np.asarray(c_rows, np.float64)
        for signal, fits in readouts.items():
            models[coord, signal] = np.mean([r.predict([args.metal] * len(grid), xf if r.uses_features else None,
                                                                 cf if r.uses_rdf else None) for r in fits], axis=0)
            arrays[f"{coord}_{signal}_model"] = models[coord, signal]
        arrays[f"{coord}_grid"] = grid

    # FEFF10 targets
    cards = omnixas_cards(args.omnixas, member)
    plan = [("s", x) for x in S_TARGETS] + [("t", x) for x in T_TARGETS]
    with tempfile.TemporaryDirectory(prefix="xaspector_refine_") as tmp:
        work = Path(tmp)
        bin_dir = X.feff_binaries(work)
        known = X.known_answer(bin_dir, work)
        if not known["passed"]:
            raise SystemExit(f"FEFF10 known answer failed: {known}")
        jobs = []
        for coord, x in plan:
            _, make, site = layout[coord]
            s = make(x)
            jobs.append((str(bin_dir), str(work / f"exafs_{coord}{x:.3f}"), f"{coord}{x:.3f}", "exafs",
                         exafs_deck(s, site, args.metal, args.symmetric_first_shell), args.metal))
            jobs.append((str(bin_dir), str(work / f"xanes_{coord}{x:.3f}"), f"{coord}{x:.3f}", "xanes",
                         xanes_deck(s, site, cards), args.metal))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            done = list(pool.map(one_target, jobs))
    targets = {(r["kind"], r["key"]): (np.asarray(r["y"]) if r["y"] is not None else None) for r in done}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "targets.json").write_text(json.dumps({f"{k}|{key}": (v.tolist() if v is not None else None)
                                                      for (k, key), v in targets.items()}) + "\n")
    failures = {f"{r['kind']} {r['key']}": r["error"] for r in done if r["y"] is None}

    recovery, forward = [], []
    for coord in ("s", "t"):
        grid = layout[coord][0]
        xs = S_TARGETS if coord == "s" else (1.0,) + T_TARGETS
        for signal in ("xanes", "xanes_shift", "exafs"):
            kind = "exafs" if signal == "exafs" else "xanes"
            model = models[coord, kind]
            ys = {x: targets[kind, f"{'s' if abs(x - 1) < 1e-9 else coord}{x:.3f}"] for x in xs}
            f1, rows = ys.get(1.0), []
            for x in sorted(x for x in xs if ys[x] is not None):
                f = ys[x]
                row = {"coordinate": coord, "signal": signal, "x_true": x, "model_error_at_true": eps(f, model[at(grid, x)])}
                if signal == "xanes_shift":
                    row["x_hat"], row["edge"], row["dE_hat"], profile = recover_shift(grid, model, f)
                    arrays[f"{coord}_shift_profile{x:.3f}"] = profile
                else:
                    row["x_hat"], row["edge"], r = recover(grid, model, f)
                    arrays[f"{coord}_{signal}_eps{x:.3f}"] = r
                    arrays[f"{coord}_{signal}_target{x:.3f}"] = f
                row["error_points"] = 100 * (row["x_hat"] - x)
                rows.append(row)
                if signal != "xanes_shift" and abs(x - 1) > 1e-9 and f1 is not None:
                    d_model, d_feff = model[at(grid, x)] - model[at(grid, 1.0)], f - f1
                    forward.append({"coordinate": coord, "signal": signal, "x_true": x, "cosine": cosine(d_model, d_feff),
                                    "size_ratio": float(np.linalg.norm(d_model) / np.linalg.norm(d_feff))
                                    if np.linalg.norm(d_feff) > 0 else None})
            recovery += rows
            summary["verdicts"][f"{coord}|{signal}"] = judge(rows, len(xs) - 1)
        for signal in ("xanes", "exafs"):
            fw = [r for r in forward if (r["coordinate"], r["signal"]) == (coord, signal)]
            summary["forward"][f"{coord}|{signal}"] = {
                "median_cosine": float(np.median([r["cosine"] for r in fw if r["cosine"] is not None])) if fw else None,
                "median_size_ratio": float(np.median([r["size_ratio"] for r in fw if r["size_ratio"] is not None])) if fw else None}
    summary["failed_targets"] = failures
    for name, rows in (("recovery.csv", recovery), ("forward.csv", forward)):
        with open(args.out / name, "w", newline="") as handle:
            if rows:
                w = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader()
                w.writerows(rows)
    np.savez_compressed(args.out / "arrays.npz", **arrays)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary["verdicts"], indent=1, default=float))


if __name__ == "__main__":
    main()
