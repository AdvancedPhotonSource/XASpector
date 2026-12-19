#!/usr/bin/env python3
"""FEFF10 EXAFS labels of the OmniXAS sites: k^2 chi(k) on the paper's k grid, and each site's 9 angstrom cluster.

    XASPECTOR_FEFF=<FEFF10 source tarball, source tree or bin/Seq folder> \
    python pipeline/exafs_labels.py [--start S --stop E] [--workers W] [--out data/exafs_labels]
    python pipeline/exafs_labels.py --merge data/exafs_labels/s*/ --out data/source_data
    python pipeline/exafs_labels.py --self-consistent --sites data/source_data/sites.npz [--start S --stop E]

FEFF10 (Kas et al.; licensed separately, not included). The paper used commit d861cf8b64342e2d63a0aeb62c8b78faca7942c3
of github.com/times-software/feff10, built with gfortran (FLAGS "-O3 -ffree-line-length-none -fallow-argument-mismatch"),
sequential binaries. Given a source tarball or tree, this script builds it that way; given a bin/Seq folder, it uses it.
Before any site, the build must reproduce FEFF10's own EXAFS example (examples/EXAFS/GeCl_4 against its REFERENCE.zip
chi.dat: relative L2 distance of k^2 chi below 0.05 on k = 2 to 12 per angstrom); the examples are read from the
source tree (with a bin/Seq folder, the tree two levels up).

Each site (pipeline/structures.py's catalog and site map) gets pymatgen's MPEXAFSSet around the absorbing site of the
periodic structure: 10 angstrom cluster, K edge, S0^2 of AI-EXAFS (Heras et al., Table S3: Ti .87, V .80, Cr .69, Mn .85,
Fe .67, Co .63, Ni .78, Cu .90), with its SCF card removed, so FEFF uses non-self-consistent (overlapped-atom)
potentials; no Debye-Waller factor. The label is chi(k) from chi.dat interpolated onto k = 0.05 to 12.00 per angstrom
(240 points) and weighted by k^2. Beside it, the atoms within 9 angstrom of the absorber (absorber first, positions
relative to it) are kept: the graph network's input and the RDF's. Each FEFF module may run 1,800 s, one thread.

Sites run in the SHA-256 order of "20261022-mp:" + the site name, so a shard [start, stop) of that order is a random
sample and shards can run on several machines; --merge joins finished shards into exafs_labels.npz (the source-data
file). The paper computed all 68,681 released sites in one run (about 0.3 core-hours per site on average; see README).

--self-consistent: the paper's check of the non-self-consistent potentials (SI). Test sites in the SHA-256 order of
"20261028-scf:" + the site name are accepted while their material is unused and their metal has fewer than 60 (480
sites); each runs twice, with the registered deck and with the SCF card kept, 7,200 s per module for both. A self-consistent
label counts only when FEFF's log states convergence ("Convergence reached in N iterations"); every other outcome is
listed with its reason.

Outputs (out/s<start>_<stop>/, or out/scf_s<start>_<stop>/): labels.npz (name, metal, edge, s02, split, mpid, k, k2chi),
structures.npz (name, offsets, z, positions), failures.json, known_answer.json, summary.json; with --self-consistent
labels.npz holds k2chi_registered, k2chi_scf, scf (converged, not converged, no evidence) and scf_iterations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

import numpy as np

from xaspector.constants import CLUSTER_RADIUS, K_GRID

sys.path.insert(0, str(Path(__file__).resolve().parent))
from structures import read_catalog  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
FEFF_COMMIT = "d861cf8b64342e2d63a0aeb62c8b78faca7942c3"
FLAGS = "-O3 -ffree-line-length-none -fallow-argument-mismatch"
MODULES = ("rdinp", "dmdw", "atomic", "pot", "ldos", "screen", "opconsat", "xsph", "fms", "mkgtr", "path", "genfmt",
           "ff2x", "sfconv", "compton", "eels", "rhorrp")
REQUIRED = ("rdinp", "atomic", "pot", "xsph", "path", "genfmt", "ff2x")
S02 = {"Ti": .87, "V": .80, "Cr": .69, "Mn": .85, "Fe": .67, "Co": .63, "Ni": .78, "Cu": .90}
DECK_RADIUS = 10.0
ORDER_SALT, SCF_SALT, SCF_PER_METAL = "20261022-mp:", "20261028-scf:", 60
CONVERGED = re.compile(r"Convergence reached in\s+(\d+)\s+iterations")
NOT_CONVERGED = "Convergence not reached"
# FEFF frees and re-allocates large arrays in its loops; with many runs per host glibc's trimming put most of FEFF's
# time in the kernel. Keeping freed memory in the process was 3 to 5 times faster on the paper's machines.
MALLOC = "glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=4294967296"
MODULE_TIMEOUT, SCF_MODULE_TIMEOUT = 1800, 7200  # seconds per FEFF module; the check allows both decks 7,200


# --- FEFF10 ----------------------------------------------------------------------------------------------------------

def feff_binaries(work: Path) -> Path:
    """The bin/Seq folder of the FEFF10 that XASPECTOR_FEFF names, building it first from a tarball or source tree."""
    given = os.environ.get("XASPECTOR_FEFF")
    if not given:
        raise SystemExit("Set XASPECTOR_FEFF to a FEFF10 source tarball, source tree or bin/Seq folder (see the docstring)")
    path = Path(given).resolve()
    if path.is_dir() and all((path / m).exists() for m in REQUIRED):
        return path
    root = work / "feff10"
    if path.is_file():
        with tarfile.open(path) as tar:
            top = tar.getnames()[0].split("/")[0]
            tar.extractall(work, filter="data")
        (work / top).rename(root)
    else:
        shutil.copytree(path, root)
    (root / "src" / "Compiler.mk").write_text(f"F90 = gfortran\nFLAGS = {FLAGS}\nMPIF90 = mpif90\nMPIFLAGS = {FLAGS}\n")
    with open(work / "feff_build.log", "w") as log:
        subprocess.run(["make"], cwd=root / "src", stdout=log, stderr=subprocess.STDOUT, check=True)
    bin_dir = root / "bin" / "Seq"
    missing = [m for m in REQUIRED if not (bin_dir / m).exists()]
    if missing:
        raise RuntimeError(f"The FEFF10 build lacks {missing}; see {work / 'feff_build.log'}")
    return bin_dir


def run_feff(bin_dir: Path, folder: Path, timeout: int, output: str = "chi.dat") -> dict:
    env = dict(os.environ, OMP_NUM_THREADS="1", GLIBC_TUNABLES=MALLOC)
    seconds = {}
    with open(folder / "feff.log", "w") as log:
        for module in [m for m in MODULES if (bin_dir / m).exists()]:
            start = time.perf_counter()
            subprocess.run([str(bin_dir / module)], cwd=folder, stdout=log, stderr=subprocess.STDOUT, env=env,
                           timeout=timeout, check=True)
            seconds[module] = time.perf_counter() - start
    if not (folder / output).exists():
        raise RuntimeError(f"FEFF wrote no {output}")
    return seconds


def read_chi(text):
    rows = [line.split() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1]


def known_answer(bin_dir: Path, work: Path) -> dict:
    """FEFF10's GeCl4 EXAFS example must reproduce its reference chi(k)."""
    example = bin_dir.parents[1] / "examples" / "EXAFS" / "GeCl_4"
    folder = work / "known_answer_gecl4"
    folder.mkdir()
    shutil.copy(example / "feff.inp", folder / "feff.inp")
    run_feff(bin_dir, folder, MODULE_TIMEOUT)
    with zipfile.ZipFile(example / "REFERENCE.zip") as archive:
        member = next(n for n in archive.namelist() if n.endswith("chi.dat"))
        ref_k, ref_chi = read_chi(archive.read(member).decode())
    k, chi = read_chi((folder / "chi.dat").read_text())
    grid = np.linspace(2.0, 12.0, 201)
    ours, ref = np.interp(grid, k, chi * k ** 2), np.interp(grid, ref_k, ref_chi * ref_k ** 2)
    result = {"example": "examples/EXAFS/GeCl_4", "relative_l2_k2chi": float(np.linalg.norm(ours - ref) / np.linalg.norm(ref))}
    result["passed"] = result["relative_l2_k2chi"] < 0.05
    return result


# --- one site --------------------------------------------------------------------------------------------------------

def one_site(job):
    """One FEFF10 run of a site with the registered deck (SCF card removed) or, variant 'scf', with the SCF card kept;
    with a seventh job element true, feff.inp, chi.dat and xmu.dat are returned too."""
    from pymatgen.core import Structure
    from pymatgen.io.feff.sets import MPEXAFSSet
    bin_dir, folder, site, structure_dict, variant, timeout = job[:6]
    keep = len(job) > 6 and job[6]
    folder, metal = Path(folder), site["element"]
    s02 = S02[metal]
    row = {"name": site["ml_ready_id"], "metal": metal, "edge": "K", "s02": s02, "split": site["split"],
           "mpid": site["mpid"], "variant": variant}
    start = time.perf_counter()
    try:
        structure = Structure.from_dict(structure_dict)
        index = int(site["site_index"])
        if structure[index].specie.symbol != metal:
            raise ValueError(f"site {index} is {structure[index].specie.symbol}, not {metal}")
        centre = structure[index].coords
        neighbours = sorted(structure.get_sites_in_sphere(centre, CLUSTER_RADIUS), key=lambda n: n.nn_distance)
        if neighbours[0].nn_distance > 1e-6 or neighbours[0].specie.symbol != metal:
            raise ValueError("the absorbing site is not first in its own sphere")
        row["cluster_z"] = [int(n.specie.Z) for n in neighbours]
        row["cluster_xyz"] = (np.asarray([n.coords for n in neighbours]) - centre).round(6).tolist()
        MPEXAFSSet(index, structure, edge="K", radius=DECK_RADIUS, user_tag_settings={"S02": s02}).write_input(str(folder))
        deck = (folder / "feff.inp").read_text().splitlines()
        if sum(l.split()[:1] == ["SCF"] for l in deck) != 1 or sum(l.split()[:1] == ["RPATH"] for l in deck) != 1:
            raise ValueError("expected exactly one SCF and one RPATH card in the deck")
        if variant == "registered":
            deck = [l for l in deck if l.split()[:1] != ["SCF"]]
        (folder / "feff.inp").write_text("\n".join(deck) + "\n")
        run_feff(Path(bin_dir), folder, timeout)
        k, chi = read_chi((folder / "chi.dat").read_text())
        if k.max() < K_GRID[-1] or k.min() > K_GRID[0]:
            raise RuntimeError(f"chi.dat k range {k.min():.2f}-{k.max():.2f} does not span the grid")
        k2chi = np.interp(K_GRID, k, chi) * K_GRID ** 2
        if not np.isfinite(k2chi).all():
            raise RuntimeError("non-finite chi")
        row.update(ok=True, k2chi=k2chi.astype(np.float32).tolist())
        if keep:
            row.update({key: (folder / f).read_text() for key, f in (("feff_inp", "feff.inp"), ("chi_dat", "chi.dat"),
                                                                   ("xmu_dat", "xmu.dat")) if (folder / f).exists()})
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
        row.update(ok=False, error=f"{type(error).__name__}: {error}")
    finally:
        if variant == "scf":
            log = (folder / "feff.log").read_text(errors="replace") if (folder / "feff.log").exists() else ""
            found = CONVERGED.search(log)
            row["scf"] = "not converged" if NOT_CONVERGED in log else "converged" if found else "no evidence"
            row["scf_iterations"] = int(found.group(1)) if found else -1
        row["seconds"] = time.perf_counter() - start
        shutil.rmtree(folder, ignore_errors=True)
    return row


# --- site lists ------------------------------------------------------------------------------------------------------

def ordered_sites(sites: dict) -> list:
    return sorted(sites.values(), key=lambda s: hashlib.sha256((ORDER_SALT + s["ml_ready_id"]).encode()).hexdigest())


def scf_roster(sites: dict, sites_npz: Path) -> list:
    """60 test sites per metal, one per material, in the SHA-256 order of the self-consistency salt."""
    with np.load(sites_npz, allow_pickle=False) as d:
        test = set(d["name"].astype(str)[d["split"].astype(str) == "test"])
    order = sorted(test, key=lambda n: (hashlib.sha256((SCF_SALT + n).encode()).hexdigest(), n))
    used, count, roster = set(), {}, []
    for n in order:
        metal, mpid = sites[n]["element"], sites[n]["mpid"]
        if mpid in used or count.get(metal, 0) >= SCF_PER_METAL:
            continue
        used.add(mpid)
        count[metal] = count.get(metal, 0) + 1
        roster.append(sites[n])
    return roster


# --- outputs ---------------------------------------------------------------------------------------------------------

def write_registered(out: Path, chosen: list, rows: list):
    by_name = {r["name"]: r for r in rows}
    ok = [by_name[s["ml_ready_id"]] for s in chosen if by_name[s["ml_ready_id"]]["ok"]]
    names = np.asarray([r["name"] for r in ok])
    np.savez_compressed(out / "labels.npz", name=names, **{key: np.asarray([r[key] for r in ok])
                                                         for key in ("metal", "edge", "s02", "split", "mpid")},
                        k=K_GRID, k2chi=np.asarray([r["k2chi"] for r in ok], np.float32).reshape(len(ok), len(K_GRID)))
    counts = np.asarray([len(r["cluster_z"]) for r in ok], int)
    np.savez_compressed(out / "structures.npz", name=names, offsets=np.concatenate([[0], np.cumsum(counts)]),
                        z=np.concatenate([r["cluster_z"] for r in ok]) if ok else np.zeros(0, int),
                        positions=np.concatenate([r["cluster_xyz"] for r in ok]) if ok else np.zeros((0, 3)))
    return len(ok)


def write_scf(out: Path, chosen: list, rows: list):
    """Both labels of every roster site whose two runs finished, and every outcome with its reason."""
    runs = {(r["name"], r["variant"]): r for r in rows}
    outcomes, keep = [], []
    for s in chosen:
        n = s["ml_ready_id"]
        reg, scf = runs[n, "registered"], runs[n, "scf"]
        outcome = {"name": n, "metal": s["element"], "registered_ok": reg["ok"], "scf_ok": scf["ok"], "scf": scf["scf"],
                   "scf_iterations": scf["scf_iterations"], "errors": [r["error"] for r in (reg, scf) if not r["ok"]]}
        outcomes.append(outcome)
        if reg["ok"] and scf["ok"] and scf["scf"] == "converged":
            keep.append((s, reg, scf))
    np.savez_compressed(out / "labels.npz", name=np.asarray([s["ml_ready_id"] for s, *_ in keep]),
                        metal=np.asarray([s["element"] for s, *_ in keep]), k=K_GRID,
                        k2chi_registered=np.asarray([r["k2chi"] for _, r, _ in keep], np.float32).reshape(-1, len(K_GRID)),
                        k2chi_scf=np.asarray([r["k2chi"] for *_, r in keep], np.float32).reshape(-1, len(K_GRID)),
                        scf_iterations=np.asarray([r["scf_iterations"] for *_, r in keep], int))
    (out / "outcomes.json").write_text(json.dumps(outcomes, indent=1) + "\n")
    return len(keep)


def merge(folders: list, out: Path):
    """Join finished shards into exafs_labels.npz: name, metal, s02, k, k2chi, and the clusters (offsets, z, positions)."""
    parts = []
    for f in folders:
        with np.load(f / "labels.npz", allow_pickle=False) as y, np.load(f / "structures.npz", allow_pickle=False) as c:
            if not np.array_equal(y["name"], c["name"]):
                raise ValueError(f"{f}: labels and clusters list different sites")
            parts.append(({k: y[k] for k in y.files}, {k: c[k] for k in c.files}))
    names = np.concatenate([y["name"] for y, _ in parts])
    if len(set(names)) != len(names):
        raise ValueError("A site appears in two shards")
    offsets, z, xyz, start = [np.zeros(1, int)], [], [], 0
    for _, c in parts:
        offsets.append(c["offsets"][1:] + start)
        start += int(c["offsets"][-1])
        z.append(c["z"])
        xyz.append(c["positions"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "exafs_labels.npz", name=names, metal=np.concatenate([y["metal"] for y, _ in parts]),
                        s02=np.concatenate([y["s02"] for y, _ in parts]), k=K_GRID,
                        k2chi=np.concatenate([y["k2chi"] for y, _ in parts]).astype(np.float32),
                        offsets=np.concatenate(offsets), z=np.concatenate(z),
                        positions=np.concatenate(xyz).astype(np.float32))
    print(f"{len(names)} sites from {len(folders)} shards -> {out / 'exafs_labels.npz'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structures", type=Path, default=DATA / "structures", help="pipeline/structures.py's output")
    p.add_argument("--out", type=Path, default=DATA / "exafs_labels")
    p.add_argument("--start", type=int, default=0, help="first position in the fixed order")
    p.add_argument("--stop", type=int, default=0, help="position after the last one (0: the end)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--self-consistent", action="store_true", help="the SI's self-consistency check on 480 test sites")
    p.add_argument("--sites", type=Path, default=DATA / "source_data" / "sites.npz", help="with --self-consistent")
    p.add_argument("--merge", type=Path, nargs="+", help="finished shard folders to join into out/exafs_labels.npz")
    args = p.parse_args()
    if args.merge:
        return merge(args.merge, args.out)

    structures, sites = read_catalog(args.structures)
    every = scf_roster(sites, args.sites) if args.self_consistent else ordered_sites(sites)
    start, stop = args.start, min(args.stop or len(every), len(every))
    chosen = every[start:stop]
    out = args.out / f"{'scf_' if args.self_consistent else ''}s{start:06d}_{stop:06d}"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xaspector_feff_") as tmp:
        work = Path(tmp)
        bin_dir = feff_binaries(work)
        answer = known_answer(bin_dir, work)
        (out / "known_answer.json").write_text(json.dumps(answer, indent=2) + "\n")
        print(json.dumps({"known_answer": answer}), flush=True)
        if not answer["passed"]:
            raise SystemExit("FEFF10 does not reproduce its GeCl4 EXAFS reference")
        variants = ("scf", "registered") if args.self_consistent else ("registered",)  # the long runs first
        timeout = SCF_MODULE_TIMEOUT if args.self_consistent else MODULE_TIMEOUT
        jobs = [(str(bin_dir), str(work / f"{v}_{i:06d}"), s, structures[s["structure_key"]], v, timeout)
                for v in variants for i, s in enumerate(chosen)]
        rows, t0 = [], time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(one_site, job) for job in jobs]
            for done, future in enumerate(as_completed(futures), 1):
                rows.append(future.result())
                if done % 500 == 0 or done == len(jobs):
                    print(f"{done}/{len(jobs)} runs, {time.perf_counter() - t0:.0f} s", flush=True)
    kept = write_scf(out, chosen, rows) if args.self_consistent else write_registered(out, chosen, rows)
    failures = [{k: r[k] for k in ("name", "metal", "variant", "error")} for r in rows if not r["ok"]]
    (out / "failures.json").write_text(json.dumps(failures, indent=1) + "\n")
    seconds = np.asarray([r["seconds"] for r in rows])
    summary = {"feff_commit_of_paper": FEFF_COMMIT, "positions": [start, stop], "sites": len(chosen), "kept": kept,
               "failed_runs": len(failures), "seconds_per_run": {"mean": float(seconds.mean()), "max": float(seconds.max())},
               "wall_seconds": time.perf_counter() - t0, "workers": args.workers}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
