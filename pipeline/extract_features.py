#!/usr/bin/env python3
"""Frozen foundation-potential features of every site: the raw rows the readout reads (P9_<metal>.npz).

    pixi run -e gpu  python pipeline/extract_features.py --potential sevennet --out data/features/sevennet
    pixi run -e mace python pipeline/extract_features.py --potential mace --out data/features/mace
    pixi run -e uma  python pipeline/extract_features.py --potential uma --out data/features/uma
    ... --weights untrained --seed 43 [--untrained-state weights/untrained/mace_seed43.pt]

Each periodic structure (pipeline/structures.py's catalog) goes through the potential once; every atom's blocks
(xaspector.potentials) are pooled into each labelled site's row by xaspector.features.site_features: the absorber's
own blocks, the mean blocks of the other atoms in the shells 0-3, 3-5, 5-7 and 7-9 angstrom, and the four shell counts.
Untrained weights are the potential's architecture initialized at --seed with no pretrained parameter (the paper: 42,
43, 44). MACE's constructor draws differently with the number of CPU threads, so its three paper draws are loaded from
the released states with --untrained-state; SevenNet's and UMA's are reproduced from the seed.

Sites: those of sites.npz (the 68,673 of the paper), or with --all-sites every mapped site. --shard i/n takes every n-th
structure from the i-th, so shards can run on several cards; --merge joins shard folders. Outputs (out/): P9_<metal>.npz
(name, X float32), summary.json. Rough cost: SevenNet-Omni and MACE-MPA-0 a few GPU-hours for all 25,056 structures,
UMA-s 1.1 several times that (see pipeline/README.md).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from structures import read_catalog  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
BLOCKS = None


def init_worker(potential, weights, seed, device, untrained_state, threads):
    global BLOCKS
    import torch
    torch.set_num_threads(threads)
    from xaspector import potentials
    BLOCKS = potentials.load(potential, weights=weights, seed=seed, device=device, untrained_state=untrained_state)


def structure_rows(item):
    """One structure: the rows of its labelled sites, as (site name, row)."""
    from pymatgen.core import Structure
    from xaspector.features import site_features
    record, labelled = item
    structure = Structure.from_dict(record)
    rows = site_features(structure, [index for _, index in labelled], BLOCKS(structure))
    return [(name, row) for (name, _), row in zip(labelled, rows)]


def write(out: Path, rows: dict, metal_of: dict):
    out.mkdir(parents=True, exist_ok=True)
    for m in sorted(set(metal_of[n] for n in rows)):
        names = sorted(n for n in rows if metal_of[n] == m)
        x = np.stack([rows[n] for n in names]).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite feature rows for {m}")
        np.savez_compressed(out / f"P9_{m}.npz", name=np.asarray(names), X=x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--potential", choices=("sevennet", "mace", "uma"), required=True)
    p.add_argument("--weights", choices=("pretrained", "untrained"), default="pretrained")
    p.add_argument("--seed", type=int, default=42, help="the untrained draw")
    p.add_argument("--untrained-state", type=Path, help="MACE: a released untrained state (weights/untrained/)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=1, help="processes, each with its own copy of the potential")
    p.add_argument("--threads", type=int, default=1, help="torch threads per process")
    p.add_argument("--structures", type=Path, default=DATA / "structures")
    p.add_argument("--sites", type=Path, default=DATA / "source_data" / "sites.npz")
    p.add_argument("--all-sites", action="store_true")
    p.add_argument("--shard", default="0/1", help="i/n: every n-th structure from the i-th")
    p.add_argument("--merge", type=Path, nargs="+", help="shard folders to join into --out")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.potential == "mace" and args.weights == "untrained" and args.untrained_state is None:
        p.error("MACE's untrained draws are reproduced from the released states: give --untrained-state")

    if args.merge:
        rows, metal_of = {}, {}
        for folder in args.merge:
            for f in sorted(folder.glob("P9_*.npz")):
                m = f.stem.split("_", 1)[1]
                with np.load(f, allow_pickle=False) as d:
                    for n, x in zip(d["name"].astype(str), d["X"]):
                        if n in rows:
                            raise ValueError(f"{n} is in two shards")
                        rows[n], metal_of[n] = x, m
        write(args.out, rows, metal_of)
        print(f"{len(rows)} rows from {len(args.merge)} shards -> {args.out}")
        return

    structures, sites = read_catalog(args.structures)
    if args.all_sites:
        names = sorted(sites)
    else:
        with np.load(args.sites, allow_pickle=False) as d:
            names = sorted(d["name"].astype(str))
    by_structure = defaultdict(list)
    for n in names:
        by_structure[sites[n]["structure_key"]].append((n, int(sites[n]["site_index"])))
    i, n = map(int, args.shard.split("/"))
    keys = sorted(by_structure)[i::n]
    items = [(structures[k], by_structure[k]) for k in keys]
    init = (args.potential, args.weights, args.seed, args.device,
            str(args.untrained_state) if args.untrained_state else None, args.threads)
    t0, rows = time.perf_counter(), {}
    if args.workers == 1:
        init_worker(*init)
        results = map(structure_rows, items)
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=init,
                                   mp_context=__import__("multiprocessing").get_context("spawn"))
        results = pool.map(structure_rows, items, chunksize=4)
    for done, result in enumerate(results, 1):
        rows.update(result)
        if done % 1000 == 0 or done == len(items):
            print(f"{done}/{len(items)} structures, {time.perf_counter() - t0:.0f} s", flush=True)
    write(args.out, rows, {s: sites[s]["element"] for s in rows})
    summary = {"potential": args.potential, "weights": args.weights, "seed": args.seed if args.weights == "untrained" else None,
               "untrained_state": str(args.untrained_state) if args.untrained_state else None, "shard": args.shard,
               "structures": len(items), "sites": len(rows), "columns": int(next(iter(rows.values())).shape[0]),
               "seconds": time.perf_counter() - t0, "device": args.device}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
