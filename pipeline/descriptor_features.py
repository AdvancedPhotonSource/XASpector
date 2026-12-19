#!/usr/bin/env python3
"""The wACSF descriptor rows of every site (the hand-built comparison), in the layout of the potential features.

    python pipeline/descriptor_features.py [--workers 32] [--out data/features/wacsf]

Each site's row is xaspector.descriptor.site_row: the absorber's weighted atom-centred symmetry functions (XANESNET's
definition and default parameters), the mean vectors of the other atoms in the shells 0-3, 3-5, 5-7 and 7-9 angstrom,
and the four shell counts (249 columns). CPU only; the paper's run took about an hour on 32 cores. Outputs (out/):
P9_<metal>.npz (name, X float32), summary.json, read by pipeline/train_readout.py --features out.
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
from extract_features import write  # noqa: E402
from structures import read_catalog  # noqa: E402

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))


def structure_rows(item):
    from pymatgen.core import Structure
    from xaspector.descriptor import site_row
    record, labelled = item
    structure = Structure.from_dict(record)
    return [(name, site_row(structure, index)) for name, index in labelled]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structures", type=Path, default=DATA / "structures")
    p.add_argument("--sites", type=Path, default=DATA / "source_data" / "sites.npz")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path, default=DATA / "features" / "wacsf")
    args = p.parse_args()
    structures, sites = read_catalog(args.structures)
    with np.load(args.sites, allow_pickle=False) as d:
        names = sorted(d["name"].astype(str))
    by_structure = defaultdict(list)
    for n in names:
        by_structure[sites[n]["structure_key"]].append((n, int(sites[n]["site_index"])))
    items = [(structures[k], by_structure[k]) for k in sorted(by_structure)]
    t0, rows = time.perf_counter(), {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(structure_rows, items, chunksize=16), 1):
            rows.update(result)
            if done % 2000 == 0 or done == len(items):
                print(f"{done}/{len(items)} structures, {time.perf_counter() - t0:.0f} s", flush=True)
    write(args.out, rows, {s: sites[s]["element"] for s in rows})
    summary = {"descriptor": "wACSF (XANESNET defaults)", "structures": len(items), "sites": len(rows),
               "columns": int(next(iter(rows.values())).shape[0]), "seconds": time.perf_counter() - t0}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
