#!/usr/bin/env python3
"""Download the OmniXAS records the paper uses, from their archives, and check each file's published checksum.

    pixi run fetch-omnixas [--out data/omnixas] [--structures]

    Zenodo, doi:10.5281/zenodo.14145457: ml_data.tar.bz2 (FEFF9 and VASP XANES on the OmniXAS grids, with the
        released splits) and material_id_and_site.tar.bz2 (site identifiers), 160 MB. Needed by `pixi run paper`.
    Materials Cloud, doi:10.24435/materialscloud:85-8x (--structures): FEFF.tar.bz2 and VASP.tar.bz2, the inputs of
        every calculation, from which the crystal structures are read, 890 MB. Needed only to recompute features.

The records are cited, not redistributed; both are published by the OmniXAS authors (Kharel et al.).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time
import urllib.request

RECORDS = {
    "zenodo": ("https://zenodo.org/api/records/14145457", ("ml_data.tar.bz2", "material_id_and_site.tar.bz2")),
    "materialscloud": ("https://archive.materialscloud.org/api/records/ahy6s-txh07/files", ("FEFF.tar.bz2", "VASP.tar.bz2")),
}
# The checksums the archives published when the paper's data were downloaded (June 2026).
EXPECTED_MD5 = {"ml_data.tar.bz2": "846e05e5eb758e572a9130f3e5ecfa5a",
                "material_id_and_site.tar.bz2": "c9eebebe312b3cfc9699a6c78a4d0664",
                "FEFF.tar.bz2": "e7841a5642bd880080b902fe2659c5af",
                "VASP.tar.bz2": "ce6f99e2cf9bca599d0e3dcd5b07e4fe"}


def get(url, attempts=4):
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(url, timeout=120)
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def listing(record):
    url, keys = RECORDS[record]
    with get(url) as response:
        data = json.load(response)
    entries = data.get("files") or data.get("entries") or []
    if isinstance(entries, dict):  # keyed by file name
        entries = entries.values()
    # the file's bytes: InvenioRDM (Materials Cloud) serves them at links.content, links.self being the file's metadata
    links = {e["key"]: (e.get("links", {}).get("content") or e.get("links", {}).get("self")) for e in entries}
    missing = [k for k in keys if k not in links]
    if missing:
        raise RuntimeError(f"{record} record lacks {missing}")
    return {k: links[k] for k in keys}


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(record, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for key, url in listing(record).items():
        target = out / key
        if not (target.exists() and md5(target) == EXPECTED_MD5[key]):
            part = target.with_suffix(".part")
            with get(url) as response, open(part, "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
            part.replace(target)
        if md5(target) != EXPECTED_MD5[key]:
            raise RuntimeError(f"{key}: checksum differs from the one the paper's download recorded")
        if record == "zenodo":
            with tarfile.open(target) as tar:
                tar.extractall(out, filter="data")
        print(f"{key}: ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("XASPECTOR_DATA", "data")) / "omnixas")
    parser.add_argument("--structures", action="store_true", help="also the Materials Cloud calculation inputs")
    args = parser.parse_args()
    fetch("zenodo", args.out)
    if args.structures:
        fetch("materialscloud", args.out / "materialscloud")


if __name__ == "__main__":
    main()
