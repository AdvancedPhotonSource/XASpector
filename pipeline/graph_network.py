#!/usr/bin/env python3
"""The from-scratch comparison: AI-EXAFS's graph network (Heras et al.), its code and configuration unchanged, trained
on the same sites, splits and labels as the readout. Also fixes the paper's site set (sites.npz).

    pixi run -e graph python pipeline/graph_network.py sites  [--out data/source_data]
    pixi run -e graph python pipeline/graph_network.py train --region EXAFS --size all --out runs/scratch_exafs_all \
        [--layers 1] [--paths] [--setting 2] [--seeds 42 123 2026] [--workers 3]

AI-EXAFS's code is fetched from github.com/LopezGroup-ICIQ/ai-exafs at commit f5d7dfa9dc2261d2de3656866131cc63b4a7c3bb
(or read from the tarball XASPECTOR_AIEXAFS names) into a work folder; nothing of it is kept here.

sites: every labelled site (exafs_labels.npz) whose 9 angstrom cluster, boxed in a cube 20 angstrom wider than its
largest interatomic distance, goes through AI-EXAFS's own per-site graph steps (EXAFSGraph._get_graph, then
_remove_isolated_nodes when a node is isolated; elements up to Z = 92). The paper found 8 of 68,681 sites that these
steps cannot build; they are listed in unbuildable.json and left out of every model. sites.npz holds the rest in the
labels' order with their metal, material, released split and membership of the reduced training set
(xaspector.data.tenth).

train: AI-EXAFS's graph store for the region, built as its get_lmdb builds it (key "<row>_<metal>"): EXAFS as
(k, k^2 chi) on the 240-point grid; XANES as its 141 values on an index axis from 0.05 to 12.00, so the kmax of 12 cuts
nothing; both resampled by AI-EXAFS by index to 928 points and read back at the label positions after prediction. Per
seed: AI-EXAFS's per-metal [0.1, 0.9] target scalers fitted on the run's training sites, ExafsGNN with the configuration
below (AI-EXAFS's published one), Lightning with its R loss, at most 200 epochs, early stopping after 15 without
improvement of the validation R, the best epoch kept. --size tenth trains on the reduced training set; validation and
test sites are the same for both sizes. A nonfinite loss or prediction is retried once unchanged. Fits run --workers at
once on the one GPU. Outputs (out/): predictions/seed<seed>_{val,test}.npz (name, y_pred on the label grid), logs/,
mean_test_error.json (with each fit's mean validation error, by which versions are chosen). One fit took about 1 to 3
GPU-hours on an H200 at full size.

Versions (the paper's search for the strongest from-scratch network, Methods and Supplementary Information):
--layers 1 or 2 adds hidden layers of 256 with the network's activation between its pooled representation and its
output layer; --paths (EXAFS) joins the site's path input (xaspector.paths, the EXAFS model's: 720 columns, each
standardized on all training sites and held within their range, saved as paths_transform.npz) to the pooled
representation before one such layer; --setting picks the learning rate and pooling dropout (SETTINGS; 0 is the
published configuration) and, for 4 to 7, the longer training (300 epochs, early stopping after 30). The versions the
paper compares with (source_data/models.json, "scratch"), each chosen by its mean validation error over three seeds:
    EXAFS, all training data:   --layers 1 --setting 2
    EXAFS, a tenth:             --layers 1 --paths --setting 1
    XANES, all and a tenth:     --layers 1 --setting 4
The published configuration ("scratch_published") is the default: --layers 0 --setting 0.
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
import sys
import tarfile
import time
import urllib.request

import numpy as np

from xaspector import data as D
from xaspector import paths as P
from xaspector.constants import K_GRID, SEEDS, TARGET_HI, TARGET_LO

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
AIEXAFS_COMMIT = "f5d7dfa9dc2261d2de3656866131cc63b4a7c3bb"
AIEXAFS_URL = f"https://codeload.github.com/LopezGroup-ICIQ/ai-exafs/tar.gz/{AIEXAFS_COMMIT}"
CONFIG = dict(in_features=92, out_features=256, spectra_dim=928, residual_block=True, n_linear=1, n_conv=5,
              act_fun="leakyrelu", edge_dim=1, g_aggr="max", g_batch_norm=True, g_bias=True, max_num_nodes=2000,
              pool_heads=16, pool_layer_norm=False, pool_dropout=0.6137, bias=True, lr=0.0005860, batch_size=32,
              weight_decay=1e-8)
MAX_EPOCHS, PATIENCE = 200, 15
_RATES = {0: (5.86e-4, 0.6137), 1: (2.0e-4, 0.6137), 2: (5.86e-4, 0.2), 3: (2.0e-4, 0.2)}  # (learning rate, pool dropout)
SETTINGS = {**_RATES, **{c + 4: v for c, v in _RATES.items()}}
LENGTHS = {**{c: (MAX_EPOCHS, PATIENCE) for c in _RATES}, **{c + 4: (300, 30) for c in _RATES}}  # (epochs, patience)
KMAX, SPECTRA_DIM, MAX_Z = 12.0, 928, 92
NORMALIZATION = {"target_units": "raw_chi_k2", "kmax": KMAX, "spectra_dim": SPECTRA_DIM}
X_AXIS = {"EXAFS": K_GRID, "XANES": np.linspace(K_GRID[0], K_GRID[-1], 141)}
BUILDER = OUT = WORK = None


# --- AI-EXAFS --------------------------------------------------------------------------------------------------------

def unpack(work: Path) -> Path:
    code = work / "ai_exafs_code"
    if not code.exists():
        local = os.environ.get("XASPECTOR_AIEXAFS")
        tarball = Path(local) if local else work / f"ai-exafs-{AIEXAFS_COMMIT}.tar.gz"
        if not tarball.exists():
            with urllib.request.urlopen(AIEXAFS_URL, timeout=120) as r, open(tarball, "wb") as f:
                shutil.copyfileobj(r, f)
        with tarfile.open(tarball) as tar:
            top = tar.getnames()[0].split("/")[0]
            tar.extractall(work, filter="data")
        (work / top).rename(code)
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    return code


def boxed_structure(z, positions):
    """A cluster centred in a cubic box 20 angstrom wider than its largest interatomic distance."""
    from ase.data import chemical_symbols
    from pymatgen.core import Lattice, Structure
    from scipy.spatial.distance import pdist
    side = float(pdist(positions).max()) + 20.0
    positions = positions - (positions.min(axis=0) + positions.max(axis=0)) / 2 + side / 2
    return Structure(Lattice.cubic(side), [chemical_symbols[a] for a in z], positions, coords_are_cartesian=True)


def graph_builder(work):
    """An EXAFSGraph without its whole-dataset __init__, for its per-site steps."""
    unpack(work)
    from ai_exafs.preprocessing.graph import EXAFSGraph

    class Builder(EXAFSGraph):
        def __init__(self):
            self.kmax, self.max_z, self.spectra_dim = KMAX, MAX_Z, SPECTRA_DIM
            self.ONE_HOT_EMBEDDINGS = self._generate_one_hot_embeddings()
    return Builder()


def init_builder(work):
    global BUILDER
    import torch
    torch.set_num_threads(1)
    BUILDER = graph_builder(work)


def label_928(builder, region, y):
    """EXAFSGraph._prepare_exafs on one site: (x, label) cut at kmax and resampled by index to 928 points."""
    k, chi = builder._limit_krange_by_kmax(np.stack([X_AXIS[region], y]))
    return builder._interpolate(k), builder._interpolate(chi)


def read_back(y928, region):
    grid = np.linspace(X_AXIS[region][0], X_AXIS[region][-1], SPECTRA_DIM)
    return np.stack([np.interp(X_AXIS[region], grid, row) for row in np.asarray(y928, np.float64)])


def site_graph(item):
    """One site through EXAFSGraph's steps, pickled as get_lmdb stores it; None where its cleaning removes it."""
    key, region, y, z, xyz = item
    if region is None:  # the buildability check: structure only, a zero label
        y = np.zeros(len(K_GRID))
        region = "EXAFS"
    k, label = label_928(BUILDER, region, y)
    graph = BUILDER._get_graph(material_id=key, absorbing_atom=key.split("_")[1],
                               struct_dict=boxed_structure(z, xyz).as_dict(), target_y=label, target_x=k)
    if graph.has_isolated_nodes():
        graph = BUILDER._remove_isolated_nodes(graph)
    return key, pickle.dumps(graph, protocol=-1) if graph else None


def checked_graph(item):
    try:
        key, value = site_graph(item)
        return key, None if value is not None else "removed by AI-EXAFS's cleaning"
    except Exception as error:  # noqa: BLE001  (recorded per site: the site cannot be built)
        return item[0], f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"


def pool(work):
    return multiprocessing.get_context("spawn").Pool(min(32, len(os.sched_getaffinity(0))), initializer=init_builder,
                                                     initargs=(work,))


# --- sites -----------------------------------------------------------------------------------------------------------

def make_sites(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from structures import read_catalog
    _, site_map = read_catalog(args.structures)
    with np.load(args.labels, allow_pickle=False) as d:
        names, metals, offsets = d["name"].astype(str), d["metal"].astype(str), d["offsets"]
        z, xyz = d["z"].astype(int), d["positions"].astype(np.float64)
    items = ((f"{i:06d}_{metals[i]}", None, None, z[offsets[i]:offsets[i + 1]], xyz[offsets[i]:offsets[i + 1]])
             for i in range(len(names)))
    unpack(args.work)  # once, before the workers start (each would otherwise fetch and unpack it)
    with pool(args.work) as p:
        problems = {int(k.split("_")[0]): why for k, why in p.imap(checked_graph, items, chunksize=64) if why}
    D.xanes_labels(args.omnixas, names)  # every labelled site has its OmniXAS XANES (raises otherwise)
    keep = np.asarray([i not in problems for i in range(len(names))])
    mpid = np.asarray([site_map[n]["mpid"] for n in names])
    split = np.asarray([site_map[n]["split"] for n in names])
    tenth = D.tenth(names[keep], metals[keep], mpid[keep], split[keep])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "sites.npz", name=names[keep], metal=metals[keep], mpid=mpid[keep],
                        split=split[keep], tenth=tenth)
    (args.out / "unbuildable.json").write_text(json.dumps({names[i]: why for i, why in sorted(problems.items())},
                                                          indent=1) + "\n")
    print(f"{keep.sum()} sites kept, {len(problems)} unbuildable -> {args.out / 'sites.npz'}")


# --- training --------------------------------------------------------------------------------------------------------

def build_store(sites, y, clusters, region, work):
    """AI-EXAFS's graph store for one region as EXAFSGraph(...).get_lmdb() writes it."""
    import lmdb
    db = lmdb.open(str(work / f"graphs_{region}.lmdb"), map_size=1099511627776 * 2, subdir=False, meminit=False,
                   map_async=True)
    items = ((f"{i:06d}_{sites['metal'][i]}", region, y[i], *clusters[i]) for i in range(len(y)))
    filtered, n = [], 0
    txn = db.begin(write=True)
    with pool(work) as p:
        for key, value in p.imap(site_graph, items, chunksize=64):
            if value is None:
                filtered.append(key)
                continue
            txn.put(f"{n}".encode("ascii"), value)
            n += 1
            if n % 4096 == 0:
                txn.commit()
                txn = db.begin(write=True)
    for name, value in (("length", n), ("filtered", filtered), ("normalization", NORMALIZATION)):
        txn.put(name.encode("ascii"), pickle.dumps(value, protocol=-1))
    txn.commit()
    db.sync()
    db.close()
    if filtered:
        raise ValueError(f"AI-EXAFS removed {len(filtered)} graphs of sites.npz; rerun the sites step")


def pooled(gnn, data):
    """ExafsGNN.forward of AI-EXAFS f5d7dfa up to its pooling: the site's pooled representation, [batch, out_features]."""
    from torch_geometric.utils import to_dense_batch
    out = gnn.act_fun(gnn.input_layer(data.x))
    if gnn.residual_block:
        out = gnn.linear_block(out)
    else:
        for n_layer in range(gnn.n_linear):
            out = gnn.act_fun(gnn.linear_block[n_layer](out))
    edge_attr = data.edge_attr if gnn.edge_dim else None
    for g_layer in range(gnn.n_conv):
        out = gnn.act_fun(gnn.graph_conv_block[g_layer](x=out, edge_index=data.edge_index, edge_attr=edge_attr))
    out = gnn.lin_a(out)
    batch_x, mask = to_dense_batch(x=out, batch=data.batch, fill_value=0.0, max_num_nodes=gnn.max_num_nodes,
                                   batch_size=None)
    return gnn.pma(x=batch_x, mask=mask).squeeze(1)


def deeper_gnn():
    """ExafsGNN with extra_layers hidden layers after its pooling, the first also taking the path input when
    path_features > 0; built once AI-EXAFS's code is importable."""
    import torch
    from torch import nn
    from ai_exafs.models.gnn import ExafsGNN

    class DeeperGNN(ExafsGNN):
        def __init__(self, path_features: int = 0, extra_layers: int = 1, **config):
            super().__init__(**config)
            self.save_hyperparameters()
            width = config["out_features"]
            self.fuse = nn.Linear(width + path_features, width, bias=config["bias"])
            self.more = nn.ModuleList(nn.Linear(width, width, bias=config["bias"]) for _ in range(extra_layers - 1))

        def forward(self, data):
            gnn = self.gnn
            site = pooled(gnn, data)
            joined = torch.cat([site, data.paths], dim=1) if self.hparams.path_features else site
            hidden = gnn.act_fun(self.fuse(joined))
            for layer in self.more:
                hidden = gnn.act_fun(layer(hidden))
            return torch.sigmoid(gnn.lin_b(hidden))
    return DeeperGNN


def init_worker(out, work, threads):
    global OUT, WORK
    OUT, WORK = out, work
    import torch
    torch.set_num_threads(threads)


def attempt(job, retry):
    region, size, seed, layers, with_paths, setting = job
    unpack(WORK)
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    import torch
    from torch.utils.data import Subset
    from torch_geometric.data.lightning import LightningDataset
    from torch_geometric.loader import DataLoader
    from ai_exafs.datasets.lmdb_datasets import LmdbGraphDataset, fit_scalers_on_train
    from ai_exafs.models.gnn import ExafsGNN
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.set_float32_matmul_precision("medium")  # as AI-EXAFS's main.py
    sites = D.load_sites(OUT / "_sites")
    idx = D.split_indices(sites, size)
    dataset = LmdbGraphDataset(root=str(WORK / f"dataset_{region}"), db_path=str(WORK / f"graphs_{region}.lmdb"))
    row = {int(dataset[i].material_id.split("_")[0]): i for i in range(len(dataset))}
    subsets = {s: Subset(dataset, [row[i] for i in v]) for s, v in idx.items()}
    scalers = fit_scalers_on_train(dataset, subsets["train"], lo=TARGET_LO, hi=TARGET_HI)
    lr, dropout = SETTINGS[setting]
    max_epochs, patience = LENGTHS[setting]
    config = dict(CONFIG, lr=lr, pool_dropout=dropout)
    model_class, extra = ExafsGNN, {}
    if with_paths:
        paths = torch.from_numpy(np.load(OUT / "_paths.npy"))
        scale = dataset.transform

        def joined(item):
            item = scale(item) if scale is not None else item
            item.paths = paths[int(item.material_id.split("_")[0])][None, :]
            return item
        dataset.transform = joined
    if layers or with_paths:
        model_class, extra = deeper_gnn(), {"path_features": int(paths.shape[1]) if with_paths else 0,
                                            "extra_layers": max(layers, 1)}
    tag = f"seed{seed}" + ("_retry" if retry else "")
    data = LightningDataset(subsets["train"], subsets["val"], subsets["test"], batch_size=config["batch_size"], num_workers=0)
    pl.seed_everything(seed, workers=True)
    folder = OUT / "checkpoints" / tag  # inside this version's output folder: versions run at once never share it
    checkpoint = ModelCheckpoint(dirpath=folder, save_weights_only=True, mode="min", monitor="val_rfactor_loss", save_top_k=1)
    trainer = pl.Trainer(default_root_dir=folder, accelerator="gpu", devices=1, num_sanity_val_steps=1,
                         max_epochs=max_epochs, enable_progress_bar=False,
                         callbacks=[checkpoint, EarlyStopping(monitor="val_rfactor_loss", patience=patience, mode="min")],
                         logger=CSVLogger(str(OUT / "logs"), name=tag))
    start = time.perf_counter()
    trainer.fit(model_class(**extra, **config), datamodule=data)
    best = model_class.load_from_checkpoint(checkpoint.best_model_path).eval().cuda()

    def predict(part):
        ids, out = [], []
        with torch.no_grad():
            for batch in DataLoader(subsets[part], batch_size=64, shuffle=False):
                for material_id, r in zip(batch.material_id, best(batch.cuda()).cpu().numpy()):
                    ids.append(int(material_id.split("_")[0]))
                    out.append(scalers.inverse_transform(material_id.split("_")[1], r))
        return ids, read_back(np.stack(out), region)
    predictions = {part: predict(part) for part in ("val", "test")}
    with open(Path(trainer.logger.log_dir) / "metrics.csv") as handle:
        losses = [float(v) for r in csv.DictReader(handle) for k, v in r.items() if k.endswith("rfactor_loss") and v != ""]
    shutil.rmtree(folder, ignore_errors=True)
    if not (all(np.isfinite(y).all() for _, y in predictions.values()) and np.isfinite(losses).all()):
        return None
    for part, (ids, y_pred) in predictions.items():
        np.savez_compressed(OUT / "predictions" / f"seed{seed}_{part}.npz", name=sites["name"][ids],
                            y_pred=y_pred.astype(np.float32))
    val_ids, val_pred = predictions["val"]
    truth = np.load(OUT / "_labels.npy")[val_ids]
    return {"seed": seed, "layers": layers, "paths": with_paths, "setting": setting, "lr": lr, "pool_dropout": dropout,
            "epochs": int(trainer.current_epoch), "best_val_rfactor_loss": float(checkpoint.best_model_score),
            "val_mean_error": float(np.mean(((truth - val_pred) ** 2).sum(1) / (truth ** 2).sum(1))),
            "train_sites": len(idx["train"]), "test_sites": len(predictions["test"][0]),
            "seconds": time.perf_counter() - start, "retried": retry}


def train(args):
    out, work = args.out.resolve(), args.work.resolve()
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "_sites").mkdir(exist_ok=True)
    shutil.copy(args.source / "sites.npz", out / "_sites" / "sites.npz")
    unpack(work)
    sites = D.load_sites(args.source)
    names = sites["name"]
    y = D.exafs_labels(args.source, names) if args.region == "EXAFS" else D.xanes_labels(args.omnixas, names)
    clusters = [(np.asarray(z, int), np.asarray(xyz, np.float64)) for z, xyz in D.clusters(args.source, names)]
    # reuse a graph store only if it was built from the same sites, labels and clusters
    digest = hashlib.sha256("\n".join(names).encode())
    digest.update(np.ascontiguousarray(y, np.float64).tobytes())
    for z, xyz in clusters:
        digest.update(z.tobytes()); digest.update(xyz.tobytes())
    store, stamp = work / f"graphs_{args.region}.lmdb", work / f"graphs_{args.region}.sha256"
    if not (store.exists() and stamp.exists() and stamp.read_text() == digest.hexdigest()):
        for f in (store, Path(f"{store}-lock")):
            f.unlink(missing_ok=True)
        build_store(sites, y, clusters, args.region, work)
        stamp.write_text(digest.hexdigest())
    np.save(out / "_labels.npy", y)
    if args.paths:  # the EXAFS model's path input, standardized on all training sites and held within their range
        block = P.rows(clusters, "EXAFS", workers=len(os.sched_getaffinity(0)))
        train_rows = np.flatnonzero(sites["split"] == "train")
        mean, scale = block[train_rows].mean(axis=0), block[train_rows].std(axis=0)
        scale[scale <= 1e-12] = 1.0
        z = (block - mean) / scale
        lo, hi = z[train_rows].min(axis=0), z[train_rows].max(axis=0)
        np.save(out / "_paths.npy", np.clip(z, lo, hi).astype(np.float32))
        np.savez(out / "paths_transform.npz", mean=mean, scale=scale, lo=lo, hi=hi)
    threads = max(1, len(os.sched_getaffinity(0)) // args.workers)
    jobs = [(args.region, args.size, seed, args.layers, args.paths, args.setting) for seed in args.seeds]
    for seed in args.seeds:  # a seed that fails now must not be averaged from an earlier run's file
        for part in ("val", "test"):
            (out / "predictions" / f"seed{seed}_{part}.npz").unlink(missing_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=(out, work, threads), max_tasks_per_child=1) as p:
        first = list(p.map(attempt, jobs, [False] * len(jobs)))
        again = [job for job, fit in zip(jobs, first) if fit is None]
        second = dict(zip(again, p.map(attempt, again, [True] * len(again))))
    fits = [fit or second[job] or {"seed": job[2], "failed": True} for job, fit in zip(jobs, first)]
    preds = []
    for seed in args.seeds:
        f = out / "predictions" / f"seed{seed}_test.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as d:
                row = {n: i for i, n in enumerate(d["name"].astype(str))}
                preds.append(np.asarray(d["y_pred"], np.float64)[[row[n] for n in names[D.split_indices(sites, args.size)["test"]]]])
    te = D.split_indices(sites, args.size)["test"]
    record = {"region": args.region, "size": args.size, "layers": args.layers, "paths": args.paths,
              "setting": args.setting, "config": dict(CONFIG, lr=SETTINGS[args.setting][0],
                                                      pool_dropout=SETTINGS[args.setting][1]),
              "max_epochs": LENGTHS[args.setting][0], "patience": LENGTHS[args.setting][1], "fits": fits, "mean_test_error": float(np.mean(((y[te] - np.mean(preds, 0)) ** 2).sum(1) / (y[te] ** 2).sum(1)))
              if len(preds) == len(args.seeds) else None}
    (out / "mean_test_error.json").write_text(json.dumps(record, indent=1) + "\n")
    shutil.rmtree(out / "_sites")
    for f in ("_labels.npy", "_paths.npy"):
        (out / f).unlink(missing_ok=True)
    print(json.dumps({k: record[k] for k in ("region", "size", "mean_test_error")}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("sites", "train"))
    p.add_argument("--region", choices=("XANES", "EXAFS"))
    p.add_argument("--size", choices=("all", "tenth"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--workers", type=int, default=3, help="fits at once on the one GPU")
    p.add_argument("--layers", type=int, choices=(0, 1, 2), default=0, help="hidden layers after pooling")
    p.add_argument("--paths", action="store_true", help="EXAFS: join the path input after pooling (one layer)")
    p.add_argument("--setting", type=int, choices=sorted(SETTINGS), default=0, help="learning rate, dropout, length")
    p.add_argument("--structures", type=Path, default=DATA / "structures")
    p.add_argument("--labels", type=Path, default=DATA / "source_data" / "exafs_labels.npz")
    p.add_argument("--source", type=Path, default=DATA / "source_data")
    p.add_argument("--omnixas", type=Path, default=DATA / "omnixas")
    p.add_argument("--work", type=Path, default=DATA / "work" / "graph_network", help="AI-EXAFS code and graph stores")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.step == "sites":
        args.out = args.out or args.source
        return make_sites(args)
    if args.region is None or args.out is None:
        p.error("train needs --region and --out")
    if args.paths and (args.region != "EXAFS" or args.layers > 1):
        p.error("--paths is the EXAFS version with one layer after pooling")
    if args.paths:
        args.layers = 1  # the version with the paths has one layer after pooling; recorded as such
    train(args)


if __name__ == "__main__":
    main()
