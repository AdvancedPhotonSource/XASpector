#!/usr/bin/env python3
"""OmniXAS reproduced in its strongest form: the universal XANES model trained on all eight metals, then fine-tuned to
each metal, on OmniXAS's own released M3GNet features, splits and FEFF9 spectra.

    pixi run -e gpu python pipeline/omnixas_reproduction.py --seed 42 [--out runs/omnixas_reproduction]
    (and --seed 123, --seed 2026; one GPU each)

Inputs (data/omnixas, the extracted OmniXAS record): ml_data/<metal>_FEFF_<split>_X.txt (the released 64-number M3GNet
absorber features), ml_data/<metal>_FEFF_<split>_y.txt (the 141-point FEFF9 XANES) and material_id_and_site/ (site
names), for train, val and test of Ti, V, Cr, Mn, Fe, Co, Ni, Cu.

Procedure (the study's run of OmniXAS's universal-then-tuned recipe; the per-metal expert models it also trained are
not used by the paper and are left out):
  features  standardized with the population mean and standard deviation of the training rows (a standard deviation
            below 1e-8 replaced by 1); the universal model's input is the standardized features followed by a one-hot of
            the metal in the order above; targets multiplied by 1000
  network   Linear-BatchNorm-SiLU-Dropout(0.5) blocks of widths 500, 500, 550, then Linear and Softplus to 141 points;
            Adam, learning rate 2.2819e-3, mean squared error, mini-batches shuffled by a generator seeded with the run's
            seed (a last batch of one row dropped)
  universal selection on the released train rows of all metals (batch 32) with the released val rows for early stopping
            (patience 50, at most 1000 epochs); refit from scratch on train + val with the same seed for the selected
            number of epochs, the features re-standardized on train + val
  tuned     per metal, the universal selection checkpoint with dropout off, trained on the metal's train rows for 1000
            epochs (batch 32, or 64 for Mn and Fe) with the epoch of lowest val loss kept; then the universal refit
            checkpoint, dropout off, trained on the metal's train + val rows for that many epochs; the test rows
            predicted by it
The paper's OmniXAS predictions are the mean over seeds 42, 123 and 2026 of the tuned models' test predictions.
Outputs (out/seed<seed>/): universal/{selection,refit}.pt, tuned/<metal>/predictions_evaluation.npz (ids, y_pred,
y_true on the released test rows; y in the released units), summary.json (selected epochs, test MSE per metal).
The source data's predictions/omnixas_XANES_all.npz is the mean of tuned/<metal>/predictions_evaluation.npz over the seeds.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

DATA = Path(os.environ.get("XASPECTOR_DATA", "data"))
METALS = ("Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu")
HIDDEN = (500, 500, 550)
DROPOUT, LEARNING_RATE, TARGET_SCALE, FLOOR = 0.5, 2.2819132648236825e-3, 1000.0, 1e-8
UNIVERSAL_BATCH, MAX_EPOCHS, PATIENCE, FINE_TUNE_EPOCHS = 32, 1000, 50, 1000
TUNED_BATCH = {"Ti": 32, "V": 32, "Cr": 32, "Mn": 64, "Fe": 64, "Co": 32, "Ni": 32, "Cu": 32}


def released(omnixas: Path):
    """metal -> {split: (X, y, ids)} from the OmniXAS record, as float32."""
    out = {}
    for m in METALS:
        out[m] = {}
        for s in ("train", "val", "test"):
            x = np.loadtxt(omnixas / "ml_data" / f"{m}_FEFF_{s}_X.txt", ndmin=2).astype(np.float32)
            y = np.loadtxt(omnixas / "ml_data" / f"{m}_FEFF_{s}_y.txt", ndmin=2).astype(np.float32)
            ids = np.asarray((omnixas / "material_id_and_site" / f"{m}_FEFF_{s}.txt").read_text().split())
            if not (len(x) == len(y) == len(ids)) or y.shape[1] != 141 or not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"{m} {s}: features, spectra and names fail the checks")
            out[m][s] = (x, y, ids)
        mats = {s: {i.rsplit("_", 1)[0] for i in out[m][s][2]} for s in ("train", "val", "test")}
        if mats["train"] & mats["val"] or mats["train"] & mats["test"] or mats["val"] & mats["test"]:
            raise ValueError(f"{m}: a material is in two splits")
    return out


def scaler(arrays):
    x = np.concatenate(arrays).astype(np.float64)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < FLOOR] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def transform(x, sc, metal=None):
    z = ((x - sc[0]) / sc[1]).astype(np.float32)
    if metal is None:
        return z
    one_hot = np.zeros((len(z), len(METALS)), np.float32)
    one_hot[:, METALS.index(metal)] = 1
    return np.concatenate([z, one_hot], axis=1)


def stack(data, splits, sc):
    x = np.concatenate([transform(data[m][s][0], sc, m) for m in METALS for s in splits])
    y = np.concatenate([data[m][s][1] for m in METALS for s in splits]) * np.float32(TARGET_SCALE)
    return x, y


def network(width_in):
    import torch.nn as nn
    dims, layers = [width_in, *HIDDEN, 141], []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        layers += [nn.BatchNorm1d(b), nn.SiLU(), nn.Dropout(DROPOUT)] if i < len(dims) - 2 else [nn.Softplus()]
    return nn.Sequential(*layers)


def seed_everything(seed):
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loader(x, y, batch, shuffle, seed, workers):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    g = torch.Generator()
    g.manual_seed(seed)
    drop = shuffle and len(x) > batch and len(x) % batch == 1
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=batch, shuffle=shuffle,
                      num_workers=workers, persistent_workers=workers > 0, generator=g if shuffle else None,
                      pin_memory=torch.cuda.is_available(), drop_last=drop)


def mse(model, data, device):
    import torch
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in data:
            p = model(x.to(device, non_blocking=True))
            total += float(((p - y.to(device)) ** 2).sum().cpu())
            count += y.numel()
    return total / count


def predict(model, x, batch, device, workers, seed):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader(x, np.zeros((len(x), 141), np.float32), batch, False, seed, workers):
            out.append(model(xb.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(out) / TARGET_SCALE


def train(model, x, y, batch, epochs, seed, device, workers, val=None, patience=None, label=""):
    """Train for at most `epochs`; with val, keep the state of lowest validation loss (stop after `patience` epochs
    without improvement when given) and return it with its epoch."""
    import copy
    import torch
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    data = loader(x, y, batch, True, seed, workers)
    held = loader(*val, batch, False, seed, workers) if val is not None else None
    best, best_epoch, best_state, stale, t0 = np.inf, epochs, None, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in data:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(xb) - yb) ** 2)
            loss.backward()
            opt.step()
        if held is None:
            continue
        v = mse(model, held, device)
        if v < best:
            best, best_epoch, best_state, stale = v, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if epoch == 1 or epoch % 50 == 0:
            print(json.dumps({"stage": label, "epoch": epoch, "val": v, "best": best, "best_epoch": best_epoch,
                              "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        if patience is not None and stale >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def no_dropout(model):
    import torch.nn as nn
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--omnixas", type=Path, default=DATA / "omnixas")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-epochs", type=int, help="override every stage's epoch limit, for a smoke only")
    p.add_argument("--out", type=Path, default=Path("runs/omnixas_reproduction"))
    args = p.parse_args()
    import torch
    torch.set_num_threads(16)
    torch.set_float32_matmul_precision("high")
    limit = args.max_epochs or MAX_EPOCHS
    tune_limit = args.max_epochs or FINE_TUNE_EPOCHS
    data = released(args.omnixas)
    out = args.out / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "universal").mkdir()
    seed = args.seed
    seed_everything(seed)
    width = data[METALS[0]]["train"][0].shape[1] + len(METALS)

    # the universal model: selection on train with val, refit on train + val
    sel_sc = scaler([data[m]["train"][0] for m in METALS])
    seed_everything(seed)
    universal_sel, universal_epoch = train(network(width), *stack(data, ("train",), sel_sc), UNIVERSAL_BATCH, limit, seed,
                                           args.device, args.workers, val=stack(data, ("val",), sel_sc),
                                           patience=PATIENCE, label="universal selection")
    torch.save(universal_sel.state_dict(), out / "universal" / "selection.pt")
    ref_sc = scaler([data[m][s][0] for m in METALS for s in ("train", "val")])
    seed_everything(seed)
    universal_ref, _ = train(network(width), *stack(data, ("train", "val"), ref_sc), UNIVERSAL_BATCH, universal_epoch,
                             seed, args.device, args.workers, label="universal refit")
    torch.save(universal_ref.state_dict(), out / "universal" / "refit.pt")
    summary = {"seed": seed, "universal_epoch": universal_epoch, "tuned": {}}

    # per metal: fine-tune the selection checkpoint to choose the epoch, then the refit checkpoint for that many epochs
    for m in METALS:
        folder = out / "tuned" / m
        folder.mkdir(parents=True)
        (xt, yt, _), (xv, yv, _), (xe, ye, ids) = (data[m][s] for s in ("train", "val", "test"))
        batch = TUNED_BATCH[m]
        model = network(width)
        model.load_state_dict(torch.load(out / "universal" / "selection.pt", map_location="cpu", weights_only=True))
        seed_everything(seed)
        _, epoch = train(no_dropout(model), transform(xt, sel_sc, m), yt * np.float32(TARGET_SCALE), batch, tune_limit,
                         seed, args.device, args.workers, val=(transform(xv, sel_sc, m), yv * np.float32(TARGET_SCALE)),
                         label=f"{m} tuned selection")
        model = network(width)
        model.load_state_dict(torch.load(out / "universal" / "refit.pt", map_location="cpu", weights_only=True))
        seed_everything(seed)
        x_ref = transform(np.concatenate([xt, xv]), ref_sc, m)
        y_ref = np.concatenate([yt, yv]) * np.float32(TARGET_SCALE)
        model, _ = train(no_dropout(model), x_ref, y_ref, batch, epoch, seed, args.device, args.workers,
                         label=f"{m} tuned refit")
        pred = predict(model, transform(xe, ref_sc, m), batch, args.device, args.workers, seed).astype(np.float32)
        np.savez_compressed(folder / "predictions_evaluation.npz", ids=ids, y_pred=pred, y_true=ye)
        summary["tuned"][m] = {"epoch": epoch, "test_mse": float(np.mean((pred.astype(np.float64) - ye) ** 2))}
        print(json.dumps({m: summary["tuned"][m]}), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
