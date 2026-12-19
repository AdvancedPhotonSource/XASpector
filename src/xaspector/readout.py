"""The trained part of the model: input transform, target scaling and a multilayer perceptron (MLP).

Input transform, fitted on the training sites only: the potential-feature rows are standardized, reduced to 256
principal components (randomized PCA, fixed seed) and the scores standardized; the RDF columns are standardized
without reduction and appended, followed by the multiple-scattering path columns (xaspector.paths) where a fit has
them. Path columns are standardized one by one (k-space signal) or with one scale per kind of path (R-space peaks,
which few sites fill at short distances), and each is then held within the range the training sites take. A fit may
end its input with the absorbing metal as one-hot columns (a control of the paper's supplement). Targets are scaled per metal to [0.1, 0.9] with the training sites' minimum and
maximum. The MLP has hidden layers of 500, 500 and 550 units with batch normalization and SiLU, and a sigmoid
output; a fit may add dropout after each hidden layer. It is trained with Adam (learning rate 2.2819e-3 or 7e-4,
batches of 32) on the square root of the relative squared
error of each batch, for at most 1,000 epochs, stopping after 50 without a lower validation loss and keeping the best.

A fit is saved as a folder: weights.pt, transform.npz and fit.json (with the per-metal target bounds).
"""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np

from .constants import (BATCH_SIZE, HIDDEN, LEARNING_RATE, MAX_EPOCHS, PATIENCE, PCA_RANK, PCA_SEED, TARGET_HI,
                        TARGET_LO)


def network(width_in: int, width_out: int, dropout: float = 0.0):
    import torch.nn as nn
    dims, layers = [width_in, *HIDDEN], []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.SiLU(), *([nn.Dropout(dropout)] if dropout > 0 else [])]
    layers += [nn.Linear(dims[-1], width_out), nn.Sigmoid()]
    return nn.Sequential(*layers)


def batch_loss(y_hat, y):
    """Square root of the relative squared error over a batch."""
    import torch
    return torch.sqrt(torch.sum(torch.square(y - y_hat)) / torch.sum(torch.square(y)))


def site_error(y, y_pred) -> np.ndarray:
    """The paper's error of each site: sum((y - y_pred)^2) / sum(y^2) over the points of its spectrum."""
    y, y_pred = np.asarray(y, np.float64), np.asarray(y_pred, np.float64)
    return np.sum((y - y_pred) ** 2, axis=-1) / np.sum(y ** 2, axis=-1)


# --- transforms ------------------------------------------------------------------------------------------------------

def fit_transform(features=None, rdf=None, train=None, paths=None, path_kind_blocks: int = 0, metals=None) -> dict:
    """The input transform fitted on the training rows (indices train) of the raw features, RDF rows and path rows.
    path_kind_blocks: 0 standardizes each path column alone (k-space signal); n > 0 splits the path columns into n
    equal blocks (one per kind of path) with one scale each, the root mean square of the standard deviations of the
    columns some training site fills. metals given: the absorbing metal is appended as one-hot columns."""
    transform = {}
    if features is not None:
        from sklearn.decomposition import PCA
        x = np.asarray(features, np.float64)
        mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
        scale[scale < 1e-12] = 1.0
        rank = min(PCA_RANK, x.shape[1], len(train) - 1)
        pca = PCA(n_components=rank, svd_solver="randomized" if rank < x.shape[1] else "full",
                  random_state=PCA_SEED).fit((x[train] - mean) / scale)
        scores = pca.transform((x[train] - mean) / scale)
        s_scale = scores.std(axis=0)
        s_scale[s_scale < 1e-12] = 1.0
        transform.update(mean=mean, scale=scale, pca_mean=pca.mean_, components=pca.components_,
                         score_mean=scores.mean(axis=0), score_scale=s_scale)
    blocks = [np.asarray(b, np.float64) for b in (rdf, paths) if b is not None]
    if blocks:
        c = np.concatenate(blocks, axis=1)
        c_mean, c_scale = c[train].mean(axis=0), c[train].std(axis=0)
        start = c.shape[1] - (0 if paths is None else np.shape(paths)[1])
        if paths is not None and path_kind_blocks:
            size = (c.shape[1] - start) // path_kind_blocks
            for a in range(start, c.shape[1], size):
                filled = c_scale[a:a + size] > 1e-12
                if filled.any():
                    c_scale[a:a + size] = np.sqrt(np.mean(c_scale[a:a + size][filled] ** 2))
        c_scale[c_scale <= 1e-12] = 1.0
        transform.update(channel_mean=c_mean, channel_scale=c_scale)
        if paths is not None:  # every path column held within its training range; the RDF's columns are not
            z = (c[train, start:] - c_mean[start:]) / c_scale[start:]
            lo, hi = np.full(c.shape[1], -np.inf), np.full(c.shape[1], np.inf)
            lo[start:], hi[start:] = z.min(axis=0), z.max(axis=0)
            transform.update(channel_lo=lo, channel_hi=hi)
    if metals is not None:
        transform["onehot_metals"] = np.unique(np.asarray(metals).astype(str))
    return transform


def onehot(metals, known) -> np.ndarray:
    """The absorbing metal of each site as 0/1 columns, one per metal in known."""
    metals = np.asarray(metals).astype(str)
    if not np.isin(metals, known).all():
        raise ValueError(f"metals {sorted(set(metals) - set(np.asarray(known).tolist()))} have no one-hot column")
    return (metals[:, None] == np.asarray(known).astype(str)[None, :]).astype(np.float64)


def apply_transform(transform: dict, features=None, rdf=None, paths=None, metals=None) -> np.ndarray:
    parts = []
    if "components" in transform:
        z = ((np.asarray(features, np.float64) - transform["mean"]) / transform["scale"]
             - transform["pca_mean"]) @ transform["components"].T
        parts.append((z - transform["score_mean"]) / transform["score_scale"])
    if "channel_mean" in transform:
        c = np.concatenate([np.asarray(b, np.float64) for b in (rdf, paths) if b is not None], axis=1)
        if c.shape[1] != len(transform["channel_mean"]):
            raise ValueError(f"{c.shape[1]} RDF and path columns given; the fit has {len(transform['channel_mean'])}")
        z = (c - transform["channel_mean"]) / transform["channel_scale"]
        if "channel_cap" in transform:
            z = np.clip(z, -transform["channel_cap"], transform["channel_cap"])
        if "channel_lo" in transform:
            z = np.clip(z, transform["channel_lo"], transform["channel_hi"])
        parts.append(z)
    if "onehot_metals" in transform:
        parts.append(onehot(metals, transform["onehot_metals"]))
    return np.concatenate(parts, axis=1)


class TargetScaler:
    """Per metal, the training minimum and maximum over all spectra and points mapped to [0.1, 0.9]."""

    def __init__(self, bounds: dict):
        self.bounds = {m: (float(lo), float(hi)) for m, (lo, hi) in bounds.items()}

    @classmethod
    def fit(cls, metals, y):
        metals = np.asarray(metals)
        return cls({m: (y[metals == m].min(), y[metals == m].max()) for m in np.unique(metals)})

    def _lo_hi(self, metals):
        lo = np.array([self.bounds[m][0] for m in metals])[:, None]
        hi = np.array([self.bounds[m][1] for m in metals])[:, None]
        return lo, hi

    def transform(self, metals, y):
        lo, hi = self._lo_hi(metals)
        return TARGET_LO + (y - lo) * (TARGET_HI - TARGET_LO) / (hi - lo)

    def inverse(self, metals, scaled):
        lo, hi = self._lo_hi(metals)
        return (scaled - TARGET_LO) * (hi - lo) / (TARGET_HI - TARGET_LO) + lo


# --- training and prediction -----------------------------------------------------------------------------------------

def fit(x_train, y_train, x_val, y_val, seed: int, device="cpu", max_epochs: int = MAX_EPOCHS, lr: float = LEARNING_RATE,
        dropout: float = 0.0):
    """Train one MLP on transformed inputs and scaled targets; returns (model, best validation loss, best epoch)."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = network(x_train.shape[1], y_train.shape[1], dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    as_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    xt, yt, xv, yv = as_t(x_train), as_t(y_train), as_t(x_val), as_t(y_val)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_epoch, since = np.inf, None, -1, 0
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(xt), generator=generator).to(device)
        diverged = False
        for start in range(0, len(xt), BATCH_SIZE):
            rows = order[start:start + BATCH_SIZE]
            if len(rows) < 2:
                continue  # batch normalization needs two rows
            loss = batch_loss(model(xt[rows]), yt[rows])
            if not torch.isfinite(loss):
                diverged = True
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(np.mean([float(batch_loss(model(xv[s:s + BATCH_SIZE]), yv[s:s + BATCH_SIZE]))
                                 for s in range(0, len(xv), BATCH_SIZE)]))
        if diverged or not np.isfinite(val):
            warnings.warn(f"Training diverged at epoch {epoch} (seed {seed}); keeping the best epoch before it, {best_epoch}")
            break
        if val < best:
            best, best_epoch, since = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"Training diverged before any finite validation loss (seed {seed})")
    model.load_state_dict(best_state)
    return model.eval(), best, best_epoch


def save(folder, model, transform: dict, scaler: TargetScaler, dropout: float = 0.0, **info):
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "weights.pt")
    np.savez(folder / "transform.npz", **transform)
    width_in = int(model[0].in_features)
    width_out = int([m for m in model if hasattr(m, "out_features")][-1].out_features)
    (folder / "fit.json").write_text(json.dumps({"width_in": width_in, "width_out": width_out, "dropout": dropout,
                                                 "target_bounds": scaler.bounds, **info}) + "\n")


class Readout:
    """One saved fit: predicts de-scaled spectra from raw feature rows, RDF rows and path rows."""

    def __init__(self, folder, device: str = "cpu"):
        import torch
        folder = Path(folder)
        with np.load(folder / "transform.npz", allow_pickle=False) as data:
            self.transform = {k: data[k] for k in data.files}
        self.fit_info = json.loads((folder / "fit.json").read_text())
        self.scaler = TargetScaler(self.fit_info["target_bounds"])
        self.device = device
        self.model = network(self.fit_info["width_in"], self.fit_info["width_out"],
                             float(self.fit_info.get("dropout", 0.0))).to(device)
        self.model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
        self.model.eval()

    @property
    def uses_features(self) -> bool:
        return "components" in self.transform

    @property
    def uses_rdf(self) -> bool:
        return "channel_mean" in self.transform

    @property
    def path_columns(self) -> int:
        """The number of path columns the fit takes (0 without paths)."""
        if "channel_lo" not in self.transform:
            return 0
        return int(np.isfinite(self.transform["channel_lo"]).sum())

    def predict(self, metals, features=None, rdf=None, paths=None) -> np.ndarray:
        import torch
        z = apply_transform(self.transform, features, rdf, paths, metals)
        with torch.no_grad():
            scaled = self.model(torch.tensor(z, dtype=torch.float32, device=self.device)).cpu().numpy()
        return self.scaler.inverse(list(metals), scaled.astype(np.float64))
