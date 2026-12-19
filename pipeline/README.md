# Pipeline: remaking the paper's data from scratch

`pixi run paper` rebuilds every number, figure and table from the released source data, the saved outputs of the
steps below. This folder holds those steps, so the source data can be made again from the public records. Each step
is one script with its method in its docstring (`python pipeline/<script>.py --help`). Run them from the repository
root. `XASPECTOR_DATA` (default `data`) is where inputs and products go.

The full run is heavy, about 20,000 CPU core-hours of FEFF10 and a few hundred GPU-hours. The compute column is an
estimate, except the label, descriptor and graph-network times, which the paper's runs recorded. Each step can be checked on
a small case first: `--start/--stop` shards, `--metals`, `--max-epochs`.

## External inputs

- **OmniXAS records** (Kharel et al.): `pixi run fetch-omnixas --structures`, which fetches the Zenodo spectra and
  splits and the Materials Cloud FEFF and VASP inputs into `data/omnixas/` ([DATA.md](../DATA.md)).
- **FEFF10**: github.com/times-software/feff10 at commit `d861cf8b64342e2d63a0aeb62c8b78faca7942c3`. FEFF10 is licensed
  separately and not included. Set `XASPECTOR_FEFF` to its source tarball, its source tree, or a built `bin/Seq`
  folder; from source the scripts build it with gfortran. Every FEFF step first checks that the build reproduces
  FEFF10's own GeCl4 EXAFS example.
- **AI-EXAFS** (Heras et al.), for the from-scratch graph network: fetched from GitHub at commit `f5d7dfa`, or read
  from the tarball named by `XASPECTOR_AIEXAFS`.
- **Measured standards**: NIMS MDR XAFS records and Materials Project structures, fetched by
  `measured/prepare.py` ([measured/README.md](measured/README.md)).
- **Potentials**: each package downloads its own checkpoint (THIRD_PARTY_NOTICES.md).

## Steps

| # | Script | Environment | Makes | Rough compute |
|---|---|---|---|---|
| 1 | `structures.py` | default | `data/structures/`: the periodic structure of every OmniXAS FEFF site (68,681), read from the FEFF inputs | minutes |
| 2 | `exafs_labels.py`, then `--merge` | default + FEFF10 | **`source_data/exafs_labels.npz`**: FEFF10 k²χ(k) of every site and its 9 Å cluster | about 0.3 core-hours per site, 20,000 core-hours in all; shards run on several machines |
| 3 | `graph_network.py sites` | graph | **`source_data/sites.npz`**: the 68,673 sites AI-EXAFS's graph code can build, with split and reduced-training-set membership; `unbuildable.json` | under an hour |
| 4 | `extract_features.py` | gpu / mace / uma | `data/features/<potential>[_untrained_s<seed>]/P9_<metal>.npz`: each potential's frozen per-site feature rows | GPU-hours per potential and weight draw |
| 5 | `descriptor_features.py` | default | `data/features/wacsf/`: the wACSF descriptor rows | about an hour on 32 cores |
| 6 | `train_readout.py` | gpu | **`source_data/predictions/<model>_<region>_<size>.npz`**: the readout MLPs on features, the RDF and the paths, alone or together (every `sevennet*`, `mace*`, `uma*`, `rdf*`, `descriptor*` model), mean over seeds 42, 123, 2026 | minutes to an hour per fit on one GPU; computing the paths of all sites takes about an hour on 32 cores |
| 7 | `graph_network.py train` | graph | **`source_data/predictions/scratch*_<region>_<size>.npz`**: the from-scratch graph network, as published and in the versions of the paper's search (`--layers`, `--paths`, `--setting`; the script's docstring names the versions the paper compares with) | 1 to 3 GPU-hours per fit (H200) |
| 8 | `omnixas_reproduction.py` | gpu | **`source_data/predictions/omnixas_XANES_all.npz`**: OmniXAS's universal model fine-tuned per metal, on its own released features | a few GPU-hours per seed, 3 seeds |
| 9 | `structures.py --theory VASP`, `extract_features.py` on them, `vasp_crossfit.py` | default, gpu | **`source_data/analyses/vasp_crossfit/`**: FEFF against VASP labels, pretrained against untrained features | about a day on one GPU (5 folds × 8 inputs × 2 label sets × 3 seeds) |
| 10 | `measured/` ([README](measured/README.md)) | default, larch, gpu, + FEFF10 | **`source_data/analyses/measured/`**: the models against measured spectra of 98 standards | hours |
| 11 | `exafs_labels.py --self-consistent` | default + FEFF10 | the self-consistent-potential labels of 480 test sites, for **`source_data/analyses/self_consistent/`** | up to 2 × 7,200 s per module per site; a few thousand core-hours |
| 12 | `refinement.py` | gpu + FEFF10 | **`source_data/analyses/refinement/`**: the worked refinement example, one run per material | FEFF10 XANES with self-consistency dominates: hours per material |

Order: 1, 2, 3 (needs 2), then 4 to 8 in any order (6 and 7 need 2 and 3; 8 needs only the OmniXAS record), then 9
to 12. Step 6 for each model of the paper; EXAFS models try four settings of learning rate and dropout at the first
seed and keep the one with the lowest validation error, and the models without potential features take the absorbing
metal as a one-hot code (`--onehot`):

```bash
pixi run -e gpu python pipeline/train_readout.py --region EXAFS --features data/features/sevennet --rdf --paths --size all --workers 32 --out runs/sevennet_rdf_paths_exafs_all
pixi run -e gpu python pipeline/train_readout.py --region XANES --features data/features/sevennet --rdf --size all --out runs/sevennet_rdf_xanes_all
pixi run -e gpu python pipeline/train_readout.py --region EXAFS --features none --rdf --paths --onehot --size tenth --workers 32 --out runs/rdf_paths_exafs_tenth
```

Step 7 for the from-scratch network the paper compares with (EXAFS, all training data):

```bash
pixi run -e graph python pipeline/graph_network.py train --region EXAFS --size all --layers 1 --setting 2 --out runs/scratch_exafs_all
```

Each run's `predictions/seed<seed>_test.npz` files, averaged over the three seeds, make one source-data prediction
file. `source_data/models.json` lists the models the paper reads.

## Environments

`pixi run -e <env> python pipeline/<script>.py`. The potentials pin incompatible dependencies, so each has its own
environment:

- **default** (CPU, SevenNet-Omni): structures, labels, descriptor, measured steps 1, 2 and 5;
- **gpu** (CUDA, SevenNet-Omni): features, readouts, the OmniXAS reproduction, the VASP cross-fit, refinement;
- **mace**, **uma**: features from MACE-MPA-0 and UMA-s 1.1;
- **graph**: AI-EXAFS (PyTorch Geometric, Lightning);
- **larch**: the measured EXAFS reduction (xraylarch).

## What is not here

Some analyses in the paper's source data were made by study scripts that are not ported. Their saved outputs ship
in `source_data/analyses/` and `pixi run paper` reads them from there:

- `finetuning/`, `eighteen_shells/`, `settings/`, `one_mlp_all_metals/`, `vanadium/`, `worst_sites/`;
- `self_consistent/`: step 11 makes the 480 sites' two label sets; the comparison of them was a study script.

`source_data/analyses/index.json` names the study step that made each saved run.

The refinement example's damped self-consistency reruns (for targets whose FEFF10 XANES did not converge) are also
not ported: `refinement.py` counts those targets as failed and reports them in `summary.json`.
