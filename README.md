# XASpector

XASpector predicts the simulated K-edge XANES and EXAFS of a metal site (Ti to Cu) in a crystal from the frozen
features of a foundation interatomic potential (SevenNet-Omni, MACE-MPA-0 or UMA-s 1.1), the radial distribution
function (RDF) of the absorbing atom and, for EXAFS, its summed multiple-scattering paths. A small trained network
(MLP) reads them. This repository holds the model, the code that made the paper's data, and one command that rebuilds
the paper's numbers, figures and tables; the trained weights and the paper's source data are on Hugging Face:

> X. Yin, N. Andrejevic, J. Huang, S. Kelly and M. Cherukara, *What Do Foundation Potentials Know About XANES and
> EXAFS?*
> arXiv:XXXX.XXXXX, https://arxiv.org/abs/XXXX.XXXXX

| Release | Where |
|---|---|
| Trained weights | [huggingface.co/AI4Xrays/XASpector](https://huggingface.co/AI4Xrays/XASpector) ([MODEL_CARD.md](MODEL_CARD.md)) |
| Source data: our FEFF10 EXAFS of every site, the test predictions of every model, the analysis outputs | [huggingface.co/datasets/AI4Xrays/XASpector-source-data](https://huggingface.co/datasets/AI4Xrays/XASpector-source-data) ([DATA.md](DATA.md)) |

## Install

Linux, with [pixi](https://pixi.sh) (environments are locked in `pixi.lock`):

```bash
git clone https://github.com/AdvancedPhotonSource/XASpector.git xaspector && cd xaspector
pixi install                 # CPU, with SevenNet-Omni
pixi install -e gpu          # CUDA 12, with SevenNet-Omni
```

Other environments: `mace` (MACE-MPA-0 with torch 2.5.1, as the paper ran it: CPU, or a GPU up to the Hopper generation, since torch 2.5.1 has no Blackwell kernels; MACE and SevenNet need different e3nn versions), `uma`
(UMA-s 1.1 through fairchem, GPU), `graph` (the from-scratch graph network), `larch` (measured EXAFS reduction).

With pip, in a fresh Python 3.11 environment (one environment per potential):

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu     # or .../whl/cu128 for CUDA
pip install ".[sevennet,test]"
# MACE: torch==2.5.1 (index .../whl/cpu or .../whl/cu121), then ".[mace,test]"; UMA: Python 3.12, ".[uma,test]"
```

UMA's weights are gated on Hugging Face: accept the UMA licence there and run `hf auth login` before using it.

Then download the released weights into `weights/` at the repository root (with the Hugging Face command line,
`pip install huggingface_hub`, or with `git clone` and Git LFS) and check the installation:

```bash
hf download AI4Xrays/XASpector --local-dir weights
pixi run test                # known answer: one test site per metal, structure -> spectrum, against the paper's fits
```

In a pip environment, run `pytest -q tests` in place of `pixi run test`.

## Predict

```python
from pymatgen.core import Structure
from xaspector.model import SpectrumModel
from xaspector.constants import K_GRID, xanes_energy

structure = Structure.from_file("Fe2O3.cif")                # any structure file of your own
model = SpectrumModel("weights", potential="sevennet")    # or "mace", "uma" in their environments
xanes = model.predict(structure, [0], "XANES")             # [0]: the absorbing sites' indices; [1, 141] on xanes_energy("Fe"), arbitrary units
exafs = model.predict(structure, [0], "EXAFS")             # [1, 240] k^2 chi(k) on K_GRID (0.05 to 12 per angstrom)
```

The EXAFS model computes the site's multiple-scattering paths from the structure (`xaspector.paths`); no FEFF run is
needed. Read the model card before using predictions: the model was trained on simulated spectra of oxides, without
thermal disorder.

## Reproduce the paper

```bash
hf download AI4Xrays/XASpector-source-data --repo-type dataset --local-dir data    # data/source_data/
pixi run fetch-omnixas       # the OmniXAS spectra, from their Zenodo record (160 MB), into data/omnixas/
pixi run paper               # the paper's numbers, figures and tables, from the released source data
```

`pixi run paper` writes `paper/build/` and compares each rebuilt value with the paper's
([paper/README.md](paper/README.md)). The source data hold the files the rebuild reads and the test predictions of every
model (`paper/source_data_files.txt`).

The source data are the saved test predictions of every model in the paper and the analyses built on them. To make
them again from scratch, run the pipeline ([pipeline/README.md](pipeline/README.md)): structures and labels, frozen
features, the readout and comparison models, the measured standards and the refinement example.

## Layout

- `src/xaspector/`: the model (`potentials`, `features`, `paths`, `readout`, `model`), the descriptor, data loaders and
  statistics.
- `pipeline/`: the steps that made the paper's data, each a script.
- `paper/`: the rebuild of the paper's numbers, figures and tables.
- `tests/`: the known-answer check and the graph network's test.
- `REVIEW.md`: what a wrong result looks like here, for anyone reviewing a change.

## Licence and citation

XASpector is distributed under the BSD licence in [LICENSE.txt](LICENSE.txt); the released weights and source data
are under the same licence. Cite the paper ([CITATION.cff](CITATION.cff)). Third-party software and data are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [DATA.md](DATA.md).
