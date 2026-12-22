# Model card: XASpector 1.0.0

## What it is

XASpector predicts the simulated K-edge XANES and EXAFS of a transition-metal site (Ti, V, Cr, Mn, Fe, Co, Ni, Cu)
in a crystal. A foundation interatomic potential, with its weights frozen, gives every atom a feature vector; the
site is described by the absorber's own features, the mean features of the atoms in shells 0-3, 3-5, 5-7 and 7-9
angstrom around it, and the number of atoms in each shell, reduced to 256 principal components, together with the
absorber's radial distribution function (RDF: Gaussians of standard deviation 0.02 angstrom at every neighbor distance
to 9 angstrom, unweighted and weighted by atomic number, electronegativity and covalent radius). For EXAFS the input
also holds the site's summed multiple-scattering paths (`xaspector.paths`): the paths through two neighbours with a
half path length up to 8.5 angstrom, except those weaker than 0.5% of the site's strongest single-scattering path, of three kinds (absorber, i, j, absorber; absorber, i, j, i, absorber;
absorber, i, absorber, j, absorber), each weighted by a plane-wave estimate of its amplitude from the atomic numbers,
the scattering angles and the leg lengths, and summed by kind as k sin(2kR) and k cos(2kR) on 0.1 to 12 per angstrom.
The paths are computed from the structure alone; no FEFF quantity enters. A multilayer perceptron (MLP; hidden layers
500, 500, 550) maps the input to the spectrum. The MLP is the only trained part, one for XANES and one for EXAFS, each
serving all eight metals.

Released weights ([huggingface.co/AI4Xrays/XASpector](https://huggingface.co/AI4Xrays/XASpector), downloaded into
`weights/`): XANES, each potential's features with the RDF (learning rate 2.2819e-3, no dropout); EXAFS, each
potential's features with the RDF and the paths (learning rate 7e-4, no dropout, the best of four settings on the
validation sites).

| Folder | Potential (frozen) | Region | Output |
|---|---|---|---|
| `weights/sevennet/{XANES,EXAFS}/seed{42,123,2026}/` | SevenNet-Omni (`sevenn` 0.13.0, "7net-omni", MPA head) | XANES, EXAFS | three training seeds, averaged |
| `weights/mace/{XANES,EXAFS}/seed{...}/` | MACE-MPA-0 (`mace-torch` 0.3.16, "medium-mpa-0", float32) | XANES, EXAFS | as above |
| `weights/uma/{XANES,EXAFS}/seed{...}/` | UMA-s 1.1 (`fairchem-core` 2.23.0, "uma-s-1p1", task omat) | XANES, EXAFS | as above |
| `weights/untrained/mace_seed{42,43,44}.pt` | MACE-MPA-0 architecture at random initialization | (controls) | the paper's three untrained draws |

Each fit folder holds `weights.pt` (MLP state), `transform.npz` (input standardization and principal components,
fitted on the training sites) and `fit.json` (per-metal target scaling and training record). The potentials' own
checkpoints are not included: each package downloads its own, under its own licence (THIRD_PARTY_NOTICES.md).

Outputs: XANES on 141 points spaced 0.25 eV from each metal's grid start (`xaspector.constants.xanes_energy`), on
FEFF9's absorption scale as released by OmniXAS (arbitrary units, not edge-step normalized); EXAFS as k^2 chi(k) on
240 points from 0.05 to 12 per angstrom (`xaspector.constants.K_GRID`).

## Training data

The sites of the OmniXAS release (Kharel et al.; DATA.md): 68,673 Ti to Cu K-edge sites in Materials Project
structures, all oxides, with the released split of each metal (training 54,964 sites). XANES targets: OmniXAS's FEFF9
spectra. EXAFS targets: our FEFF10 spectra of the same structures, with non-self-consistent potentials and no
Debye-Waller factor. Every model was trained on the training split and stopped early on the validation split; the
6,854 test sites (5,005 materials) were used for evaluation, and the range and kinds of path of the EXAFS input were
chosen from FEFF's path decomposition of 475 of them (Supplementary Information). The paper repeats the main
comparison on the test materials with no site in training or validation.

## Performance

The paper reports each model's mean test error, epsilon = sum (y - y_hat)^2 / sum y^2 averaged over the test sites,
relative to a graph network trained from scratch on the same data, in the version with the lowest validation error
(Fig. 2f and Table 1): 10 to 15% lower on XANES with the RDF and 19 to 22% lower on EXAFS with the RDF and the paths
for the three potentials; with a tenth of the training data, 17 to 21% lower on XANES and 19 to 21% lower on EXAFS.
`pixi run paper` recomputes these from the released test predictions (paper/README.md).

## Limits

- Simulated spectra only. On measured spectra of reference standards the XANES transfers after a calibration fitted
  on other standards of the same element, the EXAFS does not yet (the paper, Transfer to measured spectra).
- Training structures are oxides. Errors are larger for chemistry absent from training (for example, oxygen-free
  compounds), and the EXAFS targets have no thermal disorder.
- K edges of Ti to Cu only; static crystal structures; no self-consistent potentials in the EXAFS targets.
- XANES on a 35 eV window that begins below the edge, too short for edge-step normalization.

## Reproducing the weights

`pipeline/extract_features.py` then `pipeline/train_readout.py` (pipeline/README.md). A refit on another GPU or
library version agrees with the released fit to run-to-run variation, not bit for bit. `pipeline/train_readout.py
--paths` adds the paths; for EXAFS it tries the four settings of learning rate and dropout at the first seed and keeps
the one with the lowest mean validation error. Two of the paper's readouts without the paths, refitted from scratch
(seed 42, a tenth of the training data, on an H200 with torch 2.9.1), had test errors within 0.5% of the saved fits'
(EXAFS, SevenNet-Omni with the RDF: 0.3466 against 0.3474; XANES, the RDF alone: 0.01318 against 0.01313).

## Licence and citation

The weights are released under the code's BSD licence (LICENSE.txt). Please cite the paper (CITATION.cff): X. Yin,
N. Andrejevic, J. Huang, S. Kelly and M. Cherukara, *What Do Foundation Potentials Know About XANES and EXAFS?*,
[arXiv:2612.32636](https://arxiv.org/abs/2612.32636).
