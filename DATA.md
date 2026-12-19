# Data

What the paper used, where each part comes from, and what this release adds. Records published by others are cited
and fetched from their archives, never redistributed here.

## Fetched from their archives

| Data | Record | Used for | Fetched by |
|---|---|---|---|
| OmniXAS FEFF9 and VASP XANES of the Ti to Cu K-edge sites of Materials Project structures, with the released splits and site identifiers (`ml_data.tar.bz2`, `material_id_and_site.tar.bz2`) | Kharel et al., Zenodo, [doi:10.5281/zenodo.14145457](https://doi.org/10.5281/zenodo.14145457) | XANES targets of every model; the VASP comparison | `pixi run fetch-omnixas` |
| OmniXAS calculation inputs (`FEFF.tar.bz2`, `VASP.tar.bz2`), from which the crystal structures are read | Kharel et al., Materials Cloud Archive, [doi:10.24435/materialscloud:85-8x](https://doi.org/10.24435/materialscloud:85-8x) | structures of the sites; frozen features; RDF; FEFF10 EXAFS inputs | `pixi run fetch-omnixas --structures` |
| Measured Ti, Fe, Co, Ni and Cu K-edge spectra of reference standards | XAFS database of the Materials Data Repository (NIMS), [doi:10.48505/nims.1447](https://doi.org/10.48505/nims.1447) | the measured comparison | `pipeline/measured/` (README there) |

The checksums the archives published when the paper's data were downloaded (June 2026) are checked on every fetch
(`pipeline/fetch_omnixas.py`).

## Released with this code, on Hugging Face

| Repository | Contents | Licence of contents |
|---|---|---|
| [AI4Xrays/XASpector](https://huggingface.co/AI4Xrays/XASpector) (model) | the trained MLPs of the model (XANES: each potential's features with the RDF; EXAFS: with the RDF and the paths; three seeds each) and the three untrained MACE-MPA-0 states (see [MODEL_CARD.md](MODEL_CARD.md)); download into `weights/` | BSD, as the code (LICENSE.txt) |
| [AI4Xrays/XASpector-source-data](https://huggingface.co/datasets/AI4Xrays/XASpector-source-data) (dataset) | `source_data/`: `sites.npz` (every site's metal, material, split and membership of the reduced training set); `exafs_labels.npz` (our FEFF10 k^2 chi(k) of all 68,681 sites of the OmniXAS release, of which the paper uses 68,673 (see Sites and splits), with the atoms within 9 angstrom of each site, from the 10 angstrom cluster FEFF10 was given); `models.json` (what each model name means); `predictions/` (the three-seed mean test predictions of every model in the paper, and in `predictions/single/` each training run's, for the comparisons of single models); `analyses/` (the saved outputs of the paper's other analyses: fine-tuning, self-consistent potentials, 18 shells, one MLP for all metals, settings, the from-scratch network's search, the paths' breakdown, measured standards, VASP cross-fit, refinement, worst sites). The files `pixi run paper` reads and every model's test predictions, listed in `paper/source_data_files.txt`; download into `data/` | BSD, as the code (LICENSE.txt) |

### Model codes inside `analyses/`

`predictions/` names each model in words (`sevennet_rdf_paths_EXAFS_all.npz`: SevenNet-Omni features with the RDF and
the paths, EXAFS, all training data; `models.json` lists them all). The folders under `analyses/` keep the names and time-stamped run folders the study wrote,
because the saved provenance of some analyses points to them (a run is named there by its time stamp alone); their model codes are:

| Code | Model |
|---|---|
| `B`, `B_M`, `B_U` | features alone: SevenNet-Omni, MACE-MPA-0, UMA-s 1.1 |
| `B_D`, `B_D_M`, `B_D_U` | each potential's features with the RDF (the XANES model) |
| a suffix `_K` (`B_D_K`, `D_K`, ...) | the same inputs with the paths (`B_D_K`, `B_D_M_K`, `B_D_U_K`: the EXAFS model) |
| a suffix `_pm` | a fit of the paths' analyses, in which every EXAFS model was trained the same way |
| `B0`, `B0_D` (suffix `_s43`, `_s44`: seeds 43 and 44) | untrained features, alone or with the RDF |
| `D`, `B_C` | the RDF alone; SevenNet-Omni features with a broadened RDF |
| `W`, `W_D` | the hand-built descriptor, alone or with the RDF |
| `A`, `A_L`, `A_K` | the from-scratch graph network (AI-EXAFS's recipe): published configuration, with one further layer, with the paths |
| `B_r` | features alone, refitted beside `B_D` in the same run |
| `M`, `F` | the measured standards' references: the mean of an element's other standards, and FEFF10 on the standard's structure |
| a suffix `_R` | a column of errors |
| `P9`, `P9f` (18 shells; one MLP for all metals) | SevenNet-Omni features without the RDF, averaged in the four shells or in 18 overlapping shells (Supplementary Note 2); a suffix `J`: one MLP for all metals in place of one per metal |
| `A_L2`, `A_n` (the from-scratch network's search; settings) | the from-scratch network with two further layers (EXAFS); trained on the 141 points of the XANES |
| `P5`, `G_s`, `T`, `B_t` and other codes in a scoring's list of predictors | settings of the study that the paper does not use |

The scorings of the measured standards first fit back spectra made with known calibration parameters; every recovery
passes (`recovery_passed`). In `analyses/measured_paths/measured_exafs_score_paths/summary.json` the per-model records
`known_answer_ii_a23` also note in which direction a positive edge shift moves the oscillations, a description the
scoring does not use, which is why their `passed` reads false.

The source data hold no OmniXAS spectrum: `pixi run paper` reads the XANES targets from the fetched Zenodo record.
The FEFF10 EXAFS were simulated for this study from the OmniXAS structures with pymatgen's FEFF inputs, the amplitude
reduction factors of AI-EXAFS and non-self-consistent potentials, without Debye-Waller factors
(`pipeline/exafs_labels.py`).

## Sites and splits

68,673 sites of the 68,681 in the OmniXAS release (eight could not be built from the published inputs) keep the
released split of each metal; the reduced training set holds the training sites of the first tenth of each metal's
training materials in a fixed hash order (`xaspector.data.tenth`). Test: 6,854 sites in 5,005 materials.
