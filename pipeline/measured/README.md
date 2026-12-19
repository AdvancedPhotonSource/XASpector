# Measured standards

These scripts compare the models with measured K-edge spectra of reference compounds. The spectra come from the NIMS
Materials Data Repository (MDR) XAFS collection, and the 98 compounds are listed in `panel.yaml`. The scripts run in
this order, from the repository root, with `XASPECTOR_DATA` (default `data`) holding the OmniXAS record and the source
data:

| Step | Command | Environment | Makes |
|---|---|---|---|
| 1 | `python pipeline/measured/prepare.py` | default | `data/measured/`: normalized XANES, raw scans, structures |
| 2 | `XASPECTOR_FEFF=<FEFF10> python pipeline/measured/standards_feff.py` | default + FEFF10 | `standards_feff/`: FEFF10 EXAFS of every absorbing site, and each standard's group (absent from OmniXAS, in its test split only, or in its training or validation split) |
| 3 | `pixi run -e larch python pipeline/measured/reduce_exafs.py` | larch | `reduced/`: measured chi(k), and which standards can be compared in EXAFS |
| 4 | `pipeline/measured/predict_standards.py --region <XANES\|EXAFS> --name <model> --models <seed folders> --potential <...>`, once per model | gpu (or default on CPU) | `predictions/<REGION>/<model>/` |
| 5 | `python pipeline/measured/score_exafs.py` and `python pipeline/measured/score_xanes.py` | default | `score_exafs/`, `score_xanes/`: errors after the calibration, and contrasts with 95% intervals |

Step 4 for the paper's models:

```bash
# EXAFS: SevenNet-Omni features alone (B), with the RDF (B_D), and the RDF alone (D)
pixi run -e gpu python pipeline/measured/predict_standards.py --region EXAFS --name B   --models <features-only EXAFS models> --potential sevennet
pixi run -e gpu python pipeline/measured/predict_standards.py --region EXAFS --name B_D --models weights/sevennet/EXAFS --potential sevennet
pixi run -e gpu python pipeline/measured/predict_standards.py --region EXAFS --name D   --models <rdf-only EXAFS models> --potential none
# XANES: pretrained (B_D) and untrained seed-42 (B0_D) SevenNet-Omni features, each with the RDF
pixi run -e gpu python pipeline/measured/predict_standards.py --region XANES --name B_D  --models weights/sevennet/XANES --potential sevennet
pixi run -e gpu python pipeline/measured/predict_standards.py --region XANES --name B0_D --models <untrained-42 XANES models> --potential sevennet --weights untrained --seed 42
```

The model folders are either the released weights (`weights/sevennet/{XANES,EXAFS}`, SevenNet-Omni features with the
RDF) or the `models/` folders that `pipeline/train_readout.py` writes; the other models are trained with it first, for
example `--region EXAFS --features data/features/sevennet` for B and `--features none --rdf` for D.

## How the measured records are fetched

`prepare.py` downloads each compound's MDR archive from `https://mdr.nims.go.jp/datasets/<record_id>.zip`; the record
ids are in `panel.yaml`. It keeps the archives under `data/measured/archives/` and does not download them again on a
rerun. The structures come from the Materials Project's OPTIMADE endpoint (`https://optimade.materialsproject.org`),
one query per compound by its Materials Project id, kept under `data/measured/optimade/`. Neither service needs a key.
The records are cited, not redistributed: the release ships `panel.yaml` (record id, compound, Materials Project id,
space group, edge energy), not the spectra.

## Compute

Rough figures, not timed again for the release. Step 2 runs FEFF10 once per absorbing site of the 98 compounds (one
site per symmetry orbit), minutes per run, so an hour or two with 8 workers. Steps 3 and 5 take minutes on a laptop;
step 5 draws 10,000 resamples of clusters per contrast. Step 4 runs the potential once per structure: minutes on a GPU.
