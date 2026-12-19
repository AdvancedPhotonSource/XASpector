# The paper's figures

```bash
XASPECTOR_DATA=data python paper/figures/make_all.py          # every figure, into paper/build/figures/
XASPECTOR_DATA=data python paper/figures/make_all.py fig2     # one figure (or python paper/figures/fig2_predictions.py)
```

Each script reads the released source data through `paper/data.py` and writes `<name>.pdf` (named by its number in the
paper: fig1 to fig6, figS1), a PNG to look at, and `<name>.numbers.json` with the numbers it plots. Every contrast drawn is
computed from the per-site test predictions with `data.compare` (D(X, Y) = mean error of X / mean error of Y − 1,
95% interval from 10,000 resamples of test materials); the measured-standard and refinement panels read the saved
analyses named below. Needs, beyond the pixi environment: `rsvg-convert` (librsvg) for Fig. 1, and the Lato typeface
for the house style (without it matplotlib falls back to its default font).

## Figure → script → inputs

The scripts name models as the study did; `sitedata.NAMES` maps each name to its entry of `source_data/models.json`
(B_D: SevenNet-Omni features with the RDF, `sevennet_rdf`; B_D_K: with the RDF and the paths, `sevennet_rdf_paths`;
_M and _U: MACE-MPA-0 and UMA-s 1.1; B0: untrained weights; D: the RDF alone; W_D: the wACSFs with the RDF; A_L: the
from-scratch network compared with, `scratch`). Every model's predictions are the three-seed means of
`predictions/<model>_<region>_<size>.npz`.

| Paper | File | Script | Reads |
|---|---|---|---|
| Fig. 1 | fig1.pdf | fig1_paths.py | sevennet_rdf (XANES), sevennet_rdf_paths (EXAFS) and labels of hematite's site mp-19770_000; its cluster (RDF in four weightings, EXAFS path input from `xaspector.paths`); `fig1_paths.template.svg`; render `fig1_hematite` |
| Fig. 2 | fig2.pdf | fig2_predictions.py | a–e: scratch, sevennet_rdf (XANES) and sevennet_rdf_paths (EXAFS); f: each potential's features alone and with the RDF (and the paths on EXAFS), descriptor_rdf(_paths) and rdf(_paths) against scratch, all and tenth; renders `fig2_<site>` |
| Fig. 3 | fig3.pdf | fig3_exafs.py | sevennet, sevennet_broad_rdf, sevennet_rdf, sevennet_rdf_paths, rdf, rdf_paths, scratch (EXAFS), all; XANES means of four of them for the numbers file |
| Fig. 4 | fig4.pdf | fig4_pretraining.py | a: `<p>_rdf` and `<p>_rdf_untrained42` (XANES) for the site rule, the SevenNet-Omni pair drawn; b: `<p>` against `<p>_untrained{42,43,44}`, and `<p>_rdf` (XANES) or `<p>_rdf_paths` (EXAFS) against their untrained draws, all; c, d: SevenNet-Omni's pairs per window; renders `fig4_<site>` |
| Fig. 5 | fig5.pdf | fig5_refinement.py | `analyses/refinement/20261122T045903Z/worked_example` (summary.json, recovery.csv, arrays.npz); `analyses/refinement/20261122T224241Z/hematite_bond_symmetric/targets.json`; `analyses/refinement_paths` (EXAFS model curves and recoveries of sevennet_rdf_paths) |
| Fig. 6 | fig6.pdf | fig6_measured.py | a: summaries of `analyses/measured/20261101T203327Z/measured_xanes_score_v6` (matched population, primary group) and `analyses/measured_paths/measured_exafs_score_paths` (primary group); b: sevennet and sevennet_rdf_paths (EXAFS) on the Ti, Fe, Co, Ni, Cu test sites, and the standards' predictions `analyses/measured_paths/predict_standards_paths/{B_r,B_D_K}` against `analyses/measured/20261023T145725Z/standards_exafs_feff/feff.npz`, on the sites of the primary standards (means over sites); c: both scorings' standards.csv |
| Fig. S1 | figS1.pdf | figS1_exafs_examples.py | scratch, sevennet_rdf_paths (EXAFS); clusters of the picked sites |

The Supplement's tables are written by `paper/tables.py`.

Site picks are rules in the scripts (`pick_sites`, `pick_site`, `pick_examples`), not typed names. Where the text
next to a pick is a description (the material of a Fig. 2, 3 or 4 site), it is keyed by the site, so a different pick
stops the build rather than mislabel it. The measured figure has no row of examples: the example rule fixed before
the result selects fewer than three elements, which the script checks.

## Structure renders

`renders/` holds the Pretty Crystal renders the figures place (`<id>.png`, `<id>.json` with the projection and the
element colours, `<id>.job.json` with the atoms and style rendered): `fig1_hematite`, the three Fig. 2 sites and the
eight Fig. 4 sites, rendered with Pretty Crystal (commit f00d21d) from the same clusters `data.cluster` returns. A
render is reused when its job holds the same atoms, colours and view, with the interatomic distances equal to
1e-4 angstrom. A rule that picks a site without a render stops with a message naming it; with
`XASPECTOR_PRETTY_CRYSTAL_PY` set to Pretty Crystal's Python, `render.py` renders it.

## Checked against the manuscript

Built from the released source data, the figures match the manuscript's files when both are rasterized at 110 dpi:
Figs. 1, 3, 5, 6 and S1 pixel for pixel, Figs. 2 and 4 except for sub-pixel differences inside the structure insets
(0.1% and 0.4% of pixels).
