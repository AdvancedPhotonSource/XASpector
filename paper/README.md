# Rebuilding the paper

```bash
hf download AI4Xrays/XASpector-source-data --repo-type dataset --local-dir data   # data/source_data/
pixi run fetch-omnixas                                                            # data/omnixas/ (OmniXAS's Zenodo record)
pixi run paper                                                                    # a few minutes on 8 CPU cores
```

`pixi run paper` runs `paper/reproduce.py`, which runs four steps from the repository root (each can also be run alone):

| Step | Rebuilds | Output (in `paper/build/`, or `$XASPECTOR_BUILD`) |
|---|---|---|
| `paper/claims.py` | every number printed in the main text and the Supplementary Information | `numbers.json` |
| `paper/tables.py` | Table 1 and the Supplementary Tables | `tables/*.tex`, `tables/rows.json` |
| `paper/figures/make_all.py` | Figs. 1 to 6 and S1 | `figures/*.pdf` |
| `paper/check.py` | compares each rebuilt value with the printed one | `differences.md` |

and lists in `inputs_read.txt` every data file the steps opened (the source data hold these, every model's test
predictions and `models.json`: `source_data_files.txt`). No step trains a model: every value comes from the saved test predictions and analysis
outputs in the source data, with the XANES targets read from the OmniXAS record. Contrasts between two models are the
change in mean test error with a 95% interval from 10,000 resamples of the test materials (`xaspector.stats`; a
comparison on a subset of the test sites resamples that subset's own materials).

## What is compared

`expected.csv` holds each quantitative statement of the paper and each cell of its tables (351 rows): its file and
line in the manuscript, the printed value, the entry of `numbers.json` or `tables/rows.json` that rebuilds it, and the
rule by which the rebuilt value is rounded for comparison (`check.py` explains the rules). A row marked "definition
chosen here" turns a statement in words (for example "about 5% on a tenth of the data") into a test; the
note says which test. Table 1 is compared cell by cell, with the shade of each cell. Figures are rebuilt but not
compared by script; see `figures/README.md`.

## Result of the last check (19 Dec 2026)

349 values agree with the manuscript, none differs, and 2 cannot be computed from the release data (C139: OmniXAS's
reproduction within about 5% of the performance its authors report per metal, whose published values are not in the
release data; C158: how many standards were measured at SPring-8, from the database records of the standards).

The figures match the manuscript's files (`figures/README.md`).
