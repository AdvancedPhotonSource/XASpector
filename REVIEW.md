# Reviewing XASpector

What a wrong result looks like here, for anyone reviewing a change:

- **A paper number that passes for the wrong reason.** `paper/check.py` compares rebuilt values with the printed ones
  by the rule in `paper/expected.csv`. A statement in words is turned into a test there ("definition chosen here");
  check that the test says what the sentence says. Percentages printed as magnitudes (`abspct`) must be decreases.
- **Models scored on different sites.** Every contrast compares two models on the same test sites, resampled by
  test material (`xaspector.stats`); a site dropped for one model must be dropped for both, or the contrast refused.
- **Leakage.** The split is OmniXAS's, made separately for each metal: a material can have a test site of one metal
  and a training site of another, and the readout is trained on all metals together. The paper reports the main
  comparison again on the test materials with no site of any metal in training or validation (SI); a new headline
  result should be checked there too.
- **Silent fallbacks.** A potential that loads another checkpoint, a CPU run labelled GPU, a stale cache or an
  earlier run's prediction file read as this run's: each must fail loudly or be rebuilt.
- **Units and grids.** XANES on 141 points from each metal's OmniXAS grid start; EXAFS as k^2 chi(k) on 0.05 to
  12 per angstrom; RDF distances in angstrom to 9.
- **The known-answer test passing with nothing tested.** `tests/test_known_answer.py` must predict through the public
  `SpectrumModel` path, and at least one potential must be installed.
