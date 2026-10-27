# Conditional TE repairs and remaining failures

The four implementation repairs are in place. **The current pipeline still does
not pass the scientific toy benchmark.** Its numerical and availability checks
pass, and false connections are substantially reduced, but calibration, chain
specificity, and quadratic-edge sensitivity remain unresolved.

## Implemented behavior

- Observed TE and every surrogate maximize over the complete configured lag
  range. Candidate lags use the same target times and sample count, preventing
  larger lags from gaining extra plug-in bias simply by using fewer observations.
  ETE subtracts the mean/median of surrogate maxima. P-values use `(b+1)/(B+1)`.
- Source shifts exclude the searched lag range plus the configured near-zero
  margin, so a lag search cannot undo the randomization. A window without an
  adequate shift range is unavailable. This remains an approximate source-shift
  null requiring calibration; the restricted shifts do not constitute an exact
  conditional randomization test.
- PCA conditioner scores are binned in their own coordinate system with
  separately fitted equal-frequency bins. Sign canonicalization makes arbitrary
  PCA sign flips harmless, including observations exactly on bin boundaries.
  Original-space neural-gas prototype coordinates are no longer used for PCA.
- Every retained PC supplies a separate conditioning axis. The exact complete
  conditioner list is shared by the raw and ETE computations. The default
  remains one PC; a small two-PC/three-symbol comparison did not establish an
  improvement. Correct symbolization does not remove PCA's inherent information
  loss or make explained variance a sufficient criterion for retention.
- Tables need at least three observations per possible cell at every searched
  lag. Unsupported tables return `NaN` and a reason, never bivariate TE with the
  conditioning set silently dropped. For two PCs at four symbols and a 300-lag
  search, at least 3,372 embedded observations are needed; the 1,351-sample toy
  windows cannot support that setting. Two PCs with three symbols are supported.
- Missing off-diagonal connections stay `NaN` through canonical expansion and
  aggregation. Matrices include ROI/edge masks; saved Phase 4 ETE windows retain
  edge masks and conditioning-region metadata. Group mean/first-window files
  include contributing-subject counts for each connection/trial. Partial missing
  signals and inadequate windows are explicitly rejected.
- Phase 4 subject caches carry an estimator revision and configuration hash.
  Historical subject results are recomputed rather than reused as repaired
  estimates. Historical cohort/group outputs were not regenerated; rebuild them
  with overwrite after rerunning their subject inputs.

Source/target neural-gas symbolization, Hilbert-envelope analysis, and the single
joint conditioning approach remain in production. No separately conditioned
branch was implemented.

## Verification

Run `.venv/bin/python scripts/test_te_pipeline_fixes.py`: **15/15 tests pass**.
These include independent entropy calculations, known population answers, a
scalar reference for full surrogate maxima, PCA sign and component checks,
missing-data round trips, stale caches, and group availability counts.

The repeated benchmark passes **24/24 analytic checks** and **3/3 boundary checks**.
Run it with:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/validate_te_baseline.py --n-seeds 20 --seed-start 1000 --workers 4 --output-dir data/simulated/te_baseline_fixed
```

The [completed report](runs/20261026T041415949457Z/RESULTS.md)
covers the original 20 seeds across all eight scenarios with 500 surrogates per
directed pair. Saved source and configuration hashes match the implementation.

- Independent white noise: mean extra edges **19.55 → 0.25**; nevertheless 3/20
  repaired networks contain a false edge, so the declared 5% network gate fails.
- Independent AR noise: **19.05 → 0.20**; 3/20 networks contain a false edge.
- Independent slow AR noise: **17.65 → 0.30**; 4/20 contain a false edge.
- Single generating edge: **100% recovery**, mean 0.10 extra edges, median lag
  error zero samples.
- Common-driver fork: **97.5% recovery**, mean 0.15 extra edges, median lag error
  zero samples.
- Chain: **100% recovery** of generating edges but mean 1.05 extra edges; only
  5/20 recovered graphs exactly match the generating graph.
- Quadratic edge: only **1/20 detected**. The previous apparent 100% sensitivity
  depended on invalid significance testing and does not survive the repairs.
- PCA common-driver challenge: **18/20** correctly reject both assessed edges.
  This end-to-end result does not establish that PC1 preserves the latent driver.

The [seed-42 report](../te_toy_fixed/runs/20261026T041657160630Z/RESULTS.md)
also reruns the original toy realizations, alongside the added challenges. The
original white-noise case still has one extra edge and the chain has two, so
the original small suite is also not fully passing.

## Isolated evidence for the remaining failures

Run `.venv/bin/python scripts/diagnose_te_residual_failures.py --output data/simulated/te_baseline_fixed/diagnostics.json`.

In the signed Gaussian chain control, X reaches the final region after 50
samples through a mediator that reaches it after 25. Conditioning that mediator
at 50 samples leaves a residual-variance TE of about 0.348 nats; conditioning it
at the correct 25 samples reduces the score to about 0.001 nats (p≈0.099).
The current symbolic estimator lags every conditioner by the tested source lag,
so it can miss a mediator's relevant history. PCA loss and symbolization can
compound this issue; the control isolates timing in the generating process,
not in the complete envelope pipeline.

For the quadratic fixture at seed 1000, the production envelope representation
gives searched-lag p≈0.577 and even the known-lag-25 test gives p≈0.327. A signed
signal control gives p≈0.002 in both tests. That control also changes the
estimated embedding spacing, so it implicates the representation/history path
without isolating Hilbert transformation from subsequent quantization. Changing
the production scientific quantity to force recovery would require a separate
methodological decision; it was not done here.

Next work within the current joint-conditioning pipeline should address
conditioner-history alignment and the conditional null, followed by the
representation's sensitivity to nonlinear coupling. The benchmark should retain
these failures rather than weakening its acceptance criteria.
