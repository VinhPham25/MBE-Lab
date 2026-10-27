# Layer A baseline results

Completed 8 scenario/seed runs; 1 seeds per scenario.

[Open the result figure](summary.png).

## What is implemented

- Seven symbolic reference cases across three seeds, plus three Gaussian analytic-reference checks.
- Eight five-ROI scenarios: three empty networks, one edge, fork, chain, quadratic edge, and PCA common-driver challenge.
- Independent conditional-regression reference at the known lag; production Phase 4/ETE runs unchanged.
- Persisted inputs, input/source/config hashes, per-run matrices, repeated-run metrics, and boundary checks.

## Exact-answer and input checks

- Analytic/reference checks: **24/24 passed**.
- constant_roi: **PASS**. Constant ROI should have zero raw transfer.
- missing_roi: **PASS**. Unavailable connections should be marked unavailable, not numeric zero.
- too_short: **PASS**. Explicit rejection: ValueError: Insufficient samples for the configured embedding and lag search.
- PCA challenge construction: **3/3 verified**. Full signed conditioners recover the common driver; PC1 largely omits it. This verifies a difficult fixture, not a passing pipeline.

## Repeated-run results

### independent_white

- Current pipeline: mean **1.00** extra connections; range [1, 1]; any extra connection in 1/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.
- Pipeline empty-network gate: **FAIL**; 95% Wilson interval for any false connection: 20.7%–100.0%.

### independent_ar

- Current pipeline: mean **0.00** extra connections; range [0, 0]; any extra connection in 0/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.
- Pipeline empty-network gate: **INCONCLUSIVE**; 95% Wilson interval for any false connection: 0.0%–79.3%.

### independent_slow_ar

- Current pipeline: mean **0.00** extra connections; range [0, 0]; any extra connection in 0/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.
- Pipeline empty-network gate: **INCONCLUSIVE**; 95% Wilson interval for any false connection: 0.0%–79.3%.

### one_edge

- Current pipeline: mean **0.00** extra connections; range [0, 0]; any extra connection in 0/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.
- True-edge detection: pipeline 100.0%; reference 100.0%. Median pipeline lag error: 0.0 samples.

### common_driver

- Current pipeline: mean **0.00** extra connections; range [0, 0]; any extra connection in 0/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.
- True-edge detection: pipeline 100.0%; reference 100.0%. Median pipeline lag error: 0.0 samples.

### chain

- Current pipeline: mean **2.00** extra connections; range [2, 2]; any extra connection in 1/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.
- True-edge detection: pipeline 100.0%; reference 100.0%. Median pipeline lag error: 1.0 samples.

### nonlinear_one_edge

- Current pipeline: mean **0.00** extra connections; range [0, 0]; any extra connection in 0/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.
- True-edge detection: pipeline 0.0%; reference 100.0%. Median pipeline lag error: 1.0 samples.

### pca_common_driver

- Current pipeline: mean **0.00** extra connections; range [0, 0]; any extra connection in 0/1 realizations.
- Oracle-lag regression reference: mean **0.00** extra connections; any extra in 0/1 realizations.
- Realizations with unavailable/nonfinite inference: pipeline 0; reference 0.

## Interpretation and limits

These are controlled Layer A tests, with 54-second arbitrary-unit inputs; Layers B/C are not implemented.

The binary/XOR checks validate count arithmetic against independent entropy calculations and known population limits. The Gaussian analytic check validates the separate regression reference, not the envelope/NG pipeline.

The regression reference knows the generating lag and, for the quadratic case, the feature family. It receives signed signals. It is an oracle control, not an equivalent estimator or a general nonlinear reference.

The reference matrix called reference_te is a Gaussian residual-variance information score; it is not an exact nonlinear TE value in the quadratic scenario. Its feature-aware F-test checks the specified quadratic parent.

Graph disagreements in connected cases can reflect transformation/history loss as well as inference errors. The mixed-conditioner PCA challenge scores only the absent X↔Y direct links; it does not assume a full five-node structural graph.

The separate PCA control uses signed standardized conditioners before Hilbert to isolate compression loss. Its end-to-end companion also includes envelope/symbol/history effects, so an end-to-end failure alone does not isolate PCA.

The empty-network gate targets a 5% probability of any inferred edge under the complete null. It uses a 95% Wilson interval over independent realizations, not over correlated edges. A 20-seed pilot can expose gross failures but cannot certify a 5% target even with zero failures. Sensitivity/lag acceptance targets and larger held-out calibration remain decisions for the advisor.

The repaired pipeline uses separate PCA-score quantizers, explicit unsupported/missing estimates, common target times across lags, and matched surrogate maximum searches with plus-one p-values. A successful runner exit means execution completed; inspect the scientific PASS/FAIL/INCONCLUSIVE results.

Rerun: `.venv/bin/python scripts/validate_te_baseline.py`. Use `--n-seeds` and `--output-dir` for a larger independent run; existing inputs are verified before reuse.
