# Layer A pilot benchmark

See [the baseline guide](../../../docs/TE_LAYER_A_BASELINE.md) for design, interpretation, and necessary versus optional next steps.

Run `.venv/bin/python scripts/validate_te_baseline.py`. Default: eight scenarios × 20 independent seeds, with current production Phase 4/ETE settings. No study recordings are required.

[Signal preview for all eight scenarios](preview.png): all five observed signals from seed 1000, showing the first 15 seconds in original arbitrary units.

- `fixtures/`: saved five-ROI arrays, generating truth, assessed comparison mask, and generation metadata. Existing inputs are verified before reuse.
- `runs/<UTC timestamp>/`: per-seed matrices, full JSON results, narrative results, and a summary figure. Runs do not overwrite one another.
- `LATEST.txt`: newest completed run directory relative to this folder.

Within each fixture, `roi_signals` has shape `(5, 1351)` by default, `truth[source,target]` marks a generating edge, and `assessed` marks comparisons that can be scored. For the PCA mixed-driver case, only X↔Y is assessed; `truth=False` elsewhere is not a claim about the full graph. `metadata_json` records the seed, sample count, 25-Hz rate, burn-in, and model.

Within each run, matrix files preserve the production keys `raw`, `ete`, `delay`, `null_mean`, `null_std`, `p_value`, `z_score`, plus `reference_te` and `reference_p`. All orientations are `[source,target]`. Production TE uses nats and delays use samples. `reference_te` is a Gaussian residual-variance score, not an exact nonlinear TE in the quadratic case. The independent regression control knows the lag and feature family and receives signed signals; it is an oracle comparator, not a matched estimator.

Current scientific failures are intentionally reported. Execution success does not imply validation success. These are arbitrary-unit postprocessed-input tests; hemodynamic, optical, and preprocessing simulation remain future work.
