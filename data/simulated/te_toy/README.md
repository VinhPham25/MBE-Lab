# Tiny TE validation fixtures

Generated on October 21, 2026 with:

```bash
.venv/bin/python scripts/validate_te_toy.py
```

See [the literature review](../../../docs/TE_SIMULATION_LITERATURE_REVIEW.md) for the design and [the pipeline audit](../../../docs/TE_PIPELINE_ERROR_AUDIT.md) for interpretation.

Each Gaussian fixture has five ROI signals × 1,351 samples, arbitrary units, 25 Hz, seed 42, and discarded burn-in of 1,000 samples. `adjacency[source,target]` encodes direct generating edges. `edges` rows are `[source,target,lag_samples,coefficient]`; `self_coefficient` records autoregressive self-history. These are postprocessed-ROI input benchmarks, without hemodynamics, optics, physiological noise, or Stage B processing.

- `independent_white.npz`: independent Gaussian noise, empty graph.
- `independent_ar.npz`: independent AR(1) processes, coefficient 0.8, empty graph.
- `one_edge.npz`: ROI 0→1, lag 25, weight 0.8.
- `common_driver.npz`: ROI 0→1 and ROI 0→2, each lag 25, weight 0.8.
- `chain.npz`: ROI 0→1→2, each lag 25, weight 0.8.
- `binary_delayed_copy.npz`: 4,096 binary samples, source→target lag 3, independent conditioner. Forward population TE is `ln(2)` nats at lag 3; reverse population TE is zero.

`*_model_result.npz` files store matrices from the unchanged Phase 4/ETE implementation: `raw`, `ete`, `delay`, `null_mean`, `null_std`, `p_value`, `z_score`. Matrix orientation is `[source,target]`; TE units are nats and lag units are samples. The diagonal is not an inferred edge.

`validation_summary.json` records configuration, source hashes, package versions, graph/diagnostic results, a PCA-coordinate counterexample, a lag-selection null comparison, a read-only audit of unavailable ROIs, and PCA/NG diagnostics on the first trial/window of cached study recordings. Study diagnostics depend on local saved files being present; fixture generation and model runs do not require real fNIRS recordings.

**Interpretation:** these are single-seed diagnostic runs. The current inference procedure produces many significant edges in the empty-network examples; its p-values are not selection-corrected. The known Gaussian generating graph does not supply an exact analytic TE for the envelope/quantized/PCA representation. Use the binary fixture to check arithmetic and the Gaussian fixtures to investigate recovery, representation loss, and calibration.
