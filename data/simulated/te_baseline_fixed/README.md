# Repaired pipeline benchmark

**Scientific status: FAIL.** The implementation checks pass, but the full toy
benchmark still fails calibration, chain specificity, and quadratic sensitivity.

- [Completed 160-run report](runs/20261026T041415949457Z/RESULTS.md)
- [Implementation, comparison, and remaining mechanisms](REPAIR_NOTES.md)
- [Reproducible residual-failure controls](diagnostics.json)

Twenty seeds per scenario, seeds 1000–1019, 500 surrogates, current production
settings. `fixtures/` contains independently verified generating inputs;
`runs/` contains matrices, full JSON results, and figures. `LATEST.txt` points
to the completed run. Original benchmark inputs and outputs are preserved.
