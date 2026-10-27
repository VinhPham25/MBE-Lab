# Original toy realizations through the repaired pipeline

[Results](runs/20261026T041657160630Z/RESULTS.md) use seed 42, including the original
white-noise, AR-noise, single-edge, common-driver, and chain fixtures. Three added
challenge cases are included too. Production uses 500 surrogates per pair.

The original single-edge and common-driver graphs are recovered exactly. The
original white-noise case still has one extra connection and the chain has two,
so this suite is **not fully passing**. See the [repair notes](../te_baseline_fixed/REPAIR_NOTES.md).
