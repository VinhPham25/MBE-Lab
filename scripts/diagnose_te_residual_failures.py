"""Isolated controls for remaining envelope/conditioning-history failures.

These experiments do not change the production representation or lag rules.
Run: .venv/bin/python scripts/diagnose_te_residual_failures.py --output PATH
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from scipy.stats import f
import yaml

from validate_te_toy import ROOT, TE, load_module, json_safe
from validate_te_baseline import make_fixture


def chain_history_control():
    x, _, _, _ = make_fixture("chain", 42, 1351)
    t = np.arange(50, x.shape[1])
    target = x[2, t]
    results = []
    for mediator_lag in (50, 25):
        reduced = np.column_stack([np.ones(len(t)), x[2, t-1],
            x[1, t-mediator_lag], x[3, t-mediator_lag], x[4, t-mediator_lag]])
        full = np.column_stack([reduced, x[0, t-50]])
        rss_reduced = np.sum((target - reduced @ np.linalg.lstsq(reduced, target, rcond=None)[0]) ** 2)
        rss_full = np.sum((target - full @ np.linalg.lstsq(full, target, rcond=None)[0]) ** 2)
        df = len(t) - full.shape[1]
        results.append({"mediator_lag_samples": mediator_lag,
            "gaussian_residual_te_nats": float(.5 * np.log(rss_reduced / rss_full)),
            "p_value": float(f.sf((rss_reduced - rss_full) / (rss_full / df), 1, df))})
    return {"seed": 42, "source_lag_samples": 50, "results": results,
            "scope": "Signed Gaussian generating process, full conditioners, known lag. Isolates history timing; not a matched symbolic estimator."}


def nonlinear_representation_control(config):
    p4 = load_module("residual_p4", TE / "phase_4/14_amplitude_dste.py")
    ete = load_module("residual_ete", TE / "11_symbolic_ete_core.py")
    x, _, _, _ = make_fixture("nonlinear_one_edge", 1000, 1351)
    original = p4.extract_amplitude_matrix
    results = []
    try:
        for representation in ("hilbert_envelope", "signed_signal_control"):
            if representation == "signed_signal_control":
                def signed(data, config=None):
                    data = (data - data.mean(axis=1, keepdims=True)) / data.std(axis=1, keepdims=True)
                    return data, [p4._get_core().compute_embedding_delay(row) for row in data]
                p4.extract_amplitude_matrix = signed
            matrices, meta = ete.compute_symbolic_ete_matrix(
                p4.compute_amplitude_conditional_dste_matrix, x, config)
            raw = meta["raw_metadata"]
            fixed = ete.compute_pair_ete(raw["symbol_seqs"][0], raw["symbol_seqs"][1],
                raw["conditioner_symbols_per_pair"][(0, 1)], 25, raw["k0"],
                config["stage_e_transfer_entropy"]["phase_4"]["ete"], seed=42)
            results.append({"representation": representation,
                "searched_lag_p_value": float(matrices["p_value"][0, 1]),
                "selected_lag_samples": float(matrices["delay"][0, 1]),
                "known_lag_25_p_value": fixed["p_value"],
                "known_lag_25_ete_nats": fixed["ete"]})
    finally:
        p4.extract_amplitude_matrix = original
    return {"seed": 1000, "results": results,
            "scope": "Single-realization diagnostic. Signed control changes representation and its estimated embedding delay; it does not prove which envelope/symbolization step loses power. Production remains Hilbert-envelope TE."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    from utils import configure_pyswarms_logging
    configure_pyswarms_logging()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    report = {"config_sha256": hashlib.sha256((ROOT / "config.yaml").read_bytes()).hexdigest(),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__).resolve(), TE / "conditional_te.py", TE / "11_symbolic_ete_core.py",
                      TE / "phase_2/06_multivariate_dspte.py", TE / "phase_4/14_amplitude_dste.py"]},
        "chain_history": chain_history_control(),
        "nonlinear_representation": nonlinear_representation_control(config)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
