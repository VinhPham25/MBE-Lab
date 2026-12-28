"""Narrow paired duration/dimension diagnostic using the existing v2 generator.

No new null model, edge significance or replacement production protocol.
The target is a leaf, so removing its direct source term preserves every other
ROI exactly. Original recordings and model outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from simulation import network_sim as N
from simulation.investigate_existing_benchmarks import OUT, guard, immutable, sha, write_csv
from simulation.run_sim_benchmark import SETTINGS
from injection.run_history_calibration import History, history_pair, matrices, predictability
from injection.run_representation_pilot import common_exclusion
from continuous_joint_te import ksg_cmi


def recordings(seed, setting, coupling):
    graph_rng = np.random.default_rng(1000 + seed)
    graph = N.five_node_graph(graph_rng, weight=1.)
    noise = SETTINGS[setting]
    shifts = graph_rng.normal(0, noise.hrf_jitter_s, 5)
    weights = graph.weights()
    weights[4, 3] = coupling
    records = [N.simulate_trial(graph, 5000, np.random.default_rng([20261115, seed, split]), noise,
                                weights=weights, hrf_shifts_s=shifts) for split in (0, 1)]
    lag = next(l for s, t, l, _, _ in graph.edges if (s, t) == (4, 3))
    return records[0], records[1], lag


def job(seed, setting):
    baseline_tr, baseline_ev, lag = recordings(seed, setting, 0.)
    theiler, delays = common_exclusion(baseline_tr[:, :1351])
    rows = []
    for coupling in (0., 1.):
        tr, ev, actual_lag = recordings(seed, setting, coupling)
        assert actual_lag == lag
        np.testing.assert_array_equal(tr[[0, 1, 2, 4]], baseline_tr[[0, 1, 2, 4]])
        np.testing.assert_array_equal(ev[[0, 1, 2, 4]], baseline_ev[[0, 1, 2, 4]])
        for samples in (1351, 5000):
            for kind in ("signed", "envelope"):
                transform = lambda a: a.copy() if kind == "signed" else abs(hilbert(a, axis=1))
                represented_tr, represented_ev = transform(tr[:, :samples]), transform(ev[:, :samples])
                for direction, order in (("forward", [4, 3, 0, 1, 2]), ("reverse", [3, 4, 0, 1, 2])):
                    for depth in (1, 2):
                        for gap in (1, 25):
                            h = History(f"conditional_d{depth}_gap{gap}", depth, True, gap)
                            row = dict(seed=seed, setting=setting, coupling=coupling, samples=samples,
                                       representation=kind, direction=direction, depth=depth, gap=gap,
                                       source_lag=lag, theiler=theiler, max_training_delay=max(delays),
                                       rows=samples - 325, joint_dimension=5 * depth + 1,
                                       te=None, te_reason="", min_eligible=None,
                                       own_r2=None, conditioned_r2=None, source_log_mse_gain=None, linear_reason="")
                            try:
                                pair = history_pair(represented_ev[order], represented_tr[order], h, lag)
                                eval_m, train_m = matrices(pair)
                                assert len(eval_m[0]) == samples - 325
                                assert sum(a.shape[1] for a in eval_m) == 5 * depth + 1
                            except (ValueError, np.linalg.LinAlgError) as exc:
                                row.update(te_reason=str(exc), linear_reason=str(exc))
                                rows.append(row); continue
                            try:
                                linear = predictability(eval_m, train_m, depth)
                                row.update({k: linear[k] for k in ("own_r2", "conditioned_r2", "source_log_mse_gain")})
                            except (ValueError, np.linalg.LinAlgError) as exc:
                                row["linear_reason"] = str(exc)
                            try:
                                result = ksg_cmi(*eval_m, k=4, theiler=theiler, times=pair["times"], seed=seed)
                                row.update(te=float(result["cmi_nats"]), min_eligible=result["min_eligible_neighbors"])
                            except (ValueError, np.linalg.LinAlgError) as exc:
                                row["te_reason"] = str(exc)
                            rows.append(row)
        print(f"duration seed={seed} {setting} coupling={coupling:g} exclusion={theiler}", flush=True)
    import hashlib
    digest = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return dict(rows=rows, source_target_counterfactual_verified=True,
                no_edge_training_sha256=digest(baseline_tr), no_edge_evaluation_sha256=digest(baseline_ev),
                training_evaluation_different=bool(not np.array_equal(baseline_tr, baseline_ev)),
                source_lag=lag, theiler=theiler, delays=delays)


def run(workers):
    guard()
    directory = OUT / "duration_checkpoints"
    directory.mkdir(exist_ok=True)
    cases = [(seed, setting) for seed in range(10) for setting in ("clean", "realistic")]
    todo = [(seed, setting) for seed, setting in cases if not (directory / f"{setting}_{seed:02d}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(job, *case): case for case in todo}
        for future in as_completed(futures):
            seed, setting = futures[future]
            immutable(directory / f"{setting}_{seed:02d}.json", future.result())
    rows = [r for seed, setting in cases for r in json.loads((directory / f"{setting}_{seed:02d}.json").read_text())["rows"]]
    assert len(rows) == 1280
    write_csv(OUT / "duration_dimension_records.csv", rows)
    return rows


def summarize(rows):
    summaries = []
    for setting in ("clean", "realistic"):
        for samples in (1351, 5000):
            for kind in ("signed", "envelope"):
                for depth in (1, 2):
                    for gap in (1, 25):
                        for direction in ("forward", "reverse"):
                            selected = [r for r in rows if (r["setting"], r["samples"], r["representation"], r["depth"], r["gap"], r["direction"]) == (setting, samples, kind, depth, gap, direction)]
                            by_case = {(r["seed"], r["coupling"]): r for r in selected}
                            result = dict(setting=setting, samples=samples, representation=kind, depth=depth, gap=gap,
                                          direction=direction, requested_seeds=10, joint_dimension=5 * depth + 1)
                            for metric in ("te", "source_log_mse_gain"):
                                paired = [(by_case[(seed, 0.)][metric], by_case[(seed, 1.)][metric]) for seed in range(10)
                                          if all(by_case[(seed, c)][metric] is not None for c in (0., 1.))]
                                result[f"{metric}_paired_seeds"] = len(paired)
                                result[f"{metric}_median_change"] = float(np.median([b-a for a, b in paired])) if paired else None
                                result[f"{metric}_median_noedge"] = float(np.median([a for a, _ in paired])) if paired else None
                                result[f"{metric}_median_edge"] = float(np.median([b for _, b in paired])) if paired else None
                            own = [r["own_r2"] for r in selected if r["coupling"] == 1. and r["own_r2"] is not None]
                            result["edge_median_own_r2"] = float(np.median(own)) if own else None
                            summaries.append(result)
    immutable(OUT / "duration_dimension_summary.json", dict(results=summaries, protocol_sha256=sha(OUT / "protocol.json"),
               limitations=["Exploratory ten-seed observation-level response study, not calibrated detection or neural graph recovery.",
                            "True source lag is supplied: an explanatory advantage unavailable in real data.",
                            "Changing history dimension or gap changes the conditional-information question as well as estimation difficulty.",
                            "Same prefix recordings isolate duration for signed samples; whole-window Hilbert endpoints also change with length.",
                            "Legacy clean setting still includes drift and measurement noise; only physiology gain and HRF jitter are removed.",
                            "Existing generator standardizes each neural/HRF recording; target scale is not frozen across coupling states."] ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    summarize(run(args.workers))
