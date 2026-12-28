"""Small provenance/history/screening checks on the existing simulation pipeline."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from simulation.investigate_existing_benchmarks import BASE, OUT, PAIRS, METHODS, archived, csv_rows, guard, immutable, sha
from simulation import baselines as B, group_sim as G, network_sim as N
from simulation import run_sim_benchmark as S
from real_data_te import run_real_data_te as R
from continuous_joint_te import prepare_continuous, pair_inputs, estimator_inputs
from evaluate_envelope_refinement import get_p4
from injection.run_history_calibration import predictability


def main():
    guard()
    import logging, mne
    logging.disable(logging.CRITICAL); mne.set_log_level("ERROR")
    _, subs = archived(1.)
    saved = next(s for s in subs if s["id"] == "E001")
    generated, graph, _ = G.make_cohort(7, 6, 1., 1000000, noise=S.SETTINGS["realistic"], save=False)
    subject = generated[0]
    weights_error = float(np.max(abs(subject["W"] - saved["W"])))
    replay = dict(subject="E001", effect=1., chunk=0, seed=1000000, weights_max_abs_error=weights_error,
                  note="Current-code regeneration check; legacy archives did not record execution source hashes")
    Y, X = subject["trials"][0][:, :1351], subject["trials"][1][:, :1351]
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    p4 = get_p4()
    tag = "c1.0-E001-0"
    seed_key = zlib.crc32(tag.encode()) % 100000
    output, info = R.run_window(Y, X, cfg, p4, 0, f"sim{seed_key}", 1, 1, list(range(5)), methods=S.TE_ARMS)
    values = {"gc_stage_d": B.stage_d_gc(Y), "gc_lagged": B.lagged_gc_test(Y, parametric=True)[0]}
    for m in S.TE_ARMS:
        matrix = np.full((5, 5), np.nan)
        for pi, result in output[m].items():
            matrix[PAIRS[pi]] = result["connectivity"]
        values[m] = matrix
    replay["feature_replay"] = []
    for m in METHODS:
        computed = np.array([values[m][s, t] for s, t in PAIRS])
        old = saved[f"feat_{m}"][0]
        both = np.isfinite(computed) & np.isfinite(old)
        error = float(np.max(abs(computed[both] - old[both]))) if both.any() else None
        replay["feature_replay"].append(dict(method=m, common_available=int(both.sum()),
                  availability_matches=bool(np.array_equal(np.isfinite(computed), np.isfinite(old))), max_abs_error=error))
    prepared = prepare_continuous(Y, X, cfg, p4)
    histories = []
    for source, target in ((4, 3), (0, 3)):
        pair = pair_inputs(prepared, source, target)
        evaluation = estimator_inputs(pair, "full", scalar_future=True)
        xt = (pair["xt"] - pair["xt"].mean(0)) / pair["xt"].std(0)
        yt = (pair["yt"][:, :1] - pair["yt"][:, :1].mean(0)) / pair["yt"][:, :1].std(0)
        ypt = (pair["ypt"] - pair["ypt"].mean(0)) / pair["ypt"].std(0)
        state = pair["pca"]
        zt = ((pair["zt"] - state["mean"]) @ state["loading"].T) / state["scale"]
        training = (xt, yt, np.column_stack([ypt, zt]))
        stats = predictability(evaluation, training, prepared["d"])
        planted = next(l for s, t, l, _, _ in graph.edges if (s, t) == (source, target))
        histories.append(dict(source=source, target=target, neural_lag_samples=planted,
                              selected_observation_lag_samples=int(prepared["history_lags"][source, target]),
                              tau=int(prepared["tau"]), span=int(prepared["span"]), theiler=int(prepared["theiler"]),
                              aligned_rows=len(pair["times"]), latest_target_past_samples=1,
                              joint_dimension=sum(a.shape[1] for a in evaluation), **stats))
    replay["history_diagnostics"] = histories
    replay["window_info"] = info

    screening = []
    rows = csv_rows(BASE / "scaling/edge_recovery_vs_nodes.csv")
    for row in rows:
        if row["method"] != "gc_lagged_preselect":
            continue
        nodes, seed = int(row["n_nodes"]), int(row["realization"])
        rng = np.random.default_rng(50000 + 100 * nodes + seed)
        graph = N.modular_graph(nodes, rng, weight=1.)
        A = graph.adjacency()
        archived_edges = int(row["n_edges"])
        assert int(A.sum()) == archived_edges
        capacity = int(np.minimum(A.sum(0), 4).sum()) / archived_edges
        recall = float(row["screen_recall"])
        screening.append(dict(nodes=nodes, setting=row["setting"], realization=seed, edges=archived_edges,
                              observed_screen_recall=recall, top4_capacity_recall=capacity,
                              best_possible_f1_after_screen=2 * recall / (1 + recall),
                              note="Bound assumes perfect classification of retained edges; screening already removed all other true edges"))
    immutable(OUT / "mechanism_trace.json", dict(source_sha256=sha(__file__), current_code_replay=replay,
                                               screening=screening,
                                               limitations=["Only one subject/window regenerated; not full historical execution provenance.",
                                                            "Learned observation lags need not equal neural lags after HRF convolution; disagreement alone is not a selection bug.",
                                                            "A neural graph is not identical to the conditional-dependence graph after HRF, shared noise and finite history conditioning."]))
    print(json.dumps(replay["feature_replay"], indent=2), flush=True)
    print(json.dumps(histories, indent=2), flush=True)


if __name__ == "__main__":
    main()
