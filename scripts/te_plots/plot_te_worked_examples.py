"""Reconstruct a consumed toy window and visualize saved surrogate decisions.

No fresh validation data or surrogate draws are generated. Reconstructed input
hashes and symbolic/continuous observations must match the archived realization.
"""
from pathlib import Path
import hashlib
import json
import textwrap

import numpy as np
from scipy.signal import hilbert
from scipy.special import digamma
from scipy.spatial import cKDTree
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/ (flat research modules + sibling packages)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from continuous_joint_te import estimator_inputs, pair_inputs, prepare_continuous
from diagnose_joint_envelope_te import ROOT, digest, pair_view
from evaluate_envelope_refinement import get_p4, prepare_fixture
from te_plots.plot_te_pipeline_comparison import OUT, INK, save

RESULTS = ROOT / "data/simulated/te_continuous_joint_validation"


def record(case):
    return next(r for r in (json.loads(line) for line in (RESULTS / "records.jsonl").read_text().splitlines())
                if r["case"] == case and r["seed"] == 13000 and r["n_samples"] == 1351)


def worked_transformation():
    archived = record("one_edge")
    config = yaml.safe_load((RESULTS / "config.yaml").read_text())
    data, training, _, _, _, _, meta, train_vectors, test_vectors = prepare_fixture("one_edge", 13000, config)
    assert digest(data) == archived["evaluation_sha256"]
    assert digest(training) == archived["training_sha256"]
    base, arrays, _ = pair_view(meta, train_vectors, test_vectors, 0, 1, meta["history_lags"],
                                config["stage_e_transfer_entropy"]["signal"]["u_max"])
    prepared = prepare_continuous(data, training, config, get_p4())
    pair = pair_inputs(prepared, 0, 1, lags=base["history_lags"])
    np.testing.assert_array_equal(arrays["t"], pair["t"])
    index = len(pair["t"]) // 2
    embedded_t = int(pair["t"][index])
    sample = int(pair["times"][index])
    tau, lag = prepared["tau"], int(base["history_lags"][0, 1])
    source_samples = [sample - lag, sample - lag - tau]
    source = np.asarray(base["symbol_seqs"][0])[arrays["t"] - lag]
    target = np.asarray(base["symbol_seqs"][1])[arrays["t"]]
    past = np.asarray(base["symbol_seqs"][1])[arrays["t"] - 1]
    pc_symbols = arrays["symbols"]
    context = np.column_stack([past, pc_symbols])
    match_context = np.all(context == context[index], axis=1)
    match_source = source == source[index]
    match_target = target == target[index]
    n_c = int(match_context.sum())
    n_xc = int((match_context & match_source).sum())
    n_yc = int((match_context & match_target).sum())
    n_xyc = int((match_context & match_source & match_target).sum())
    local_ng = float(np.log((n_xyc / n_xc) / (n_yc / n_c)))
    # Verify the full symbolic statistic directly from aligned category counts.
    states = np.column_stack([source, target, context])
    def frequency(columns):
        _, inverse, counts = np.unique(states[:, columns], axis=0, return_inverse=True, return_counts=True)
        return counts[inverse]
    ng = float(np.mean(np.log(frequency([0, 1, 2, 3, 4]) * frequency([2, 3, 4])
                              / (frequency([0, 2, 3, 4]) * frequency([1, 2, 3, 4])))))
    np.testing.assert_allclose(ng, archived["pairs"][0]["method3"]["method3_fitted"]["raw_te"], atol=1e-12)

    x, y, c = estimator_inputs(pair, "full", scalar_future=True)
    seed = 6100000 + 13000 * 100 + 1
    noise = np.random.default_rng(seed)
    jittered = [a + noise.normal(0, 1e-8, a.shape) for a in (x, y, c)]
    joint = np.column_stack(jittered)
    eligible = np.abs(pair["times"] - pair["times"][index]) > prepared["theiler"]
    distances = np.max(np.abs(joint - joint[index]), axis=1)
    nearest = np.flatnonzero(eligible)[np.argsort(distances[eligible])[:4]]
    epsilon = float(distances[nearest[-1]])
    radius = np.nextafter(epsilon, 0)
    def count(points):
        return int(np.sum(eligible & (np.max(np.abs(points - points[index]), axis=1) <= radius)))
    nc = count(jittered[2])
    nxc = count(np.column_stack([jittered[0], jittered[2]]))
    nyc = count(np.column_stack([jittered[1], jittered[2]]))
    local_continuous = float(digamma(4) + digamma(nc + 1) - digamma(nxc + 1) - digamma(nyc + 1))
    # Sum the local contributions using exactly the estimator's strict-radius convention.
    times = pair["times"]
    full_distances, full_neighbors = cKDTree(joint).query(joint, k=4 + 2 * prepared["theiler"] + 1,
                                                        p=np.inf, workers=1)
    allowed = np.abs(times[full_neighbors] - times[:, None]) > prepared["theiler"]
    all_radii = np.nextafter(np.partition(np.where(allowed, full_distances, np.inf), 3, axis=1)[:, 3], 0)
    def projected_counts(points):
        all_counts = cKDTree(points).query_ball_point(points, all_radii, p=np.inf, return_length=True)
        blocked = np.zeros(len(times), dtype=int)
        for i in range(len(times)):
            temporal = np.abs(times - times[i]) <= prepared["theiler"]
            blocked[i] = np.sum(np.max(np.abs(points[temporal] - points[i]), axis=1) <= all_radii[i])
        return all_counts - blocked
    counts_c = projected_counts(jittered[2])
    counts_xc = projected_counts(np.column_stack([jittered[0], jittered[2]]))
    counts_yc = projected_counts(np.column_stack([jittered[1], jittered[2]]))
    continuous = float(digamma(4) + np.mean(digamma(counts_c + 1) - digamma(counts_xc + 1) - digamma(counts_yc + 1)))
    np.testing.assert_allclose(continuous, archived["pairs"][0]["continuous"]["full"]["scalar_future"]["observed"]["cmi_nats"], atol=1e-12)

    envelopes = np.abs(hilbert(data, axis=1))
    sfreq = 25
    section = np.arange(max(0, sample-110), min(data.shape[1], sample+51))
    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5), constrained_layout=True)
    colors = ("#17659c", "#c57722", "#48805b")
    ax = axes[0, 0]
    for region, label, color in ((0, "X", colors[0]), (1, "Y", colors[1])):
        ax.plot(section/sfreq, data[region, section], label=label, color=color, linewidth=1.2)
    ax.axvline(sample/sfreq, color="0.4", linestyle="--", label="Selected target time")
    ax.set(title="A. Two of the five original ROI signals", xlabel="Time within window (seconds)", ylabel="Toy signal value (arbitrary units)")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for region, label, color in ((0, "X envelope", colors[0]), (1, "Y envelope", colors[1])):
        ax.plot(section/sfreq, envelopes[region, section], label=label, color=color, linewidth=1.2)
    ax.scatter(np.array(source_samples)/sfreq, envelopes[0, source_samples], color=colors[0], marker="s", s=60, zorder=5, label="Two source-history samples")
    ax.scatter([sample/sfreq], [envelopes[1, sample]], color=colors[1], marker="*", s=140, zorder=5, label="Target now")
    ax.set(title="B. Hilbert amplitude before normalization", xlabel="Time within window (seconds)", ylabel="Envelope amplitude (arbitrary units)")
    ax.legend(fontsize=8)
    ax = axes[0, 2]
    vectors, codebook = arrays["x"], base["codebook"]
    for symbol in range(base["k0"]):
        selected = source == symbol
        ax.scatter(vectors[selected, 0], vectors[selected, 1], s=9, alpha=.3,
                   color=colors[symbol % len(colors)], label=f"NG label {chr(65+symbol)}")
    ax.scatter(codebook[:, 0], codebook[:, 1], s=150, marker="X", color="black", label="Training NG prototypes")
    for symbol, point in enumerate(codebook):
        ax.annotate(chr(65+symbol), point, xytext=(7, 7), textcoords="offset points", fontsize=10)
    ax.scatter(*vectors[index], s=210, marker="*", color="red", label="Selected history", zorder=6)
    ax.set(title="C. A two-value source history becomes one NG label", xlabel="Recent source envelope coordinate (normalized)", ylabel="Earlier source envelope coordinate (normalized)")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    scores = arrays["scores"]
    ax.scatter(scores[:, 0], scores[:, 1], s=8, alpha=.25, color="0.5")
    edges = []
    for j in range(2):
        boundary = np.unique(np.quantile(arrays["scores_train"][:, j], np.arange(1, base["k0"])/base["k0"]))
        edges.append(boundary)
        for value in boundary:
            (ax.axvline if j == 0 else ax.axhline)(value, color=colors[0], linestyle="--", linewidth=1)
    ax.scatter(*scores[index], marker="*", s=180, color="red", zorder=5)
    ax.set(title="D. Six conditioner values → two PC scores → bins", xlabel="Conditioner PC1 score", ylabel="Conditioner PC2 score")
    ax.text(.02, .98, "Dashed lines: training-fitted category boundaries\nStar: the same selected observation", transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
    ax = axes[1, 1]
    ax.scatter(x[:, 0], x[:, 1], s=8, color="0.65", alpha=.3)
    ax.scatter(x[nearest, 0], x[nearest, 1], s=110, facecolors="none", edgecolors=colors[0], linewidths=1.8, label="Four full-space neighbors")
    ax.scatter(*x[index], s=180, marker="*", color="red", label="Selected observation", zorder=5)
    ax.set(title="E. NG-free retains coordinates, not NG labels", xlabel="Source coordinate 1 (training-scaled)", ylabel="Source coordinate 2 (training-scaled)")
    ax.legend(fontsize=8)
    ax.text(.02, .02, "Only a 2D projection is shown. Neighbors were\nselected using all 11 coordinates and temporal exclusion.", transform=ax.transAxes, fontsize=9,
            bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
    ax = axes[1, 2]
    ax.axis("off")
    ids = [int(source[index]), int(target[index]), int(past[index]), *map(int, pc_symbols[index])]
    labels = [chr(65 + value) for value in ids]
    ng_row = ", ".join(labels)
    vector_string = lambda a: "[" + ", ".join(f"{value:.2f}" for value in np.ravel(a)) + "]"
    lines = [f"F. One aligned observation: sample {sample} ({sample/sfreq:.2f} s)", "",
             f"Source samples: {source_samples}; spacing = {tau}",
             f"NG row: [{ng_row}]",
             "Order: X past, Y state, Y past, PC1 bin, PC2 bin", "",
             f"NG: P(Y state | context) = {n_yc}/{n_c}",
             f"NG: P(Y state | X, context) = {n_xyc}/{n_xc}",
             f"This row's log ratio = {local_ng:.3f} nats", "",
             "Full continuous row: 11 real coordinates",
             f"X history: {vector_string(x[index])}",
             f"Y now: {vector_string(y[index])}; Y past: {vector_string(c[index, :2])}",
             "All six retained conditioner directions:", vector_string(c[index, 2:]), "",
             f"k=4; full-space radius = {epsilon:.3f}",
             f"Neighbor counts: C={nc}, X+C={nxc}, Y+C={nyc}",
             f"This row's corrected contribution = {local_continuous:.3f} nats",
             "Both estimators average contributions over all rows."]
    ax.text(0, 1, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=10, color=INK, linespacing=1.45)
    fig.suptitle("One existing toy recording, two representations: signal → envelope → histories → information", fontsize=17)
    fig.supxlabel("Worked example: raw one-edge fixture, seed 13000, 1,351 samples; the highlighted observation is the middle aligned row (not outcome-selected).\nInputs and full-window scores reproduce the archived hashes and values. NG's target is an embedded state; the continuous primary target is scalar.\nColors and 2D projections illustrate representation; they are not separate validations or estimates of the full conditional graph.", fontsize=10)
    save(fig, "05_worked_transformation")
    details = {"case": "one_edge", "seed": 13000, "evaluation_sha256": digest(data), "training_sha256": digest(training),
               "selected_row_index": index, "target_sample": sample, "source_samples": source_samples,
               "tau": tau, "source_lag": lag, "ng_row_ids": ids, "ng_row_letters": labels,
               "ng_local_counts": {"c": n_c, "xc": n_xc, "yc": n_yc, "xyc": n_xyc},
               "ng_local_contribution_nats": local_ng, "ng_full_window_nats": ng,
               "continuous_row": np.r_[x[index], y[index], c[index]].tolist(),
               "continuous_neighbor_target_samples": pair["times"][nearest].tolist(),
               "continuous_neighbor_radius": epsilon,
               "continuous_local_counts": {"c": nc, "xc": nxc, "yc": nyc},
               "continuous_local_contribution_nats": local_continuous, "continuous_full_window_nats": continuous,
               "pca_scores": scores[index].tolist(), "pca_bin_boundaries": [edge.tolist() for edge in edges],
               "source_embedding_before_training_scaling": vectors[index].tolist(),
               "ng_codebook": codebook.tolist(), "input_and_score_reconstruction_verified": True}
    (OUT / "05_worked_transformation.json").write_text(json.dumps(details, indent=2) + "\n")


def surrogate_examples():
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.7), constrained_layout=True)
    details = []
    for row, (case, name) in enumerate((("native_envelope_edge", "Known positive envelope edge"),
                                       ("native_envelope_null", "Independent envelope null"))):
        saved = record(case)["pairs"][0]
        for column, method in enumerate(("method3", "full")):
            if method == "method3":
                value = saved["method3"]["known_target_law"]
                observed, null = value["raw_te"], np.asarray(value["null_distribution"])
                p = value["p_value"]
                label = "NG: Method 3"
            else:
                value = saved["continuous"]["full"]["scalar_future"]
                observed = value["observed"]["cmi_nats"]
                null = np.asarray(value["nulls"]["known_target_law"]["distribution_nats"])
                p = value["nulls"]["known_target_law"]["p_value"]
                label = "NG-free: full"
            greater = int(np.sum(null >= observed))
            assert len(null) == 39 and np.isfinite(null).all()
            np.testing.assert_allclose(p, (greater + 1)/40)
            ax = axes[row, column]
            ax.hist(null, bins=10, color="0.68", edgecolor="white", label="39 saved surrogate scores")
            ax.axvline(observed, color="#17659c", linewidth=2.2, label=f"Observed = {observed:.4f}")
            ax.set(title=f"{name} | {label}", xlabel="TE score (nats; panel-specific scale)", ylabel="Number of surrogate targets")
            ax.legend(fontsize=9, loc="upper left")
            ax.text(.98, .97, f"{greater} of 39 surrogates ≥ observed\np = ({greater}+1)/40 = {p:.3f}\n{'FLAG' if p <= .05 else 'NO FLAG'} at p ≤ .05",
                    transform=ax.transAxes, ha="right", va="top", fontsize=10,
                    bbox={"facecolor": "white", "alpha": .9, "edgecolor": "0.8"})
            details.append({"case": case, "seed": 13000, "method": method, "null": "known_target_law",
                            "observed_nats": float(observed), "n_surrogates": len(null),
                            "surrogates_at_least_observed": greater, "p_value": p})
    fig.suptitle("How one recording becomes a flag: observed TE versus saved null scores", fontsize=16)
    fig.supxlabel("First saved seed (13000) for each control; known target-law draws, not newly generated targets or the fitted-null diagnostic.\nEach panel uses its own score scale: NG and continuous magnitudes are not interchangeable. These two realizations illustrate the decision rule, not performance rates.\nThe continuous null's slightly negative estimate is permitted finite-sample error; it does not mean negative population information.", fontsize=10)
    save(fig, "06_observed_vs_surrogates")
    (OUT / "06_observed_vs_surrogates.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # The completed study's scientific sources must remain byte-identical.
    plan = json.loads((RESULTS / "PROTOCOL.json").read_text())
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h for name, h in plan["source_sha256"].items())
    worked_transformation()
    surrogate_examples()
    print(f"Saved worked-transformation and surrogate-example PNG/SVG pairs plus verified example values to {OUT}")
