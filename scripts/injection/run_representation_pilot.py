"""Paired signed-HbO / Hilbert-amplitude sensitivity pilot (research only).

Reuses the v2 HbO simulator, observation-level injection, NG-free pair assembly
and KSG estimator. Histories are deliberately fixed diagnostic controls, not
the production learned histories. No surrogate p-values, F1, or classification.

From scripts/: OPENBLAS_NUM_THREADS=1 ../.venv/bin/python \
    injection/run_representation_pilot.py --samples 1351
Use --samples 5000 for the longer-window follow-up; records are kept separately.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from injection.injection_core import DEFAULT_LAG, inject_lagged_copy
from continuous_joint_te import estimator_inputs, ksg_cmi, pair_inputs
from diagnose_joint_envelope_te import native_fixture
from evaluate_envelope_refinement import get_p4
from simulation.network_sim import FS, Graph, Noise, simulate_trial

ROOT = SCRIPTS.parent
OUT = ROOT / "outputs/stage_e_transfer_entropy/simulated/network_v2/representation_pilot"
LONG_RECORD = 5000
TAU = int(FS)  # one second; identical for both representations
BURN_HISTORY = 300  # preserve the current 12-second history search allowance
STRENGTHS = (0.0, 1.0, 4.0, 16.0)
REPRESENTATIONS = ("signed", "envelope")
METRICS = ("ksg", "linear")


def represent(data, kind):
    data = np.asarray(data, float)
    if data.ndim != 2 or data.shape[0] != 5 or not np.isfinite(data).all():
        raise ValueError("Five finite ROI rows required")
    if kind in ("signed", "native"):
        return data.copy()
    if kind == "envelope":
        return np.abs(hilbert(data, axis=1))
    raise ValueError(kind)


def fixed_pair(data, training, kind, source, target, lag, theiler):
    """Use the same physical offsets/rows for both representations; train-only scales/PCA."""
    if np.shares_memory(data, training) or np.array_equal(data, training):
        raise ValueError("Independent training and evaluation windows required")
    amp, train_amp = represent(data, kind), represent(training, kind)
    if min(amp.shape[1], train_amp.shape[1]) <= BURN_HISTORY + TAU + 4:
        raise ValueError("Window too short for fixed histories")
    if not 1 <= lag <= BURN_HISTORY:
        raise ValueError("Lag must fit the fixed history allowance")
    embed = lambda rows: [np.column_stack([r[TAU:], r[:-TAU]]) for r in rows]
    lags = np.ones((5, 5), dtype=int)
    lags[source, target] = lag
    prepared = dict(amplitudes=amp, training_amplitudes=train_amp,
                    vectors=embed(amp), training_vectors=embed(train_amp),
                    history_lags=lags, tau=TAU, d=2, span=TAU,
                    theiler=int(theiler), u_max=BURN_HISTORY)
    return pair_inputs(prepared, source, target)


def scaled_matrices(pair):
    """Exactly the full NG-free input scaling, with a scalar target future."""
    evaluation = estimator_inputs(pair, "full", scalar_future=True)
    train_pair = dict(pair, x=pair["xt"], y=pair["yt"], yp=pair["ypt"], z=pair["zt"])
    training = estimator_inputs(train_pair, "full", scalar_future=True)
    return evaluation, training


def linear_gain(evaluation, training):
    """Held-out log(MSE_reduced/MSE_full), on precisely the KSG rows/histories."""
    x, y, z = evaluation
    xt, yt, zt = training
    reduced_train = np.column_stack([np.ones(len(zt)), zt])
    reduced = np.column_stack([np.ones(len(z)), z])
    full_train, full = np.column_stack([reduced_train, xt]), np.column_stack([reduced, x])
    mse_reduced = np.mean((y - reduced @ np.linalg.lstsq(reduced_train, yt, rcond=None)[0]) ** 2)
    mse_full = np.mean((y - full @ np.linalg.lstsq(full_train, yt, rcond=None)[0]) ** 2)
    if min(mse_full, mse_reduced) <= 0:
        raise ValueError("Degenerate linear prediction error")
    return float(np.log(mse_reduced / mse_full))


def estimate(data, training, kind, source, target, lag, theiler, seed):
    row = dict(ksg=None, linear=None, ksg_available=False, linear_available=False,
               ksg_reason="", linear_reason="", aligned_rows=0, min_eligible_neighbors=0,
               theiler_samples=int(theiler), theiler_seconds=theiler / FS,
               source_dimension=0, target_dimension=0, context_dimension=0)
    try:
        pair = fixed_pair(data, training, kind, source, target, lag, theiler)
        evaluation, tr = scaled_matrices(pair)
        x, y, z = evaluation
        times = pair["times"]
        eligible = len(times) - (np.searchsorted(times, times + theiler, side="right")
                                 - np.searchsorted(times, times - theiler, side="left"))
        row.update(aligned_rows=len(times), min_eligible_neighbors=int(eligible.min()),
                   source_dimension=x.shape[1], target_dimension=y.shape[1], context_dimension=z.shape[1])
    except (ValueError, np.linalg.LinAlgError) as exc:
        row.update(ksg_reason=str(exc), linear_reason=str(exc))
        return row
    try:
        row["linear"] = linear_gain(evaluation, tr)
        row["linear_available"] = True
    except (ValueError, np.linalg.LinAlgError) as exc:
        row["linear_reason"] = str(exc)
    try:
        result = ksg_cmi(x, y, z, k=4, theiler=int(theiler), times=times, seed=seed)
        row["ksg"] = float(result["cmi_nats"])
        row["ksg_available"] = True
    except (ValueError, np.linalg.LinAlgError) as exc:
        row["ksg_reason"] = str(exc)
    return row


def base_recordings(seed):
    # No planted neural edges; shared physiology is retained. Strength 0 is a
    # no-injection reference, not a proof of population conditional independence.
    graph = Graph(5, edges=[], self_coef=np.full(5, 0.5))
    shifts = np.random.default_rng([20261114, seed, 0]).normal(0, 0.5, 5)
    recordings = [simulate_trial(graph, LONG_RECORD, np.random.default_rng([20261114, seed, k]),
                                 Noise(), hrf_shifts_s=shifts) for k in (1, 2)]
    return recordings[0], recordings[1]


def inject_paired(training, evaluation, strength):
    """Calibrate the planted coefficient/centering on training, then freeze it.

    The existing helper defines strength relative to each recording's SDs.
    Adjust its evaluation strength so the underlying coupling law is identical
    across trials, rather than silently changing the train/test coefficient.
    """
    gain = float(strength * training[1].std() / training[0].std())
    train_injected = inject_lagged_copy(training, 0, 1, strength, DEFAULT_LAG)
    evaluation_strength = gain * evaluation[0].std() / evaluation[1].std()
    evaluation_injected = inject_lagged_copy(evaluation, 0, 1, evaluation_strength, DEFAULT_LAG)
    evaluation_injected[1] += gain * (evaluation[0].mean() - training[0].mean())
    return train_injected, evaluation_injected, gain, float(evaluation_strength)


def common_exclusion(training):
    """Freeze the conservative rule on untouched 54-second training data only.

    Both representations, all strengths and both lengths use this SAME cutoff.
    This deliberately prevents strength-dependent delay selection from becoming
    a second experimental variable. Nothing is capped to force availability.
    """
    compute_delay = get_p4()._get_core().compute_embedding_delay
    delays = [int(compute_delay(row)) for kind in REPRESENTATIONS
              for row in represent(training[:, :1351], kind)]
    return max(int(FS), 2 * max(delays), TAU), delays


def window_records(n_samples, seeds):
    rows = []
    for seed in seeds:
        training, evaluation = base_recordings(seed)
        theiler, delays = common_exclusion(training)
        for strength in STRENGTHS:
            tr, ev, gain, evaluation_strength = inject_paired(training, evaluation, strength)
            tr, ev = tr[:, :n_samples], ev[:, :n_samples]
            for kind in REPRESENTATIONS:
                for role, source, target in (("forward", 0, 1), ("reverse", 1, 0)):
                    result = estimate(ev, tr, kind, source, target, DEFAULT_LAG, theiler, seed)
                    rows.append(dict(case="hbo_injection", samples=n_samples, seed=seed,
                                     strength=strength, representation=kind, role=role,
                                     injection_gain=gain, evaluation_effective_strength=evaluation_strength,
                                     max_training_delay=max(delays), **result))
        print(f"samples={n_samples} seed={seed}: complete; exclusion={theiler} samples", flush=True)
    return rows


def native_records(seeds):
    rows = []
    for seed in seeds:
        for edge in (False, True):
            tr, _, _, meta = native_fixture(30000 + seed, 1351, edge=edge)
            ev, _, _, _ = native_fixture(40000 + seed, 1351, edge=edge)
            for role, source, target in (("forward", 0, 1), ("reverse", 1, 0)):
                rows.append(dict(case="native_edge" if edge else "native_null", samples=1351,
                                 seed=seed, strength=int(edge), representation="native", role=role,
                                 max_training_delay=0,
                                 population_scalar_te_nats=meta["population_scalar_te_nats"] if role == "forward" else 0,
                                 **estimate(ev, tr, "native", source, target, meta["lag_samples"], int(FS), seed)))
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summary = []
    for case, n, kind, role, strength in sorted({(r["case"], r["samples"], r["representation"], r["role"], r["strength"]) for r in rows}):
        group = [r for r in rows if (r["case"], r["samples"], r["representation"], r["role"], r["strength"]) == (case, n, kind, role, strength)]
        base_case = "native_null" if case.startswith("native") else case
        baseline = {r["seed"]: r for r in rows if r["case"] == base_case and r["samples"] == n
                    and r["representation"] == kind and r["role"] == role and r["strength"] == 0}
        for metric in METRICS:
            valid = [r for r in group if r[metric] is not None]
            deltas = [r[metric] - baseline[r["seed"]][metric] for r in valid
                      if r["seed"] in baseline and baseline[r["seed"]][metric] is not None]
            summary.append(dict(case=case, samples=n, representation=kind, role=role,
                                strength=strength, metric=metric, n_total=len(group), n_valid=len(valid),
                                n_paired=len(deltas), median_value=float(np.median([r[metric] for r in valid])) if valid else None,
                                median_delta=float(np.median(deltas)) if deltas else None,
                                delta_q25=float(np.percentile(deltas, 25)) if deltas else None,
                                delta_q75=float(np.percentile(deltas, 75)) if deltas else None,
                                positive_delta_fraction=float(np.mean(np.array(deltas) > 0)) if deltas else None))
    return summary


def paired_comparison(rows):
    """Match seed coverage across representations AND their strength-0 references."""
    lookup = {(r["samples"], r["seed"], r["representation"], r["role"], r["strength"]): r
              for r in rows if r["case"] == "hbo_injection"}
    result = []
    for n in sorted({r["samples"] for r in rows}):
        for role in ("forward", "reverse"):
            for metric in METRICS:
                for strength in STRENGTHS[1:]:
                    changes = []
                    for seed in sorted({r["seed"] for r in rows}):
                        quartet = [lookup.get((n, seed, kind, role, s)) for kind in REPRESENTATIONS for s in (0., strength)]
                        if all(r is not None and r[metric] is not None for r in quartet):
                            changes.append((quartet[1][metric] - quartet[0][metric], quartet[3][metric] - quartet[2][metric]))
                    result.append(dict(samples=n, role=role, metric=metric, strength=strength, n_paired=len(changes),
                                       signed_median_delta=float(np.median([x[0] for x in changes])) if changes else None,
                                       envelope_median_delta=float(np.median([x[1] for x in changes])) if changes else None))
    return result


def plot_summary(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lengths = sorted({r["samples"] for r in summary if r["case"] == "hbo_injection"})
    fig, axes = plt.subplots(len(lengths), 2, figsize=(11, 3.8 * len(lengths)), squeeze=False)
    for i, n in enumerate(lengths):
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            for kind, color in (("signed", "#333333"), ("envelope", "#27628c")):
                rr = sorted([r for r in summary if r["case"] == "hbo_injection" and r["samples"] == n
                             and r["role"] == "forward" and r["metric"] == metric and r["representation"] == kind], key=lambda r: r["strength"])
                valid = [r for r in rr if r["median_delta"] is not None]
                xs = [r["strength"] for r in valid]
                ax.plot(xs, [r["median_delta"] for r in valid], "o-", color=color, label=kind)
                ax.fill_between(xs, [r["delta_q25"] for r in valid], [r["delta_q75"] for r in valid], color=color, alpha=.12)
            ax.axhline(0, color="gray", lw=.6)
            ax.set_title(f"{n} samples ({n / FS:.0f} s): {'NG-free fixed histories' if metric == 'ksg' else 'held-out linear reference'}")
            ax.set_xlabel("Injected component SD / original target SD")
            ax.set_ylabel("Paired CMI change (nats)" if metric == "ksg" else "Paired log MSE-ratio change")
            ax.legend()
    fig.suptitle("Representation pilot: median change from strength 0; bands = seed interquartile range")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, nargs="+", default=[1351], choices=[1351, 5000])
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), SCRIPTS / "continuous_joint_te.py", SCRIPTS / "injection/injection_core.py",
             SCRIPTS / "simulation/network_sim.py", SCRIPTS / "diagnose_joint_envelope_te.py",
             SCRIPTS / "validate_te_baseline.py", SCRIPTS / "evaluate_envelope_refinement.py",
             Path(get_p4()._get_core().__file__)]
    protocol = dict(version=2, seeds=args.seeds, strengths=STRENGTHS, sfreq=FS,
                    source=0, target=1, injected_lag=DEFAULT_LAG, embedding_dimension=2,
                    embedding_delay=TAU, burn_history=BURN_HISTORY, k=4,
                    exclusion="max(25, 2*max(training ACF delays across signed/envelope), embedding span); frozen from untouched first 1351 samples",
                    no_surrogate_inference=True, no_aggregation_change=True,
                    injection_calibration="gain and source centering fit on full training recording, frozen on evaluation; strength denotes training SD ratio",
                    recording_length=LONG_RECORD, generator="independent neural ROIs; realistic HRF/physiology/noise",
                    noise=Noise().to_json(),
                    fixed_offsets=dict(source=[DEFAULT_LAG, DEFAULT_LAG + TAU], target_past=[1, 1 + TAU], other_roi_past=[1, 1 + TAU]),
                    source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    manifest = OUT / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(protocol)):
        parser.error("Existing outputs have a different protocol/source hash; archive that directory before a changed run.")
    manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    for n in args.samples:
        write_csv(OUT / f"window_records_{n}.csv", window_records(n, range(args.seeds)))
    native = native_records(range(args.seeds))
    write_csv(OUT / "native_controls.csv", native)
    all_rows = []
    for p in sorted(OUT.glob("window_records_*.csv")):
        with p.open() as stream:
            for r in csv.DictReader(stream):
                for k in ("samples", "seed"):
                    r[k] = int(r[k])
                r["strength"] = float(r["strength"])
                for k in METRICS:
                    r[k] = float(r[k]) if r[k] else None
                all_rows.append(r)
    summary = summarize(all_rows + native)
    report = dict(protocol=protocol, summary=summary, paired_comparison=paired_comparison(all_rows),
                  limitations=["Exploratory 10-seed screen; no calibrated p-values, F1 or group AUC.",
                               "Fixed oracle histories differ from production learned histories.",
                               "Hilbert is applied within each window as in current pipeline; endpoint effects are not isolated.",
                               "Strength 0 retains shared physiology; native controls supply a defined independent null."])
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_summary(summary, OUT / "cross_method_te_lines_representation_injection.png")
    print(f"Saved records, summary and figure to {OUT}", flush=True)
    for r in report["paired_comparison"]:
        if r["role"] == "forward" and r["strength"] == 16:
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
