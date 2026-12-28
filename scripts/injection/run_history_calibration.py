"""Signed-signal history, predictability and conditional-null diagnostics.

Research controls only. Reuses the representation pilot recordings and KSG;
does not change production TE, its fitted null, or trial aggregation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.stats import beta

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from injection.run_representation_pilot import (
    BURN_HISTORY, FS, ROOT, STRENGTHS, TAU, base_recordings, common_exclusion,
    fixed_pair, inject_paired, scaled_matrices, write_csv,
)
from continuous_joint_te import estimator_inputs, ksg_cmi, pair_inputs
from diagnose_joint_envelope_te import native_fixture

OUT = ROOT / "outputs/stage_e_transfer_entropy/simulated/network_v2/history_calibration"


@dataclass(frozen=True)
class History:
    name: str
    depth: int
    others: bool
    gap: int = 1


HISTORIES = tuple(History(f"{name}_gap{gap}", depth, others, gap)
                  for gap in (1, 25)
                  for name, depth, others in (("scalar_bivariate", 1, False),
                                              ("embedded_bivariate", 2, False),
                                              ("scalar_conditional", 1, True),
                                              ("embedded_conditional", 2, True)))
CALIBRATION_HISTORIES = (HISTORIES[2], HISTORIES[3])


def history_pair(data, training, history, lag):
    """Common physical rows (325 onward), training-only transforms, causal histories."""
    initial = fixed_pair(data, training, "signed", 0, 1, lag, 0)
    prepared = dict(initial["prepared"])
    # Retain the common 25-sample alignment/crop even for scalar histories.
    prepared.update(d=history.depth,
                    vectors=[v[:, :history.depth] for v in prepared["vectors"]],
                    training_vectors=[v[:, :history.depth] for v in prepared["training_vectors"]])
    lags = np.full((5, 5), history.gap, dtype=int)
    lags[0, 1] = lag
    pair = pair_inputs(prepared, 0, 1, lags=lags)
    pair["yp"] = prepared["vectors"][1][pair["t"] - history.gap]
    pair["ypt"] = prepared["training_vectors"][1][pair["t"] - history.gap]
    pair["history"] = history
    return pair


def matrices(pair, target=None):
    if target is not None:
        pair = dict(pair)
        t, h = pair["times"], pair["history"]
        pair["y"] = np.column_stack([target[t - j * TAU] for j in pair["keep_target"]])
        pair["yp"] = np.column_stack([target[t - h.gap - j * TAU] for j in range(h.depth)])
    evaluation, training = scaled_matrices(pair)
    if not pair["history"].others:
        evaluation = (*evaluation[:2], evaluation[2][:, :pair["history"].depth])
        training = (*training[:2], training[2][:, :pair["history"].depth])
    return evaluation, training


def predictability(evaluation, training, own_columns):
    x, y, z = evaluation
    xt, yt, zt = training
    def mse(features, fitted_features):
        a = np.column_stack([np.ones(len(features)), features])
        at = np.column_stack([np.ones(len(fitted_features)), fitted_features])
        coef = np.linalg.lstsq(at, yt, rcond=None)[0]
        return float(np.mean((y - a @ coef) ** 2))
    baseline = float(np.mean((y - yt.mean()) ** 2))
    own = mse(z[:, :own_columns], zt[:, :own_columns])
    reduced = mse(z, zt)
    full = mse(np.column_stack([z, x]), np.column_stack([zt, xt]))
    if min(baseline, own, reduced, full) <= 0:
        raise ValueError("Degenerate prediction error")
    return dict(baseline_mse=baseline, own_mse=own, conditioned_mse=reduced, full_mse=full,
                own_r2=1 - own / baseline, conditioned_r2=1 - reduced / baseline,
                full_r2=1 - full / baseline, source_log_mse_gain=float(np.log(reduced / full)))


def observed_row(data, training, history, lag, theiler, seed):
    pair = history_pair(data, training, history, lag)
    ev, tr = matrices(pair)
    x, y, z = ev
    row = dict(history=history.name, gap_samples=history.gap, depth=history.depth,
               other_regions=3 if history.others else 0, aligned_rows=len(x),
               joint_dimension=x.shape[1] + y.shape[1] + z.shape[1],
               theiler_samples=theiler, ksg=None, ksg_reason="",
               **predictability(ev, tr, history.depth))
    try:
        result = ksg_cmi(x, y, z, k=4, theiler=theiler, times=pair["times"], seed=seed)
        row.update(ksg=float(result["cmi_nats"]), eligible_neighbors=result["min_eligible_neighbors"])
    except (ValueError, np.linalg.LinAlgError) as exc:
        row.update(ksg_reason=str(exc), eligible_neighbors=0)
    return row


def run_histories(seeds):
    rows = []
    for seed in range(seeds):
        training, evaluation = base_recordings(seed)
        exclusion, _ = common_exclusion(training)
        for n in (1351, 5000):
            for strength in STRENGTHS:
                tr, ev, _, _ = inject_paired(training, evaluation, strength)
                for history in HISTORIES:
                    rows.append(dict(case="hbo", samples=n, seed=seed, strength=strength,
                                     truth_cmi=None,
                                     **observed_row(ev[:, :n], tr[:, :n], history, 50, exclusion, seed)))
            for edge in (False, True):
                tr, _, _, meta = native_fixture(50000 + seed, n, edge)
                ev, _, _, _ = native_fixture(60000 + seed, n, edge)
                # Log of this existing positive fixture is exactly signed Gaussian.
                tr, ev = np.log(tr), np.log(ev)
                for history in HISTORIES:
                    rows.append(dict(case="gaussian_edge" if edge else "gaussian_null", samples=n,
                                     seed=seed, strength=int(edge), truth_cmi=meta["population_scalar_te_nats"],
                                     **observed_row(ev, tr, history, meta["lag_samples"], 25, seed)))
        write_csv(OUT / "history_records.csv", rows)
        print(f"history seed {seed + 1}/{seeds} complete", flush=True)
    return rows


def signed_ar(seed, n=1351, coupling=0., shared=True, split=0):
    """Defined signed Markov law; Y_t indep X_past given Y_(t-1), Z_(t-1) under H0."""
    rng = np.random.default_rng([20261114, 987, seed, split])
    size, burn = n + 1000, 1000
    z = lfilter([np.sqrt(1 - .95 ** 2)], [1, -.95], rng.normal(size=(3, size)), axis=1)
    past_z = np.column_stack([z[:, 0], z[:, :-1]])
    common = .25 * past_z[0] if shared else np.zeros(size)
    x = lfilter([1], [1, -.9], common + .5 * rng.normal(size=size))
    delayed_x = np.r_[np.zeros(50), x[:-50]]
    y = lfilter([1], [1, -.9], common + coupling * delayed_x + .5 * rng.normal(size=size))
    return np.vstack([x, y, z])[:, burn:]


def fit_signed_null(training):
    """Reduced signed AR(1)+observed-driver target model, fit on training only."""
    design = np.column_stack([np.ones(training.shape[1] - 1), training[1, :-1], training[2:, :-1].T])
    target = training[1, 1:]
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = target - design @ coef
    if abs(coef[1]) >= .995:
        raise ValueError("Fitted signed target null is not stably stationary")
    sigma = float(np.sqrt(np.sum(residual ** 2) / (len(target) - len(coef))))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid fitted innovation scale")
    return dict(intercept=float(coef[0]), autoregression=float(coef[1]), drivers=coef[2:].tolist(), sigma=sigma)


def null_target(observed, params, rng):
    """Preserve the observed drivers and signed target autoregression; remove direct X input."""
    z = observed[2:]
    lagged_z = np.column_stack([z[:, 0], z[:, :-1]])
    drive = params["intercept"] + np.asarray(params["drivers"]) @ lagged_z
    drive = drive + params["sigma"] * rng.normal(size=observed.shape[1])
    values, _ = lfilter([1], [1, -params["autoregression"]], drive,
                        zi=[params["autoregression"] * observed[1, 0]])
    return values


def upper_tail_p(observed, null):
    null = np.asarray(null, float)
    if not np.isfinite(observed) or not len(null) or not np.isfinite(null).all():
        raise ValueError("Observed and all requested null statistics must be finite")
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def calibration_case(seed, shared, coupling, draws):
    training = signed_ar(seed, coupling=coupling, shared=shared, split=0)
    evaluation = signed_ar(seed, coupling=coupling, shared=shared, split=1)
    pairs = {h.name: history_pair(evaluation, training, h, 50) for h in CALIBRATION_HISTORIES}
    observed = {name: ksg_cmi(*matrices(p)[0], k=4, theiler=50, times=p["times"], seed=seed)["cmi_nats"]
                for name, p in pairs.items()}
    oracle = dict(intercept=0., autoregression=.9, drivers=[.25 if shared else 0., 0., 0.], sigma=.5)
    params = {"oracle": oracle}
    fitted_reason = ""
    try:
        params["fitted"] = fit_signed_null(training)
    except ValueError as exc:
        fitted_reason = str(exc)
    results = []
    for method in ("oracle", "fitted"):
        stats = {name: [] for name in pairs}
        failures = {name: "" for name in pairs}
        if method in params:
            # Same standard-normal innovations pair oracle/fitted comparisons.
            rng = np.random.default_rng([20261114, 765, seed, int(shared), int(coupling * 1000)])
            for draw in range(draws):
                target = null_target(evaluation, params[method], rng)
                for name, pair in pairs.items():
                    try:
                        stat = ksg_cmi(*matrices(pair, target=target)[0], k=4, theiler=50,
                                       times=pair["times"], seed=draw)["cmi_nats"]
                        stats[name].append(float(stat))
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        failures[name] = str(exc)
        for history in CALIBRATION_HISTORIES:
            name = history.name
            valid = len(stats[name]) == draws
            p = upper_tail_p(observed[name], stats[name]) if valid else None
            results.append(dict(seed=seed, case="shared_driver_ar" if shared else "independent_ar",
                                coupling=coupling, samples=1351, history=name,
                                joint_dimension=6 if history.depth == 1 else 11,
                                null_method=method, draws_requested=draws, draws_valid=len(stats[name]),
                                observed=float(observed[name]), p_value=p,
                                reject_05=(p <= .05) if p is not None else None,
                                unavailable_reason=failures[name] or (fitted_reason if method == "fitted" else ""),
                                null_parameters=json.dumps(params[method], sort_keys=True) if method in params else ""))
    return results


def run_calibration(reps, power_reps, draws, workers=4):
    path = OUT / "calibration_records.csv"
    rows = []
    if path.exists():
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            r.update(seed=int(r["seed"]), coupling=float(r["coupling"]),
                     p_value=float(r["p_value"]) if r["p_value"] else None)
    completed = {(r["seed"], r["case"], r["coupling"]) for r in rows}
    jobs = [(seed, shared, 0.) for shared in (False, True) for seed in range(reps)]
    jobs += [(10000 + seed, True, coupling) for coupling in (.2, .5) for seed in range(power_reps)]
    remaining = [(seed, shared, coupling) for seed, shared, coupling in jobs
                 if (seed, "shared_driver_ar" if shared else "independent_ar", coupling) not in completed]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(calibration_case, seed, shared, coupling, draws)
                   for seed, shared, coupling in remaining]
        for i, future in enumerate(as_completed(futures), start=len(completed) + 1):
            rows.extend(future.result())
            write_csv(path.with_suffix(".tmp"), rows)
            path.with_suffix(".tmp").replace(path)
            if i % 10 == 0:
                print(f"calibration {i}/{len(jobs)}: {time.perf_counter() - start:.0f}s elapsed", flush=True)
    return rows


def clopper_pearson(k, n):
    if not n:
        return None, None
    return (float(beta.ppf(.025, k, n - k + 1)) if k else 0.,
            float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.)


def summarize_calibration(rows):
    summary = []
    groups = sorted({(r["case"], float(r["coupling"]), r["history"], r["null_method"]) for r in rows})
    for case, coupling, history, method in groups:
        rr = [r for r in rows if (r["case"], float(r["coupling"]), r["history"], r["null_method"]) == (case, coupling, history, method)]
        pp = [float(r["p_value"]) for r in rr if r["p_value"] is not None]
        flags = sum(p <= .05 for p in pp)
        lo, hi = clopper_pearson(flags, len(pp))
        summary.append(dict(case=case, coupling=coupling, history=history, null_method=method,
                            n_total=len(rr), n_valid=len(pp), rejections=flags,
                            rejection_rate=flags / len(pp) if pp else None,
                            ci95_low=lo, ci95_high=hi,
                            measure="false_alarm" if coupling == 0 else "power"))
    return summary


def summarize_histories(rows):
    summary = []
    groups = sorted({(r["case"], int(r["samples"]), float(r["strength"]), r["history"]) for r in rows})
    for case, n, strength, history in groups:
        rr = [r for r in rows if (r["case"], int(r["samples"]), float(r["strength"]), r["history"]) == (case, n, strength, history)]
        baseline_case = "gaussian_null" if case.startswith("gaussian") else case
        baseline = {int(r["seed"]): r for r in rows if r["case"] == baseline_case and int(r["samples"]) == n
                    and float(r["strength"]) == 0 and r["history"] == history}
        valid = [r for r in rr if r["ksg"] is not None]
        changes = [r["ksg"] - baseline[int(r["seed"])]["ksg"] for r in valid
                   if int(r["seed"]) in baseline and baseline[int(r["seed"])]["ksg"] is not None]
        median = lambda key: float(np.median([float(r[key]) for r in rr]))
        summary.append(dict(case=case, samples=n, strength=strength, history=history,
                            joint_dimension=int(rr[0]["joint_dimension"]), n_total=len(rr), n_valid=len(valid),
                            median_ksg=float(np.median([r["ksg"] for r in valid])) if valid else None,
                            median_delta=float(np.median(changes)) if changes else None,
                            median_own_r2=median("own_r2"), median_conditioned_r2=median("conditioned_r2"),
                            median_full_r2=median("full_r2"), median_source_log_mse_gain=median("source_log_mse_gain"),
                            truth_cmi=rr[0]["truth_cmi"]))
    return summary


def read_histories():
    with (OUT / "history_records.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for key in ("ksg", "truth_cmi"):
            r[key] = float(r[key]) if r[key] else None
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "history", "calibration"], default="all")
    parser.add_argument("--history-seeds", type=int, default=10)
    parser.add_argument("--calibration-reps", type=int, default=100)
    parser.add_argument("--power-reps", type=int, default=20)
    parser.add_argument("--draws", type=int, default=39)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.history_seeds, args.calibration_reps, args.power_reps, args.draws, args.workers) < 1:
        parser.error("Counts must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), SCRIPTS / "injection/run_representation_pilot.py", SCRIPTS / "continuous_joint_te.py",
             SCRIPTS / "simulation/network_sim.py", SCRIPTS / "diagnose_joint_envelope_te.py"]
    protocol = dict(version=1, history_seeds=args.history_seeds, calibration_reps=args.calibration_reps,
                    power_reps=args.power_reps, draws=args.draws, alpha=.05,
                    histories=[asdict(h) for h in HISTORIES], calibration_histories=[asdict(h) for h in CALIBRATION_HISTORIES],
                    calibration_samples=1351, calibration_theiler=50, calibration_model="signed AR(1), source/target a=.9, driver a=.95, innovations SD=.5; shared driver coefficient=.25",
                    calibration_couplings=[0., .2, .5], no_threshold_tuning=True,
                    source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    manifest = OUT / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        parser.error("Protocol/source hash mismatch; archive existing output before a changed run")
    manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    if args.stage in ("all", "history"):
        run_histories(args.history_seeds)
    if args.stage in ("all", "calibration"):
        calibration = run_calibration(args.calibration_reps, args.power_reps, args.draws, args.workers)
    else:
        calibration = []
    result = dict(protocol=protocol,
                  history=summarize_histories(read_histories()) if (OUT / "history_records.csv").exists() else [],
                  calibration=summarize_calibration(calibration),
                  limitations=["Diagnostic fixed histories; no production change or cohort rerun.",
                               "Known Gaussian CMI isolates estimator bias; changes in HbO conditioning can change the estimand.",
                               "AR controls validate only the stated signed Markov laws, not realistic HbO or corrected real recordings.",
                               "Power uses 20 replicates per nonzero coupling; report uncertainty, not a general detection guarantee."])
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved history/calibration results to {OUT}", flush=True)
    for row in result["calibration"]:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
