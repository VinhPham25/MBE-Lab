"""Research-only paired waveform/amplitude controls at a one-second history gap.

Two observation laws share smooth latent Gaussian dynamics: signed waveform,
and positive amplitude modulation of independent narrowband carriers. Nulls
simulate targets with fixed observed source/drivers, never source shifts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.signal import hilbert, lfilter, periodogram

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from continuous_joint_te import ksg_cmi
from injection.run_history_calibration import (
    History, clopper_pearson, history_pair, matrices, predictability,
    signed_ar, upper_tail_p,
)
from injection.run_representation_pilot import ROOT, common_exclusion, write_csv

OUT = ROOT / "outputs/stage_e_transfer_entropy/simulated/network_v2/smooth_representation_controls"
FS, N, WARMUP, LAG = 25, 1351, 2000, 50
HISTORY = History("embedded_conditional_gap25", 2, True, 25)
COUPLINGS = (0., .0015, .006)
KINDS = ("signed", "envelope")
LAWS = ("waveform", "amplitude")


def ar_coefficients(radius=.98, frequency=.12):
    return np.array([2 * radius * np.cos(2 * np.pi * frequency / FS), -radius ** 2])


AR = ar_coefficients()
DRIVER_AR = ar_coefficients(.97, .08)


def unit_innovation(ar):
    transition = np.array([ar, [1., 0.]])
    covariance = solve_discrete_lyapunov(transition, np.diag([1., 0.]))
    return float(1 / np.sqrt(covariance[0, 0]))


SIGMA = unit_innovation(AR)


def spectral_radius(ar):
    return float(np.max(np.abs(np.roots(np.r_[1., -np.asarray(ar)]))))


def recordings(seed, coupling, split):
    """Independent realizations; retain extra observed drivers for null warmup."""
    rng = np.random.default_rng([20261114, 903, seed, split])
    size = N + 2 * WARMUP
    z = lfilter([unit_innovation(DRIVER_AR)], np.r_[1., -DRIVER_AR],
                rng.normal(size=(3, size)), axis=1)
    common = .001 * np.r_[0., z[0, :-1]]
    x = lfilter([1.], np.r_[1., -AR], common + SIGMA * rng.normal(size=size))
    lagged_x = np.r_[np.zeros(LAG), x[:-LAG]]
    y = lfilter([1.], np.r_[1., -AR],
                common + coupling * lagged_x + SIGMA * rng.normal(size=size))
    latent = np.vstack([x, y, z])[:, WARMUP:]
    # Carriers are independent of latent processes and of each other.
    phases = rng.uniform(-np.pi, np.pi, 5)
    frequencies = np.array([.31, .37, .29, .41, .43])
    t = np.arange(latent.shape[1]) / FS
    carrier = np.cos(2 * np.pi * frequencies[:, None] * t + phases[:, None])
    return latent, carrier


def observe(latent, carrier, law):
    if law == "waveform":
        return latent.copy()
    if law == "amplitude":
        # A known modulation law, not an assumed identity of Hilbert and latent A.
        return np.exp(.2 * latent) * carrier
    raise ValueError(law)


def represent(data, kind):
    if kind == "signed":
        return data.copy()
    if kind == "envelope":
        return np.abs(hilbert(data, axis=-1))
    raise ValueError(kind)


def fit_target(training, full=False):
    """Fit observed signed waveform AR(2), with/without the delayed source term."""
    t = np.arange(LAG, training.shape[1])
    columns = [np.ones(len(t)), training[1, t - 1], training[1, t - 2]]
    columns.extend(training[2:, t - 1])
    if full:
        columns.append(training[0, t - LAG])
    design = np.column_stack(columns)
    coef = np.linalg.lstsq(design, training[1, t], rcond=None)[0]
    residual = training[1, t] - design @ coef
    sigma = float(np.sqrt(np.sum(residual ** 2) / (len(t) - len(coef))))
    ar = coef[1:3]
    return dict(intercept=float(coef[0]), ar=ar.tolist(), drivers=coef[3:6].tolist(),
                sigma=sigma, spectral_radius=spectral_radius(ar),
                fitted_source_coefficient=float(coef[6]) if full else None,
                residual_lag1=float(np.corrcoef(residual[1:], residual[:-1])[0, 1]))


def oracle_parameters():
    return dict(intercept=0., ar=AR.tolist(), drivers=[.001, 0., 0.], sigma=SIGMA,
                spectral_radius=spectral_radius(AR), fitted_source_coefficient=None,
                residual_lag1=0.)


def simulate_target(observed, params, innovations):
    """Rebuild target recursively, preserve all source/driver samples; no clipping."""
    if params["spectral_radius"] >= .995:
        raise ValueError("AR(2) spectral radius fails preset <0.995 stability margin")
    if not np.isfinite(params["sigma"]) or params["sigma"] <= 0:
        raise ValueError("Invalid innovation scale")
    a, b = params["ar"]
    driver = params["intercept"] + np.asarray(params["drivers"]) @ observed[2:, :-1]
    drive = driver[1:] + params["sigma"] * innovations[2:]
    # scipy's delay state for y(t)=a*y(t-1)+b*y(t-2)+drive(t).
    initial = [a * observed[1, 1] + b * observed[1, 0], b * observed[1, 1]]
    values, _ = lfilter([1.], [1., -a, -b], drive, zi=initial)
    return np.r_[observed[1, :2], values]


def statistic(pair, seed, exclusion, target=None):
    return float(ksg_cmi(*matrices(pair, target=target)[0], k=4,
                         theiler=exclusion, times=pair["times"], seed=seed)["cmi_nats"])


def spectral_f95(row):
    frequencies, power = periodogram(row, fs=FS)
    return float(frequencies[np.searchsorted(np.cumsum(power), .95 * power.sum())])


def gaussian_truth(coupling, size=10000):
    """Population waveform CMI via converged linear impulse-response covariance.

    Independent unit white innovations drive X, Y and three observed drivers.
    This is not a truth formula for Hilbert amplitude or the modulation law.
    """
    impulse = np.r_[1., np.zeros(size - 1)]
    h = lfilter([1.], np.r_[1., -AR], impulse)
    g = lfilter([1.], np.r_[1., -DRIVER_AR], impulse)
    response = np.zeros((5, 5, size))
    for region in range(2, 5):
        response[region, region] = unit_innovation(DRIVER_AR) * g
    response[0, 0] = SIGMA * h
    response[0, 2] = lfilter([.001], np.r_[1., -AR], np.r_[0., response[2, 2, :-1]])
    response[1, 1] = SIGMA * h
    response[1, 2] = response[0, 2]
    for innovation in range(5):
        delayed = np.r_[np.zeros(LAG), response[0, innovation, :-LAG]]
        response[1, innovation] += lfilter([coupling], np.r_[1., -AR], delayed)
    features = [(1, 0), (1, 25), (1, 50)]
    features += [(region, offset) for region in range(2, 5) for offset in (25, 50)]
    features += [(0, 50), (0, 75)]
    cov = np.empty((len(features), len(features)))
    for i, (region_i, offset_i) in enumerate(features):
        for j, (region_j, offset_j) in enumerate(features):
            delta = offset_i - offset_j
            left, right = response[region_i], response[region_j]
            cov[i, j] = np.sum(left[:, :size - delta] * right[:, delta:]) if delta >= 0 else np.sum(left[:, -delta:] * right[:, :size + delta])
    def conditional_variance(indices):
        return float(cov[0, 0] - cov[0, indices] @ np.linalg.solve(cov[np.ix_(indices, indices)], cov[indices, 0]))
    reduced = conditional_variance(list(range(1, 9)))
    full = conditional_variance(list(range(1, 11)))
    return dict(coupling=coupling, waveform_cmi_nats=float(.5 * np.log(reduced / full)),
                conditional_variance_reduced=reduced, conditional_variance_full=full,
                impulse_samples=size)


def case(seed, coupling, law, draws):
    train, train_carrier = recordings(seed, coupling, 0)
    test, test_carrier = recordings(seed, coupling, 1)
    training = observe(train, train_carrier, law)[:, -N:]
    evaluation = observe(test, test_carrier, law)[:, -N:]
    # Exclusion is selected from untouched no-edge TRAINING only, paired across
    # strengths and representations. No cap or evaluation-selected cutoff.
    baseline, baseline_carrier = recordings(seed, 0., 0)
    exclusion, delays = common_exclusion(observe(baseline, baseline_carrier, law)[:, -N:])
    pairs = {kind: history_pair(represent(evaluation, kind), represent(training, kind), HISTORY, LAG)
             for kind in KINDS}
    params = {"oracle": oracle_parameters()}
    # Fitting latent log-amplitudes would be an unavailable oracle on real HbO.
    # Do not present that as a practical amplitude null.
    if law == "waveform":
        params.update(reduced=fit_target(training), full_remove=fit_target(training, full=True))
    rows = []
    for kind, pair in pairs.items():
        base = dict(seed=seed, law=law, coupling=coupling, representation=kind,
                    samples=N, gap_samples=HISTORY.gap, joint_dimension=11,
                    theiler_samples=exclusion, aligned_rows=len(pair["times"]),
                    training_acf_delays=json.dumps(delays),
                    target_f95_hz=spectral_f95(evaluation[1]),
                    envelope_latent_amplitude_correlation=(float(np.corrcoef(np.abs(hilbert(evaluation[1])), np.exp(.2 * test[1, -N:]))[0, 1]) if law == "amplitude" else None),
                    **predictability(*matrices(pair), HISTORY.depth))
        try:
            observed = statistic(pair, seed, exclusion)
            observed_reason = ""
        except (ValueError, np.linalg.LinAlgError) as exc:
            observed, observed_reason = None, str(exc)
        for method, p in params.items():
            reason, stats = observed_reason, []
            if observed is not None:
                rng = np.random.default_rng([20261114, 1113, seed])
                try:
                    for draw in range(draws):
                        target_latent = simulate_target(test, p, rng.normal(size=test.shape[1]))
                        target_signal = (target_latent if law == "waveform" else
                                         np.exp(.2 * target_latent) * test_carrier[1])[-N:]
                        target = represent(target_signal, kind)
                        # Identical jitter seed for observed/surrogates: a common
                        # deterministic statistic under the oracle null.
                        stats.append(statistic(pair, seed, exclusion, target))
                except (ValueError, np.linalg.LinAlgError) as exc:
                    reason = str(exc)
            p_value = upper_tail_p(observed, stats) if len(stats) == draws else None
            rows.append(dict(**base, null_method=method, observed=observed,
                             null_mean=float(np.mean(stats)) if stats else None,
                             p_value=p_value, reject_05=p_value <= .05 if p_value is not None else None,
                             draws_requested=draws, draws_valid=len(stats), unavailable_reason=reason,
                             null_parameters=json.dumps(p, sort_keys=True)))
    return rows


def audit_ar1():
    """Mechanism check on entry 08's exact twenty strong-coupling training seeds."""
    rows = []
    for seed in range(10000, 10020):
        tr = signed_ar(seed, coupling=.5, shared=True)
        t = np.arange(50, tr.shape[1])
        reduced = np.column_stack([np.ones(len(t)), tr[1, t - 1], tr[2:, t - 1].T])
        for method, design in (("reduced", reduced),
                               ("full_remove", np.column_stack([reduced, tr[0, t - 50]]))):
            coef = np.linalg.lstsq(design, tr[1, t], rcond=None)[0]
            residual = tr[1, t] - design @ coef
            rows.append(dict(seed=seed, method=method, autoregression=float(coef[1]),
                             passes_margin=abs(coef[1]) < .995,
                             source_coefficient=float(coef[-1]) if method == "full_remove" else None,
                             innovation_sd=float(np.sqrt(np.mean(residual ** 2))),
                             residual_lag1=float(np.corrcoef(residual[1:], residual[:-1])[0, 1])))
    return rows


def summarize(rows):
    result = []
    groups = sorted({(r["law"], float(r["coupling"]), r["representation"], r["null_method"]) for r in rows})
    for law, coupling, kind, method in groups:
        subset = [r for r in rows if (r["law"], float(r["coupling"]), r["representation"], r["null_method"]) ==
                  (law, coupling, kind, method)]
        valid = [r for r in subset if r["p_value"] not in (None, "")]
        rejected = sum(float(r["p_value"]) <= .05 for r in valid)
        lo, hi = clopper_pearson(rejected, len(valid))
        yield_lo, yield_hi = clopper_pearson(rejected, len(subset))
        available = [r for r in subset if r["observed"] not in (None, "")]
        result.append(dict(law=law, coupling=coupling, representation=kind, null_method=method,
                           requested=len(subset), available=len(valid), rejected=rejected,
                           rejection_rate=rejected / len(valid) if valid else None,
                           ci95_low=lo, ci95_high=hi,
                           returned_detection_yield=rejected / len(subset),
                           yield_ci95_low=yield_lo, yield_ci95_high=yield_hi,
                           median_observed=float(np.median([float(r["observed"]) for r in available])) if available else None,
                           median_own_r2=float(np.median([float(r["own_r2"]) for r in subset])),
                           median_target_f95_hz=float(np.median([float(r["target_f95_hz"]) for r in subset]))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--null-reps", type=int, default=100)
    parser.add_argument("--power-reps", type=int, default=20)
    parser.add_argument("--draws", type=int, default=39)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error("Counts must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), SCRIPTS / "injection/run_history_calibration.py",
             SCRIPTS / "injection/run_representation_pilot.py", SCRIPTS / "continuous_joint_te.py",
             SCRIPTS / "diagnose_joint_envelope_te.py", SCRIPTS / "evaluate_envelope_refinement.py",
             ROOT / "code/stage_e_transfer_entropy/phase_4/14_amplitude_dste.py",
             ROOT / "code/stage_e_transfer_entropy/phase_1/01_bivariate_dspte_core.py"]
    protocol = dict(version=1, null_reps=args.null_reps, power_reps=args.power_reps,
                    draws=args.draws, alpha=.05, n=N, fs=FS, history=vars(HISTORY), source_lag=LAG,
                    couplings=list(COUPLINGS), laws=list(LAWS), ar=AR.tolist(), driver_ar=DRIVER_AR.tolist(),
                    innovation_sd=SIGMA, shared_coefficient=.001, target_warmup=WARMUP,
                    amplitude_log_scale=.2, carrier_hz=[.31, .37, .29, .41, .43],
                    stability_margin=.995, k=4, row_start=325,
                    exclusion="maximum 25, twice largest training ACF delay across both representations, history span; baseline only; no cap",
                    null_hypothesis="No direct latent X(t-50) term; not necessarily zero representation CMI at gap25",
                    source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    manifest = OUT / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        parser.error("Protocol/source mismatch; use a separate output directory")
    manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    write_csv(OUT / "ar1_stability_audit.csv", audit_ar1())
    write_csv(OUT / "waveform_population_cmi.csv", [gaussian_truth(b) for b in COUPLINGS])
    path = OUT / "calibration_records.csv"
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    completed = {(r["law"], int(r["seed"]), float(r["coupling"])) for r in rows}
    jobs = [(seed, 0., law) for law in LAWS for seed in range(20000, 20000 + args.null_reps)]
    jobs += [(seed, b, law) for law in LAWS for b in COUPLINGS[1:]
             for seed in range(30000, 30000 + args.power_reps)]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(case, seed, coupling, law, args.draws) for seed, coupling, law in jobs
                   if (law, seed, coupling) not in completed]
        for index, future in enumerate(as_completed(futures), len(completed) + 1):
            rows.extend(future.result())
            write_csv(path.with_suffix(".tmp"), rows)
            path.with_suffix(".tmp").replace(path)
            if index % 10 == 0:
                print(f"controls {index}/{len(jobs)}: {time.perf_counter() - start:.0f}s", flush=True)
    report = dict(protocol=protocol, calibration=summarize(rows),
                  limitations=["Defined smooth Gaussian dynamics, not an HRF/neural or real-data validation.",
                               "Amplitude-law null is oracle-only; no practical fitted amplitude null is validated.",
                               "Gap25 is a one-second prediction question, not the original gap1 estimand.",
                               "No direct latent edge need not mean zero observed representation CMI.",
                               "Full-fit/remove-source is a candidate; stable fits alone do not prove valid surrogates.",
                               "No parameter/threshold tuning, signed Method 3/CP2, cohort or production change."])
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Completed {len(jobs)} data replicates, {len(rows)} test records", flush=True)
    for item in report["calibration"]:
        print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
