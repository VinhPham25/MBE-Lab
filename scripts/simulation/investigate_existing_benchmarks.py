"""Read-only audit and explicitly exploratory sensitivities of completed v2 simulations.

Writes a new investigation directory. Never edits old simulation outputs or
production aggregation/classification. Run long work in detached screen.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from group_discrimination import classify as C
from simulation import group_sim, network_sim

BASE = ROOT / "outputs/stage_e_transfer_entropy/simulated/network_v2"
OUT = BASE / "simulation_investigation_20261115"
METHODS = ("gc_stage_d", "gc_lagged", "method3_ng", "ng_free", "ng_free_cp2")
GROUP_PAIRS = ((4, 3), (0, 3))
PAIRS = [(s, t) for s in range(5) for t in range(5) if s != t]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Immutable artifact mismatch: {path}")
    if not path.exists():
        path.write_text(content)


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)


def inputs():
    return sorted([*BASE.glob("cohort/features_effect_*.npz"), *BASE.glob("cohort/chunks/*.pkl"),
                   BASE / "cohort/group_classification.csv", BASE / "cohort/group_edge_effect_sizes.csv",
                   BASE / "edges5/edge_recovery_per_realization.csv", BASE / "scaling/edge_recovery_vs_nodes.csv",
                   BASE / "simulation_summary.json"])


def freeze():
    OUT.mkdir(exist_ok=True)
    paths = [Path(__file__), ROOT / "scripts/simulation/run_duration_diagnostic.py",
             ROOT / "scripts/simulation/run_sim_benchmark.py", Path(group_sim.__file__), Path(network_sim.__file__),
             ROOT / "scripts/simulation/baselines.py", ROOT / "scripts/group_discrimination/classify.py",
             ROOT / "scripts/continuous_joint_te.py", ROOT / "scripts/injection/run_representation_pilot.py",
             ROOT / "scripts/injection/run_history_calibration.py", ROOT / "scripts/diagnose_joint_envelope_te.py",
             ROOT / "code/stage_e_transfer_entropy/joint_history_te.py",
             ROOT / "code/stage_e_transfer_entropy/phase_4/14_amplitude_dste.py",
             ROOT / "code/stage_e_transfer_entropy/phase_1/01_bivariate_dspte_core.py", ROOT / "config.yaml"]
    immutable(OUT / "protocol.json", dict(
        version=1, date="2026-11-15", exploratory_after_existing_results=True,
        input_hashes={str(p.relative_to(ROOT)): sha(p) for p in inputs()},
        source_hashes={str(p.relative_to(ROOT)): sha(p) for p in paths},
        questions=["Were S1/S2 runs completed?", "Does missing-trial propagation hide available information?",
                   "Does simpler modeling or more observation time help?", "Does parent screening cap edge recovery?"],
        archive_validation="Replay all NPZ means and all 198 saved observed LOSO AUCs from archived feature arrays",
        cohort_sensitivities=dict(aggregations=["stored_all", "stored_complete_cases", "matched_two_valid_trials"],
                                  feature_sets=["all20", "oracle_group_edges"],
                                  classifier="Original fixed logistic C=1 with fold-only imputation/scaling",
                                  validation="10 repeats of shared 3-fold stratification; average within-fold positive-negative concordance, weighted by held positive-negative pairs; no cross-fold score pooling",
                                  seeds=list(range(20261115, 20261125)),
                                  significance="Descriptive audit; no new superiority claim, hyperparameter selection or permutation p-values",
                                  oracle="Two known group edges and true generator weights are explanatory ceilings, not features available on real data"),
        duration_diagnostic=dict(seeds=10, settings=["clean", "realistic"], samples=[1351, 5000],
                                 edge=[4, 3], coupling_weights=[0., 1.], directions=["forward", "reverse"],
                                 representations=["signed", "envelope"], history_depths=[1, 2], gaps=[1, 25],
                                 rows_start=325, source_lag="Known planted 4->3 lag from original five-node graph, also used for reverse diagnostic",
                                 exclusions="Common signed/envelope ACF exclusion from no-edge training prefix, frozen across coupling, length, depth, gap and direction; never capped",
                                 paired_lengths="First 1351 samples and full 5000 samples from the same long recordings; Hilbert endpoints change with window length",
                                 estimator="Existing NG-free KSG k=4 and full-rank train-only whitening; same-history held-out linear source gain",
                                 inference="Observed feature response only; no surrogate p-values, detection rates, neural graph recovery or equivalence claim")))


def guard():
    protocol = json.loads((OUT / "protocol.json").read_text())
    for group in ("source_hashes", "input_hashes"):
        for path, expected in protocol[group].items():
            if sha(ROOT / path) != expected:
                raise ValueError(f"Changed frozen {group}: {path}")
    return protocol


def archived(effect):
    d = np.load(BASE / f"cohort/features_effect_{effect:g}.npz", allow_pickle=False)
    chunks = sorted((BASE / "cohort/chunks").glob(f"effect_{effect:g}_chunk_*.pkl"))
    assert len(chunks) == 20
    subs = sorted([s for p in chunks for s in pickle.loads(p.read_bytes())], key=lambda s: s["id"])
    assert len(subs) == len(d["ids"]) == 260
    for i, sub in enumerate(subs):
        assert sub["id"] == d["ids"][i] and sub["group"] == d["groups"][i]
        np.testing.assert_array_equal(sub["W"], d["weights"][i])
        for m in METHODS:
            np.testing.assert_array_equal(sub[f"feat_{m}"].mean(0), d[f"feat_{m}"][i])
    return d, subs


def cohort_ids(d):
    e = np.flatnonzero(d["groups"] == "Expert").tolist()
    n = np.flatnonzero(d["groups"] == "Novice").tolist()
    return {"S2_130": e[:70] + n[:60], **{f"S1_rep{r + 1:02d}": e[70 + 7*r:77 + 7*r] + n[60 + 6*r:66 + 6*r] for r in range(10)}}


def within_fold_auc(X, y):
    """Shared repeats; rankings compare subjects scored by the same fitted model."""
    repeat_scores = []
    for seed in range(20261115, 20261125):
        numerator, denominator = 0., 0
        for train, test in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y):
            model = C.make_classifier("logistic")
            model.fit(X[train], y[train])
            scores = model.decision_function(X[test])
            pos, neg = scores[y[test] == 1], scores[y[test] == 0]
            diff = pos[:, None] - neg[None, :]
            numerator += float(np.sum((diff > 0) + .5 * (diff == 0)))
            denominator += diff.size
        repeat_scores.append(numerator / denominator)
    return float(np.mean(repeat_scores)), list(map(float, repeat_scores))


def audit_cohorts():
    guard()
    old_rows = csv_rows(BASE / "cohort/group_classification.csv")
    assert len(old_rows) == 198
    comparison, coverage, replay = [], [], []
    for effect in (0., .5, 1.):
        d, subs = archived(effect)
        matrices = {m: np.asarray(d[f"feat_{m}"]) for m in METHODS}
        common_complete = np.logical_and.reduce([np.isfinite(x).all(1) for x in matrices.values()])
        matched = {m: np.full((260, 20), np.nan) for m in METHODS}
        for i, sub in enumerate(subs):
            valid = np.logical_and.reduce([np.isfinite(sub[f"feat_{m}"]).all(1) for m in METHODS])
            selected = np.flatnonzero(valid)[:2]
            if len(selected) == 2:
                for m in METHODS:
                    matched[m][i] = sub[f"feat_{m}"][selected].mean(0)
            coverage.append(dict(effect=effect, subject=sub["id"], group=sub["group"],
                                 requested_trials=len(valid), common_valid_trials=int(valid.sum()),
                                 stored_complete=bool(common_complete[i]), matched_two=len(selected) == 2,
                                 selected_trials=";".join(str(x + 1) for x in selected)))
        for cname, idx in cohort_ids(d).items():
            labels = np.array([int(d["groups"][i] == "Expert") for i in idx])
            for old in [r for r in old_rows if float(r["effect"]) == effect and r["cohort"] == cname]:
                X = d["total_windows"][idx, None] if old["method"] == "baseline_duration" else matrices[old["method"]][idx]
                auc = float(roc_auc_score(labels, C.loso_scores(C.usable_columns(X), labels, "logistic")))
                assert abs(auc - float(old["auc"])) <= 1e-12
                replay.append(dict(effect=effect, cohort=cname, method=old["method"], auc=auc))
            for aggregation in ("stored_all", "stored_complete_cases", "matched_two_valid_trials"):
                kept = idx if aggregation == "stored_all" else [i for i in idx if (common_complete[i] if aggregation == "stored_complete_cases" else np.isfinite(matched["ng_free"][i]).all())]
                y = np.array([int(d["groups"][i] == "Expert") for i in kept])
                for m in METHODS:
                    source = matched[m] if aggregation == "matched_two_valid_trials" else matrices[m]
                    for feature_set in ("all20", "oracle_group_edges"):
                        columns = list(range(20)) if feature_set == "all20" else [PAIRS.index(e) for e in GROUP_PAIRS]
                        X = source[np.ix_(kept, columns)]
                        auc, repeats = within_fold_auc(X, y)
                        comparison.append(dict(effect=effect, cohort=cname, size="10x" if cname.startswith("S2") else "1x",
                                               method=m, aggregation=aggregation, feature_set=feature_set,
                                               n=len(y), experts=int(y.sum()), novices=int((y == 0).sum()),
                                               auc=auc, repeat_aucs=json.dumps(repeats)))
                # Oracle true weights and duration share the very same retained subjects/folds.
                for m in ("oracle_weights", "duration"):
                    X = np.array([[d["weights"][i, s, t] for s, t in GROUP_PAIRS] for i in kept]) if m == "oracle_weights" else d["total_windows"][kept, None]
                    auc, repeats = within_fold_auc(X, y)
                    comparison.append(dict(effect=effect, cohort=cname, size="10x" if cname.startswith("S2") else "1x",
                                           method=m, aggregation=aggregation, feature_set="oracle_group_edges" if m == "oracle_weights" else "duration",
                                           n=len(y), experts=int(y.sum()), novices=int((y == 0).sum()), auc=auc,
                                           repeat_aucs=json.dumps(repeats)))
            print(f"effect={effect:g} {cname}: archived AUC replay and aggregation/validation diagnostics complete", flush=True)
    write_csv(OUT / "cohort_sensitivities.csv", comparison)
    write_csv(OUT / "cohort_trial_coverage.csv", coverage)
    immutable(OUT / "archive_auc_replay.json", dict(models=len(replay), max_abs_error=0., results=replay))


def summarize():
    p = guard()
    rows = csv_rows(OUT / "cohort_sensitivities.csv")
    grouped = {}
    for r in rows:
        key = (r["effect"], r["size"], r["method"], r["aggregation"], r["feature_set"])
        grouped.setdefault(key, []).append(r)
    summaries = [dict(effect=float(k[0]), size=k[1], method=k[2], aggregation=k[3], feature_set=k[4],
                      cohorts=len(rr), auc_median=float(np.median([float(r["auc"]) for r in rr])),
                      auc_min=float(min(float(r["auc"]) for r in rr)), auc_max=float(max(float(r["auc"]) for r in rr)),
                      n_min=min(int(r["n"]) for r in rr), n_max=max(int(r["n"]) for r in rr)) for k, rr in grouped.items()]
    coverage = csv_rows(OUT / "cohort_trial_coverage.csv")
    counts = [dict(effect=e, subjects=sum(float(r["effect"]) == e for r in coverage),
                   stored_complete=sum(float(r["effect"]) == e and r["stored_complete"] == "True" for r in coverage),
                   matched_two=sum(float(r["effect"]) == e and r["matched_two"] == "True" for r in coverage)) for e in (0., .5, 1.)]
    immutable(OUT / "cohort_investigation_summary.json", dict(coverage=counts, sensitivities=summaries,
              provenance_limit="Original archives lack execution-time source hashes; archived trial-to-mean and saved-AUC replay verify internal integrity, not complete historical source provenance",
              protocol_sha256=sha(OUT / "protocol.json")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("freeze", "cohort", "summarize"), required=True)
    args = ap.parse_args()
    if args.stage == "freeze": freeze()
    elif args.stage == "cohort": audit_cohorts()
    else: summarize()


if __name__ == "__main__":
    main()
