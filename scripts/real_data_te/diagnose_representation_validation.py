"""Post-outcome validation audit: held Expert/Novice pairs share one fitted model.

This does not replace the frozen LOSO endpoint. It checks fold-dependent class
balance after uninformative LOSO baselines produced inverted pooled rankings.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from real_data_te.run_representation_comparison import OUT, KINDS, guard, immutable_json, sha
from group_discrimination.classify import make_classifier, relabelings

DEST = OUT / "posthoc_validation_audit"


def pair_ranking(X, labels, return_margins=False):
    margins = []
    for expert in np.flatnonzero(labels == 1):
        for novice in np.flatnonzero(labels == 0):
            train = np.ones(len(labels), bool)
            train[[expert, novice]] = False
            model = make_classifier("logistic")
            model.fit(X[train], labels[train])
            scores = model.decision_function(X[[expert, novice]])
            margins.append(float(scores[0] - scores[1]))
    values = np.array(margins)
    auc = float(np.mean((values > 0) + .5 * (values == 0)))
    return (auc, margins) if return_margins else auc


def null_job(args):
    X, labels = args
    return pair_ranking(X, labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    protocol = guard()
    report = json.loads((OUT / "study_summary.json").read_text())
    DEST.mkdir(exist_ok=True)
    immutable_json(DEST / "protocol.json", dict(
        post_outcome=True, trigger="Pooled LOSO AUC inversion and ROI-mask baseline AUC=0; varying held-out-fold class proportions can distort pooled rankings",
        source_sha256=sha(__file__), parent_study_sha256=sha(OUT / "study_summary.json"),
        parent_protocol_sha256=sha(OUT / "protocol.json"),
        validation="Leave one Expert and one Novice out; compare held pair scores within the same fitted model; average pair concordance, half credit for ties",
        models="Same fixed logistic/imputation/scaling as primary; no feature or hyperparameter selection",
        settings="All eight frozen scope/gap/trial settings; no outcome-dependent selection",
        significance="Exact balanced label permutations for primary available-ROI / 1-second / trial-1 setting only",
        uncertainty="Dependent held pairs; no independent-binomial intervals; does not replace primary LOSO or establish superiority"))
    feature_rows = list(csv.DictReader((OUT / "subject_features.csv").open()))
    results = []
    for entry in report["results"]:
        ids = [r["subject"] for r in entry["coverage"] if r["included"]]
        labels = np.array([int(next(s["group"] for s in protocol["subjects"] if s["subject"] == sub) == "Expert") for sub in ids])
        result = dict(scope=entry["scope"], gap_samples=entry["gap_samples"], trials=entry["trials"], subjects=ids,
                      paired_folds=int(labels.sum() * (labels == 0).sum()), representations={})
        for kind in KINDS:
            records = [r for r in feature_rows if r["scope"] == entry["scope"] and int(r["gap"]) == entry["gap_samples"] and int(r["trials"]) == entry["trials"] and r["representation"] == kind]
            X = np.array([[float(r["te"]) if r["te"] else np.nan for r in records if r["subject"] == sub] for sub in ids])
            auc, margins = pair_ranking(X, labels, return_margins=True)
            stats = dict(pair_ranking_auc=auc, held_pair_margins=margins)
            if entry["scope"] == "available" and entry["gap_samples"] == 25 and entry["trials"] == 1:
                perms, exact = relabelings(labels)
                path = DEST / f"permutations_{kind}.json"
                if path.exists():
                    null = json.loads(path.read_text())
                else:
                    with ProcessPoolExecutor(args.workers) as pool:
                        null = list(pool.map(null_job, [(X, y) for y in perms], chunksize=8))
                    immutable_json(path, null)
                stats.update(exact_permutation=exact, permutations=len(null),
                             p_auc=float((1 + np.sum(np.array(null) >= auc - 1e-12)) / (1 + len(null))))
            result["representations"][kind] = stats
        result["auc_difference"] = result["representations"]["signed"]["pair_ranking_auc"] - result["representations"]["envelope"]["pair_ranking_auc"]
        results.append(result)
        print(result["scope"], result["gap_samples"], result["trials"], [(k, v["pair_ranking_auc"]) for k, v in result["representations"].items()], flush=True)
    immutable_json(DEST / "summary.json", dict(results=results, source_sha256=sha(__file__), post_outcome=True))


if __name__ == "__main__":
    main()
