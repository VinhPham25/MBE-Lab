"""Subject-level Expert-vs-Novice discrimination statistics (shared by real data and simulation).

Unit of inference = subject. Labels: Expert = 1, Novice = 0.
  * leave-one-subject-out (LOSO) classification; imputation and scaling are fit inside each fold
  * label-permutation null over balanced relabelings (exact enumeration when the space is small)
  * network-level omnibus: distance between group mean vectors of standardized features
  * per-feature effect sizes: Cliff's delta and Hedges' g with stratified bootstrap CIs
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import warnings

CLASSIFIERS = ("logistic", "lda", "svm")


class CovariateResidualizer(BaseEstimator, TransformerMixin):
    """Last column is a nuisance covariate (e.g. trial duration): regress it out of the other
    columns with OLS fit on the training fold only, then drop it."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        A = np.column_stack([np.ones(len(X)), X[:, -1]])
        self.coef_ = np.linalg.lstsq(A, X[:, :-1], rcond=None)[0]
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        A = np.column_stack([np.ones(len(X)), X[:, -1]])
        return X[:, :-1] - A @ self.coef_


def make_classifier(name, residualize=False):
    if name == "logistic":
        clf = LogisticRegression(C=1.0, max_iter=2000)
    elif name == "lda":
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif name == "svm":
        clf = LinearSVC(C=1.0, max_iter=20000)
    else:
        raise ValueError(name)
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if residualize:
        steps.append(CovariateResidualizer())
    return make_pipeline(*steps, StandardScaler(), clf)


def usable_columns(X):
    """Drop columns that are entirely NaN or constant (they carry no information in any fold)."""
    X = np.asarray(X, float)
    with np.errstate(all="ignore"):
        finite = np.isfinite(X).sum(0) >= 2
        spread = np.nanstd(np.where(np.isfinite(X), X, np.nan), axis=0) > 0
    return X[:, finite & spread]


def loso_scores(X, y, clf_name, groups=None, sample_weight=None, residualize=False):
    """Out-of-fold decision scores. groups=None -> one row per subject (leave-one-out).

    With groups (window-level rows), one subject's rows are held out together and the returned
    score per subject is the mean decision score of its held-out rows.
    """
    X, y = np.asarray(X, float), np.asarray(y, int)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    subjects = list(dict.fromkeys(groups.tolist()))
    out = np.full(len(subjects), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, s in enumerate(subjects):
            test = groups == s
            train = ~test
            if len(np.unique(y[train])) < 2:
                continue
            model = make_classifier(clf_name, residualize)
            fit_kw = {}
            if sample_weight is not None:
                fit_kw[f"{model.steps[-1][0]}__sample_weight"] = np.asarray(sample_weight)[train]
            model.fit(X[train], y[train], **fit_kw)
            out[i] = float(np.mean(model.decision_function(X[test])))
    return out


def subject_labels(y, groups=None):
    y = np.asarray(y, int)
    if groups is None:
        return y
    groups = np.asarray(groups)
    return np.array([y[groups == s][0] for s in dict.fromkeys(groups.tolist())])


def score_metrics(y, scores):
    y, scores = np.asarray(y, int), np.asarray(scores, float)
    ok = np.isfinite(scores)
    y, scores = y[ok], scores[ok]
    pred = (scores > 0).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    auc = roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan
    return dict(accuracy=(tp + tn) / len(y), balanced_accuracy=np.nanmean([sens, spec]),
                auc=float(auc), f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def relabelings(y, max_exact=2000, n_random=1000, seed=0):
    """Balanced relabelings of subject labels (group sizes preserved). Excludes the identity."""
    y = np.asarray(y, int)
    n, k = len(y), int(y.sum())
    if comb(n, k) <= max_exact:
        perms = []
        for pos in combinations(range(n), k):
            lab = np.zeros(n, int)
            lab[list(pos)] = 1
            if not np.array_equal(lab, y):
                perms.append(lab)
        return np.array(perms), True
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(y) for _ in range(n_random)]), False


def _perm_p(observed, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def classification_test(X, y, clf_name, perms, groups=None, sample_weight=None, residualize=False):
    """Observed LOSO metrics + permutation p-values for AUC and balanced accuracy.

    perms are SUBJECT-level relabelings; with window-level rows they are propagated to rows.
    residualize=True: the last column of X is a covariate regressed out inside each fold.
    """
    y = np.asarray(y, int)
    ys = subject_labels(y, groups)
    obs = score_metrics(ys, loso_scores(X, y, clf_name, groups, sample_weight, residualize))
    sub_ids = None if groups is None else list(dict.fromkeys(np.asarray(groups).tolist()))
    null_auc, null_bacc = [], []
    for lab in perms:
        if groups is None:
            yr = lab
        else:
            mapping = dict(zip(sub_ids, lab))
            yr = np.array([mapping[g] for g in np.asarray(groups).tolist()])
        m = score_metrics(lab, loso_scores(X, yr, clf_name, groups, sample_weight, residualize))
        null_auc.append(m["auc"])
        null_bacc.append(m["balanced_accuracy"])
    obs.update(p_auc=_perm_p(obs["auc"], null_auc), p_balanced_accuracy=_perm_p(obs["balanced_accuracy"], null_bacc),
               null_auc_95=float(np.nanpercentile(null_auc, 95)), n_perm=len(perms))
    return obs


def _standardize(X):
    X = np.asarray(X, float)
    with np.errstate(all="ignore"):
        med = np.nanmedian(X, axis=0)
        X = np.where(np.isfinite(X), X, med)
        sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1)


def omnibus_test(X, y, perms):
    """Euclidean distance between group mean vectors of standardized features; permutation p."""
    Z = _standardize(usable_columns(X))
    y = np.asarray(y, int)

    def stat(lab):
        return float(np.linalg.norm(Z[lab == 1].mean(0) - Z[lab == 0].mean(0)))

    obs = stat(y)
    null = [stat(lab) for lab in perms]
    return dict(statistic=obs, p_value=_perm_p(obs, null), n_features=Z.shape[1], n_perm=len(perms))


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return np.nan
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if pooled == 0:
        return np.nan
    return float((a.mean() - b.mean()) / pooled * (1 - 3 / (4 * (na + nb) - 9)))


def effect_sizes(X, y, names, n_boot=2000, seed=0):
    """Per-feature Expert-minus-Novice effect sizes with stratified bootstrap 95% CIs and MWU p."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    rng = np.random.default_rng(seed)
    ie, inov = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = []
    for j, name in enumerate(names):
        e, n = X[ie, j], X[inov, j]
        d, g = cliffs_delta(e, n), hedges_g(e, n)
        boot_d, boot_g = [], []
        for _ in range(n_boot):
            be, bn = X[rng.choice(ie, len(ie)), j], X[rng.choice(inov, len(inov)), j]
            boot_d.append(cliffs_delta(be, bn))
            boot_g.append(hedges_g(be, bn))
        ef, nf = e[np.isfinite(e)], n[np.isfinite(n)]
        p = (float(mannwhitneyu(ef, nf, alternative="two-sided").pvalue)
             if len(ef) >= 3 and len(nf) >= 3 else np.nan)
        rows.append(dict(feature=name, n_expert=len(ef), n_novice=len(nf),
                         mean_expert=float(ef.mean()) if len(ef) else np.nan,
                         mean_novice=float(nf.mean()) if len(nf) else np.nan,
                         cliffs_delta=d, cliffs_delta_lo=float(np.nanpercentile(boot_d, 2.5)),
                         cliffs_delta_hi=float(np.nanpercentile(boot_d, 97.5)),
                         hedges_g=g, hedges_g_lo=float(np.nanpercentile(boot_g, 2.5)),
                         hedges_g_hi=float(np.nanpercentile(boot_g, 97.5)), mwu_p=p))
    q = bh(np.array([r["mwu_p"] for r in rows]))
    for r, qq in zip(rows, q):
        r["mwu_q_fdr_bh"] = float(qq)
    return rows


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * ok.sum() / (np.arange(ok.sum()) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(ok.sum())
    tmp[order] = np.minimum(ranked, 1)
    q[ok] = tmp
    return q
