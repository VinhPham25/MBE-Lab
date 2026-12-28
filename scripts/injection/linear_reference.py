"""Linear Granger reference on the SAME injected windows (attribution ladder; not a TE arm).

Why: if the TE arms miss an injection, is it because (a) a planted lagged copy of a smooth signal
adds almost no new predictive information at this sampling rate, (b) the Hilbert-envelope
transform removes it, or (c) the TE estimator / fitted null / sample size cannot see it?
A transparent bivariate linear test on the signal and on the z-scored envelope, at native 25 Hz
and decimated, separates (a)/(b) from (c).

Statistic: conditional GC = log(RSS_reduced / RSS_full), reduced = y_t ~ own past + past of all other
valid ROIs (the conditioners), full adds the source past; the same sparse lag set is used for every
series (the injected lag is NOT given to the test, except in the explicit *_oracle settings). Source-shift p-values (199 circular shifts of
the source in [10%, 90%] of the window, p = (1 + #{null >= obs}) / (199 + 1)) are reported but are
NOT a calibrated test on real data (a shifted source loses its real shared physiology with the
target, so baseline flag rates are inflated; see the baseline rows). The primary use is the PAIRED
statistic shift versus strength 0 on identical windows. Windows, injections and bases are those of
`injection_core` (first window of every trial, same variants).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import decimate, hilbert

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from injection.injection_core import (DEFAULT_INJECT_PAIRS, DEFAULT_LAG, DEFAULT_STRENGTHS,  # noqa: E402
                                      inject_lagged_copy, load_subject)
from real_data_te.run_real_data_te import CANONICAL, ROOT  # noqa: E402

OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/injection_real_data"
# (label, decimation factor, lag set in decimated samples)
SETTINGS = {
    "25Hz": (1, [1, 2, 4, 8, 16, 32, 64]),
    "5Hz": (5, [1, 2, 3, 4, 6, 8, 12]),
    # Oracle variants: the true injected lag (50 samples = 10 decimated samples) is added to the lag set.
    # They separate "the sparse lag grid misses the injected lag" from "the sampling rate / transform hides it".
    "25Hz_oracle": (1, [1, 2, 4, 8, 16, 32, 50, 64]),
    "5Hz_oracle": (5, [1, 2, 3, 4, 6, 8, 10, 12]),
}
DEFAULT_SETTINGS = ("25Hz", "5Hz")
N_SHIFTS = 199


def lag_matrix(v, lags, start):
    return np.column_stack([v[start - l: len(v) - l] for l in lags])


def gc_test(y, x, lags, rng, conditioners=(), n_shifts=N_SHIFTS):
    """Conditional GC statistic and source-shift p-value; (nan, nan, reason) if not computable."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    start = max(lags)
    n_reg = len(lags) * (2 + len(conditioners)) + 1
    if len(y) - start < 4 * n_reg:
        return np.nan, np.nan, "window too short for lag set"
    target = y[start:]
    own = np.column_stack([np.ones(len(target)), lag_matrix(y, lags, start),
                           *[lag_matrix(np.asarray(z, float), lags, start) for z in conditioners]])
    rss_red = float(np.sum((target - own @ np.linalg.lstsq(own, target, rcond=None)[0]) ** 2))
    def rss_full(xs):
        full = np.column_stack([own, lag_matrix(xs, lags, start)])
        return float(np.sum((target - full @ np.linalg.lstsq(full, target, rcond=None)[0]) ** 2))
    obs = np.log(rss_red / rss_full(x))
    n = len(x)
    null = np.array([np.log(rss_red / rss_full(np.roll(x, int(rng.integers(int(.1 * n), int(.9 * n))))))
                     for _ in range(n_shifts)])
    return float(obs), (1 + int(np.count_nonzero(null >= obs))) / (n_shifts + 1), ""


def represent(window, kind, dec):
    """(n_roi, T) -> list of rows for 'signal' or z-scored Hilbert 'envelope', optionally decimated."""
    rows = np.abs(hilbert(window, axis=1)) if kind == "envelope" else window.copy()
    rows = (rows - rows.mean(axis=1, keepdims=True)) / np.maximum(rows.std(axis=1, keepdims=True), 1e-12)
    return decimate(rows, dec, axis=1, zero_phase=True) if dec > 1 else rows


def run_subject(subject, base, strengths, pairs, lag, max_trials, settings=DEFAULT_SETTINGS, seed=20261107):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    shift = None if base == "real" else int(base.replace("shift", ""))
    sub = load_subject(subject, cfg, shift)
    data, valid, segments = sub["data"], sub["valid_idx"], sub["segments"]
    local = {c: i for i, c in enumerate(valid)}
    size = int(cfg["stage_e_transfer_entropy"]["window"]["size_samples"])
    rng = np.random.default_rng([seed, sum(map(ord, subject)), sum(map(ord, base))])
    rows = []
    variants = [(None, 0.0)] + [(p, a) for p in pairs for a in strengths]
    for pair, strength in variants:
        if pair is not None and not (pair[0] in local and pair[1] in local):
            continue
        d = data if pair is None else inject_lagged_copy(data, local[pair[0]], local[pair[1]], strength, lag)
        evals = ([(s, t) for ps in pairs for s, t in (ps, ps[::-1])] if pair is None
                 else [pair, pair[::-1]])
        seen = set()
        for k, (onset, offset) in enumerate(segments):
            if max_trials is not None and k >= max_trials:
                break
            if offset - onset + 1 < size + 1:
                continue
            window = d[:, onset: onset + size + 1]
            for kind in ("signal", "envelope"):
                for name, (dec, lags) in ((n, SETTINGS[n]) for n in settings):
                    rep = represent(window, kind, dec)
                    for s, t in evals:
                        if s not in local or t not in local or (k, kind, name, s, t) in seen:
                            continue
                        seen.add((k, kind, name, s, t))
                        zs = [rep[local[r]] for r in valid if r not in (s, t)]
                        stat, p, why = gc_test(rep[local[t]], rep[local[s]], lags, rng, zs)
                        role = "baseline" if pair is None else ("forward" if (s, t) == pair else "reverse")
                        rows.append(dict(subject=subject, group=sub["group"], base=base, strength=strength,
                                         trial=f"Tr_{k + 1}", window=1, role=role,
                                         inj_src="" if pair is None else CANONICAL[pair[0]],
                                         inj_tgt="" if pair is None else CANONICAL[pair[1]],
                                         eval_src=CANONICAL[s], eval_tgt=CANONICAL[t], representation=kind,
                                         sampling=name, gc=stat, p_value=p, reason=why))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--bases", nargs="+", default=["real"])
    ap.add_argument("--strengths", nargs="+", type=float, default=list(DEFAULT_STRENGTHS))
    ap.add_argument("--lag", type=int, default=DEFAULT_LAG)
    ap.add_argument("--max-trials", type=int)
    ap.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(DEFAULT_SETTINGS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=str(OUT / "linear_reference_records.csv"))
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    subs = a.subjects or (cfg["stage_e_transfer_entropy"]["subjects"]["Expert"]
                          + cfg["stage_e_transfer_entropy"]["subjects"]["Novice"])
    pairs = [tuple(CANONICAL.index(n) for n in p) for p in DEFAULT_INJECT_PAIRS]
    rows, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_subject, s, b, a.strengths, pairs, a.lag, a.max_trials, tuple(a.settings)): (s, b)
                for s in subs for b in a.bases}
        for fut in as_completed(futs):
            rows += fut.result()
            print(f"{futs[fut]} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
