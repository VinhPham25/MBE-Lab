"""Run the semi-synthetic injection experiment (see injection_core.py and docs/TE_INJECTION_PROTOCOL.md).

Units of work = (subject, base, injected pair, strength); each writes one CSV in
outputs/stage_e_transfer_entropy/expert-novice/injection_real_data/records/ and is skipped if present.
`base` is `real` (preprocessed ROI signals) or `shift{seed}` (each ROI circularly shifted
independently first: true coupling zero by construction, so strength 0 is a clean null).

Usage (from scripts/, single-threaded BLAS):
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../.venv/bin/python injection/run_injection_te.py --smoke
  ... injection/run_injection_te.py --bases real shift1 --workers 8
  ... injection/run_injection_te.py --subjects A1 --max-trials 1 --workers 1   # pilot
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from injection.injection_core import (DEFAULT_ARMS, DEFAULT_INJECT_PAIRS, DEFAULT_LAG,  # noqa: E402
                                      DEFAULT_STRENGTHS, variant_records)
from real_data_te.run_real_data_te import CANONICAL, ROOT  # noqa: E402

OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/injection_real_data"
FIELDS = ["subject", "group", "base", "strength", "lag", "inj_src", "inj_tgt", "injected_var_fraction",
          "inj_status", "trial", "window", "training_trial", "role", "eval_src", "eval_tgt", "arm",
          "raw_te", "ete", "null_mean", "p_value", "reason"]


def unit_path(out, subject, base, pair, strength):
    tag = "baseline" if pair is None else f"{CANONICAL[pair[0]]}-{CANONICAL[pair[1]]}_a{strength:g}"
    return Path(out) / "records" / f"sub-{subject}_{base}_{tag}.csv"


def shift_seed_of(base):
    return None if base == "real" else int(base.replace("shift", ""))


def run_unit(subject, base, pair, strength, lag, draws, arms, inject_pairs, out, max_trials):
    import logging
    logging.disable(logging.CRITICAL)
    from evaluate_envelope_refinement import get_p4
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    p4 = get_p4()
    if pair is None:  # baseline: all forward + reverse pairs of every injected pair, evaluated once
        evals = []
        for s, t in inject_pairs:
            for a, b, role in ((s, t, "forward"), (t, s, "reverse")):
                if (a, b) not in [(x, y) for x, y, _ in evals]:
                    evals.append((a, b, "baseline"))
    else:
        s, t = pair
        evals = [(s, t, "forward"), (t, s, "reverse")]
    t0 = time.perf_counter()
    rows = variant_records(subject, cfg, p4, base, strength, pair, lag, draws, arms, evals,
                           shift_seed_of(base), max_trials)
    path = unit_path(out, subject, base, pair, strength)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return subject, base, pair, strength, len(rows), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--bases", nargs="+", default=["real"], help="real and/or shift<seed> (e.g. shift1)")
    ap.add_argument("--strengths", nargs="+", type=float, default=list(DEFAULT_STRENGTHS))
    ap.add_argument("--lag", type=int, default=DEFAULT_LAG, help="injected delay in samples (25 Hz)")
    ap.add_argument("--draws", type=int, default=39)
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    ap.add_argument("--pairs", nargs="+", help="injected pairs as SRC-TGT (default: LPFC-RPFC CPFC-LM1 LM1-LPFC)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-trials", type=int, help="pilot: only the first N trials")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="A1, 1 trial, 7 draws, strength 1, nothing in OUT")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    subs = a.subjects or (cfg["stage_e_transfer_entropy"]["subjects"]["Expert"]
                          + cfg["stage_e_transfer_entropy"]["subjects"]["Novice"])
    pairs = [tuple(CANONICAL.index(n) for n in p.split("-")) for p in a.pairs] if a.pairs \
        else [tuple(CANONICAL.index(n) for n in p) for p in DEFAULT_INJECT_PAIRS]
    out, strengths, draws, max_trials = a.out, list(a.strengths), a.draws, a.max_trials
    if a.smoke:
        subs, strengths, draws, max_trials, out = ["A1"], [1.0], 7, 1, str(ROOT / "outputs/_tmp_injection_smoke")
        pairs = pairs[:1]
    Path(out).mkdir(parents=True, exist_ok=True)
    protocol = dict(arms=a.arms, bases=a.bases, strengths=[0.0] + strengths, lag_samples=a.lag, draws=draws,
                    injected_pairs=[f"{CANONICAL[s]}-{CANONICAL[t]}" for s, t in pairs],
                    windows="first window of every trial (1351 samples + endpoint)",
                    injection="Y'(t)=Y(t)+g*(X(t-lag)-mean X), g=strength*std(Y)/std(X), whole recording",
                    seeds="real_data_te.run_real_data_te._stable_seed (same as the real-data run)")
    (Path(out) / "PROTOCOL_RUN.json").write_text(json.dumps(protocol, indent=2))
    units = []
    for sub in subs:
        for base in a.bases:
            units.append((sub, base, None, 0.0))
            for pair in pairs:
                units += [(sub, base, pair, st) for st in strengths]
    todo = [u for u in units if a.overwrite or not unit_path(out, u[0], u[1], u[2], u[3]).exists()]
    print(f"{len(todo)} of {len(units)} units to run, {a.workers} workers", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_unit, sub, base, pair, st, a.lag, draws, tuple(a.arms), pairs, out,
                            max_trials): (sub, base, pair, st) for sub, base, pair, st in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            u = futs[fut]
            try:
                r = fut.result()
                print(f"[{i}/{len(todo)}] {r[0]} {r[1]} {r[2]} a={r[3]:g}: {r[4]} rows in {r[5]:.0f}s "
                      f"({time.perf_counter() - t0:.0f}s elapsed)", flush=True)
            except Exception as exc:  # per-unit isolation; failed units are re-run next time
                print(f"[{i}/{len(todo)}] {u}: FAILED {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
