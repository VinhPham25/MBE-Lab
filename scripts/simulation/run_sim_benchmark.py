"""Simulation benchmark v2 (Nov 9 next steps, Tracks 2 and 3).

Subcommands
  edges5    5-node edge recovery: F1 / precision / recall / AUPRC per method, clean vs realistic noise
  cohort    S1 (13 subjects, 10 disjoint replicates) and S2 (130 subjects) Expert-vs-Novice
            discrimination vs planted effect size, observed connectivity on the first window of
            every trial (same 'first' strategy as the real-data primary test)
  scaling   node scaling (20, 120 nodes): candidate-parent pre-selection (top-4 by bivariate lagged
            GC), then conditional GC / TE on each target's 5-node sub-network; F1 over all pairs
  report    figures + summary JSON from the saved CSVs

Methods
  gc_stage_d     Stage D linear GC (bivariate VAR(20), 0.01-0.07 Hz), values only (cohort)
  gc_lagged      conditional lagged GC, circular-shift surrogate p-values
  method3_ng / ng_free / ng_free_cp2   the real-data TE arms (run_real_data_te.run_window),
                 fitted-null p-values with --draws surrogates (0 = observed only)

Outputs: outputs/stage_e_transfer_entropy/simulated/network_v2/{edges5,cohort,scaling}/ + visualizations/
Usage (from scripts/):
  OPENBLAS_NUM_THREADS=1 ../.venv/bin/python simulation/run_sim_benchmark.py edges5 --workers 4
  ... cohort --effects 0 0.5 1.0 --workers 4
  ... scaling --nodes 20 120 --workers 4
  ... report
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from simulation import baselines as B  # noqa: E402
from simulation import network_sim as N  # noqa: E402

ROOT = SCRIPTS.parent
OUT = ROOT / "outputs/stage_e_transfer_entropy/simulated/network_v2"
TE_ARMS = ("method3_ng", "ng_free", "ng_free_cp2")
SETTINGS = {"clean": N.Noise(physio_gain=0.0, hrf_jitter_s=0.0),
            "realistic": N.Noise()}
PAIRS5 = [(s, t) for s in range(5) for t in range(5) if s != t]
_CTX = {}


def _init_worker():
    import yaml
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    from evaluate_envelope_refinement import get_p4
    _CTX["cfg"] = yaml.safe_load((ROOT / "config.yaml").read_text())
    _CTX["p4"] = get_p4()
    logging.disable(logging.CRITICAL)


def te_window(Y, training, draws, tag, pairs=None, methods=TE_ARMS):
    """{method: (value 5x5, p 5x5)} for a 5-row window via the real-data runner."""
    from real_data_te.run_real_data_te import run_window
    if not _CTX:
        _init_worker()
    seed_key = zlib.crc32(tag.encode()) % 100_000
    out, _ = run_window(Y, training, _CTX["cfg"], _CTX["p4"], draws, f"sim{seed_key}", 1, 1,
                        list(range(5)), methods=tuple(methods), pairs=pairs)
    res = {}
    for m in methods:
        V, P = np.full((5, 5), np.nan), np.full((5, 5), np.nan)
        for pi, vals in out[m].items():
            s, t = PAIRS5[pi]
            V[s, t], P[s, t] = vals["connectivity"], vals["p_value"]
        res[m] = (V, P)
    return res


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def edge_scores(P, V, truth, assessed, alpha=0.05):
    """Decision = p <= alpha. AUPRC ranks by p (ties broken by value); missing = never flagged."""
    from sklearn.metrics import average_precision_score
    P = np.where(np.isfinite(P), P, 1.0)
    V = np.where(np.isfinite(V), V, -np.inf)
    y, flag = truth[assessed], (P <= alpha)[assessed]
    tp, fp = int(np.sum(flag & y)), int(np.sum(flag & ~y))
    fn, tn = int(np.sum(~flag & y)), int(np.sum(~flag & ~y))
    score = (-P + 1e-6 * np.clip(V, -1e3, 1e3))[assessed]
    auprc = float(average_precision_score(y, score)) if y.any() else np.nan
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, auprc=auprc)


def f1_from(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


# ------------------------------------------------------------------ edges5
def _edges5_job(setting, seed, weight, draws, n_samples=1351):
    rng = np.random.default_rng(1000 + seed)
    graph = N.five_node_graph(rng, weight=weight)
    noise = SETTINGS[setting]
    shifts = rng.normal(0, noise.hrf_jitter_s, 5)
    Y = N.simulate_trial(graph, n_samples, rng, noise, hrf_shifts_s=shifts)
    X = N.simulate_trial(graph, n_samples, rng, noise, hrf_shifts_s=shifts)
    A = graph.adjacency()
    ind = N.indirect_pairs(A)
    off = ~np.eye(5, dtype=bool)
    rows = []
    G, P = B.lagged_gc_test(Y, n_shifts=draws, seed=seed)
    tag = f"e5-{setting}-{seed}" + ("" if n_samples == 1351 else f"-{n_samples}")
    res = {"gc_lagged": (G, P), **te_window(Y, X, draws, tag)}
    for m, (V, P) in res.items():
        sc = edge_scores(P, V, A, off)
        flag = np.where(np.isfinite(P), P, 1) <= .05
        rows.append(dict(setting=setting, n_samples=n_samples, seed=seed, weight=weight, method=m, **sc,
                         fp_indirect=int(np.sum(flag & ind)), n_indirect=int(ind.sum()),
                         fp_unrelated=int(np.sum(flag & ~A & ~ind & off)),
                         n_unrelated=int(np.sum(~A & ~ind & off))))
    return rows


def cmd_edges5(a):
    """Rows for window lengths not in --n-samples are kept from an existing CSV."""
    path = OUT / "edges5/edge_recovery_per_realization.csv"
    jobs = [(s, k, a.weight, a.draws, ns) for ns in a.n_samples for s in SETTINGS for k in range(a.realizations)]
    kept = [{**r, "n_samples": r.get("n_samples") or 1351} for r in (read_csv(path) if path.exists() else [])]
    kept = [r for r in kept if int(r["n_samples"]) not in a.n_samples]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init_worker) as ex:
        for f in as_completed([ex.submit(_edges5_job, *j) for j in jobs]):
            rows += f.result()
            print(f"edges5 {len(rows) // 4}/{len(jobs)}", flush=True)
    write_csv(path, kept + rows)


# ------------------------------------------------------------------ cohort
def _cohort_subject(sub, effect, tag):
    """Observed connectivity on the first window of each trial, training = another trial's first window."""
    feats = {m: [] for m in ("gc_stage_d", "gc_lagged") + TE_ARMS}
    trials = sub["trials"]
    for k, tr in enumerate(trials):
        Y = tr[:, :1351]
        X = trials[(k + 1) % len(trials)][:, :1351]
        feats["gc_stage_d"].append(B.stage_d_gc(Y))
        feats["gc_lagged"].append(B.lagged_gc_test(Y, parametric=True)[0])
        for m, (V, _) in te_window(Y, X, 0, f"{tag}-{sub['id']}-{k}").items():
            feats[m].append(V)
    vec = {m: np.array([[M[s, t] for s, t in PAIRS5] for M in mats]) for m, mats in feats.items()}
    return dict(id=sub["id"], group=sub["group"], effect=effect, windows_per_trial=sub["windows_per_trial"],
                total_windows=int(sum(sub["windows_per_trial"])), W=sub["W"],
                **{f"feat_{m}": v for m, v in vec.items()})


def _cohort_chunk(effect, seed, n_e, n_n, start_e, start_n, noise_name):
    from simulation.group_sim import make_cohort
    subs, _, _ = make_cohort(n_e, n_n, effect, seed, noise=SETTINGS[noise_name], save=False)
    out = []
    for sub in subs:
        idx = int(sub["id"][1:]) - 1 + (start_e if sub["group"] == "Expert" else start_n)
        sub["id"] = f"{sub['group'][0]}{idx + 1:03d}"
        out.append(_cohort_subject(sub, effect, f"c{effect}"))
    return out


def _chunk_path(effect, c):
    return OUT / "cohort/chunks" / f"effect_{effect:g}_chunk_{c:02d}.pkl"


def _run_chunk(effect, c, seed, n_e, n_n, start_e, start_n, noise_name):
    import pickle
    subs = _cohort_chunk(effect, seed, n_e, n_n, start_e, start_n, noise_name)
    path = _chunk_path(effect, c)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(subs))
    tmp.rename(path)
    return subs


def cmd_cohort(a):
    """Chunks of 7 Experts + 6 Novices, each with its own seed. Finished chunks are cached in
    cohort/chunks/ (written by PACE array tasks via --chunk, or by an interrupted local run)."""
    import pickle
    from simulation.group_sim import make_cohort
    out_dir = OUT / "cohort"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_e, n_n = 70 + 7 * a.s1_replicates, 60 + 6 * a.s1_replicates
    n_chunks = n_e // 7
    if a.chunk is not None:
        effect, c = a.effects[0], a.chunk
        if _chunk_path(effect, c).exists() and not a.overwrite:
            print("cached", _chunk_path(effect, c).name)
            return
        _init_worker()
        t0 = time.perf_counter()
        _run_chunk(effect, c, 10_000 * int(effect * 100) + c, 7, 6, 7 * c, 6 * c, a.noise)
        print(f"effect {effect} chunk {c}: {time.perf_counter() - t0:.0f}s", flush=True)
        return
    for effect in a.effects:
        path = out_dir / f"features_effect_{effect:g}.npz"
        if path.exists() and not a.overwrite:
            print("cached", path.name)
            continue
        t0 = time.perf_counter()
        jobs = [(effect, c, 10_000 * int(effect * 100) + c, 7, 6, 7 * c, 6 * c, a.noise) for c in range(n_chunks)]
        subs = []
        for j in jobs:
            if _chunk_path(effect, j[1]).exists() and not a.overwrite:
                subs += pickle.loads(_chunk_path(effect, j[1]).read_bytes())
        todo = [j for j in jobs if a.overwrite or not _chunk_path(effect, j[1]).exists()]
        print(f"effect {effect}: {n_chunks - len(todo)}/{n_chunks} chunks cached", flush=True)
        with ProcessPoolExecutor(a.workers, initializer=_init_worker) as ex:
            for f in as_completed([ex.submit(_run_chunk, *j) for j in todo]):
                subs += f.result()
                print(f"effect {effect}: {len(subs)}/{n_e + n_n} subjects  {time.perf_counter() - t0:.0f}s", flush=True)
        subs.sort(key=lambda s: s["id"])
        _, graph, meta = make_cohort(1, 1, effect, 0, noise=SETTINGS[a.noise], save=False)
        np.savez_compressed(
            path, ids=np.array([s["id"] for s in subs]), groups=np.array([s["group"] for s in subs]),
            total_windows=np.array([s["total_windows"] for s in subs]),
            weights=np.array([s["W"] for s in subs]),
            meta_json=np.array(json.dumps({**meta, "noise_setting": a.noise, "s1_replicates": a.s1_replicates})),
            **{k: np.array([s[k].mean(axis=0) for s in subs])
               for k in subs[0] if k.startswith("feat_")})
    discriminate(a)


def discriminate(a):
    from group_discrimination import classify as C
    rows, eff_rows = [], []
    gidx = [PAIRS5.index(e) for e in ((4, 3), (0, 3))]
    for path in sorted((OUT / "cohort").glob("features_effect_*.npz")):
        d = np.load(path, allow_pickle=True)
        meta = json.loads(str(d["meta_json"]))
        effect, reps = float(meta["effect"]), int(meta["s1_replicates"])
        groups, ids = d["groups"], d["ids"]
        e_idx = [i for i in range(len(ids)) if groups[i] == "Expert"]
        n_idx = [i for i in range(len(ids)) if groups[i] == "Novice"]
        cohorts = {"S2_130": e_idx[:70] + n_idx[:60]}
        for r in range(reps):
            cohorts[f"S1_rep{r + 1:02d}"] = e_idx[70 + 7 * r: 77 + 7 * r] + n_idx[60 + 6 * r: 66 + 6 * r]
        methods = [k[5:] for k in d.files if k.startswith("feat_")] + ["baseline_duration"]
        for cname, idx in cohorts.items():
            y = np.array([1 if groups[i] == "Expert" else 0 for i in idx])
            perms, _ = C.relabelings(y, max_exact=0, n_random=a.perms, seed=len(rows))
            for m in methods:
                X = (d["total_windows"][idx][:, None].astype(float) if m == "baseline_duration"
                     else d[f"feat_{m}"][idx])
                X = C.usable_columns(X)
                if X.shape[1] == 0:
                    continue
                res = C.classification_test(X, y, "logistic", perms)
                om = C.omnibus_test(X, y, perms) if m != "baseline_duration" else {}
                rows.append(dict(effect=effect, cohort=cname, size="10x" if cname.startswith("S2") else "1x",
                                 method=m, n=len(y), auc=res["auc"], balanced_accuracy=res["balanced_accuracy"],
                                 p_auc=res["p_auc"], omnibus_p=om.get("p_value", np.nan)))
                if m != "baseline_duration":
                    for gi, lab in zip(gidx, ("SMA-->LM1 (+)", "LPFC-->LM1 (-)")):
                        eff_rows.append(dict(effect=effect, cohort=cname, method=m, edge=lab,
                                             cliffs_delta=C.cliffs_delta(d[f"feat_{m}"][idx][y == 1, gi],
                                                                         d[f"feat_{m}"][idx][y == 0, gi])))
        print("discriminated", path.name, flush=True)
    write_csv(OUT / "cohort/group_classification.csv", rows)
    write_csv(OUT / "cohort/group_edge_effect_sizes.csv", eff_rows)


# ------------------------------------------------------------------ scaling
def _scaling_target(t, cands, Y, X, draws, tag):
    rows = list(cands) + [t]
    res = te_window(Y[rows], X[rows], draws, tag, pairs={(i, 4) for i in range(len(cands))})
    return t, cands, {m: ([V[i, 4] for i in range(len(cands))], [P[i, 4] for i in range(len(cands))])
                      for m, (V, P) in res.items()}


def cmd_scaling(a):
    rows = []
    for n_nodes in a.nodes:
        for setting in a.settings:
            for r in range(a.realizations if n_nodes <= 20 else a.realizations_large):
                t0 = time.perf_counter()
                rng = np.random.default_rng(50_000 + 100 * n_nodes + r)
                graph = N.modular_graph(n_nodes, rng, weight=a.weight)
                noise = SETTINGS[setting]
                shifts = rng.normal(0, noise.hrf_jitter_s, n_nodes)
                Y = N.simulate_trial(graph, 1351, rng, noise, hrf_shifts_s=shifts)
                X = N.simulate_trial(graph, 1351, rng, noise, hrf_shifts_s=shifts)
                A = graph.adjacency()
                off = ~np.eye(n_nodes, dtype=bool)
                cands = B.screen_parents(Y, k=4)
                screened = np.zeros_like(A)
                for t, cs in cands.items():
                    screened[cs, t] = True
                base = dict(n_nodes=n_nodes, setting=setting, realization=r, n_edges=int(A.sum()),
                            screen_recall=float((screened & A).sum() / max(A.sum(), 1)))
                results = {}
                pairs = [(s, t) for t, cs in cands.items() for s in cs]
                G, P = B.lagged_gc_test(Y, pairs=pairs, conditioners=cands, n_shifts=a.draws, seed=r)
                results["gc_lagged_preselect"] = (G, P)
                if n_nodes <= 20:
                    results["gc_lagged_full"] = B.lagged_gc_test(Y, n_shifts=a.draws, seed=r)
                Vs = {m: np.full((n_nodes, n_nodes), np.nan) for m in TE_ARMS}
                Ps = {m: np.full((n_nodes, n_nodes), np.nan) for m in TE_ARMS}
                with ProcessPoolExecutor(a.workers, initializer=_init_worker) as ex:
                    futs = [ex.submit(_scaling_target, t, cs, Y, X, a.draws, f"s{n_nodes}-{setting}-{r}-{t}")
                            for t, cs in cands.items()]
                    for f in as_completed(futs):
                        t, cs, res = f.result()
                        for m, (vals, ps) in res.items():
                            Vs[m][cs, t], Ps[m][cs, t] = vals, ps
                for m in TE_ARMS:
                    results[f"{m}_preselect"] = (Vs[m], Ps[m])
                for m, (V, P) in results.items():
                    sc = edge_scores(P, V, A, off)
                    rows.append(dict(**base, method=m, **sc, f1=f1_from(sc["tp"], sc["fp"], sc["fn"]),
                                     elapsed_s=round(time.perf_counter() - t0, 1)))
                print(f"scaling n={n_nodes} {setting} r={r}: "
                      + ", ".join(f"{x['method']} F1={x['f1']:.2f}" for x in rows[-len(results):])
                      + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
                write_csv(OUT / "scaling/edge_recovery_vs_nodes.csv", rows)


# ------------------------------------------------------------------ report
def cmd_report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vis = OUT / "visualizations"
    vis.mkdir(parents=True, exist_ok=True)
    summary = {}
    colors = {"gc_lagged": "#555555", "gc_stage_d": "#999999", "method3_ng": "#c8782a",
              "ng_free": "#17659c", "ng_free_cp2": "#2a9d55", "baseline_duration": "#b03a3a"}

    p = OUT / "edges5/edge_recovery_per_realization.csv"
    if p.exists():
        rows = read_csv(p)
        agg = {}
        for r in rows:
            ns = int(r.get("n_samples") or 1351)
            k = (r["setting"] if ns == 1351 else f"{r['setting']}/n{ns}", r["method"])
            a_ = agg.setdefault(k, dict(tp=0, fp=0, fn=0, tn=0, fpi=0, ni=0, auprc=[]))
            for x in ("tp", "fp", "fn", "tn"):
                a_[x] += int(r[x])
            a_["fpi"] += int(r["fp_indirect"])
            a_["ni"] += int(r["n_indirect"])
            a_["auprc"].append(float(r["auprc"]))
        summary["edges5"] = {f"{s}/{m}": dict(f1=f1_from(v["tp"], v["fp"], v["fn"]),
                                              precision=v["tp"] / max(v["tp"] + v["fp"], 1),
                                              recall=v["tp"] / max(v["tp"] + v["fn"], 1),
                                              fpr=v["fp"] / max(v["fp"] + v["tn"], 1),
                                              fpr_indirect=v["fpi"] / max(v["ni"], 1),
                                              auprc=float(np.mean(v["auprc"])), **{x: v[x] for x in ("tp", "fp", "fn", "tn")})
                              for (s, m), v in agg.items()}
        methods = sorted({m for _, m in agg}, key=lambda m: list(colors).index(m) if m in colors else 99)
        lengths = sorted({int(r.get("n_samples") or 1351) for r in rows})
        fig, axes = plt.subplots(len(lengths), 2, figsize=(10, 4 * len(lengths)), sharey=True, squeeze=False)
        for ax, (ns, s) in zip(axes.ravel(), [(ns, s) for ns in lengths for s in SETTINGS]):
            key = s if ns == 1351 else f"{s}/n{ns}"
            vals = [summary["edges5"].get(f"{key}/{m}", {}) for m in methods]
            x = np.arange(len(methods))
            ax.bar(x - 0.2, [v.get("f1", np.nan) for v in vals], 0.4, label="F1",
                   color=[colors.get(m, "k") for m in methods])
            ax.bar(x + 0.2, [v.get("fpr", np.nan) for v in vals], 0.4, label="false-positive rate",
                   color="w", edgecolor=[colors.get(m, "k") for m in methods], hatch="//")
            ax.axhline(0.05, color="k", lw=0.6, ls=":")
            ax.set_xticks(x)
            ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
            ax.set_title(f"5 nodes, {s} noise, {ns}-sample window")
        for row in axes:
            row[0].set_ylabel("F1 (filled) / FPR (hatched)")
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(vis / "cross_method_te_bar_edge_f1.png", dpi=150)
        plt.close(fig)

    p = OUT / "cohort/group_classification.csv"
    if p.exists():
        rows = read_csv(p)
        methods = sorted({r["method"] for r in rows}, key=lambda m: list(colors).index(m) if m in colors else 99)
        effects = sorted({float(r["effect"]) for r in rows})
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        summary["cohort"] = {}
        for ax, size in zip(axes, ("1x", "10x")):
            for m in methods:
                med, lo, hi, power = [], [], [], []
                for e in effects:
                    v = [float(r["auc"]) for r in rows if r["method"] == m and r["size"] == size and float(r["effect"]) == e]
                    pv = [float(r["p_auc"]) for r in rows if r["method"] == m and r["size"] == size and float(r["effect"]) == e]
                    med.append(np.median(v))
                    lo.append(np.percentile(v, 10))
                    hi.append(np.percentile(v, 90))
                    power.append(float(np.mean(np.array(pv) <= .05)))
                    summary["cohort"][f"{size}/{m}/effect={e:g}"] = dict(auc_median=float(np.median(v)),
                                                                          frac_p05=power[-1], n_cohorts=len(v))
                ax.plot(effects, med, "o-", color=colors.get(m, "k"), label=m)
                if size == "1x":
                    ax.fill_between(effects, lo, hi, color=colors.get(m, "k"), alpha=0.12)
            ax.axhline(0.5, color="k", lw=0.6, ls=":")
            ax.set_xlabel("planted group effect size")
            ax.set_title("S1: 13 subjects (median, 10-90% over 10 cohorts)" if size == "1x" else "S2: 130 subjects")
        axes[0].set_ylabel("leave-one-subject-out AUC")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(vis / "cross_method_te_lines_auc_vs_effect_size.png", dpi=150)
        plt.close(fig)

    p = OUT / "scaling/edge_recovery_vs_nodes.csv"
    if p.exists():
        rows = read_csv(p)
        methods = sorted({r["method"] for r in rows})
        summary["scaling"] = {}
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, s in zip(axes, SETTINGS):
            for m in methods:
                xs = sorted({int(r["n_nodes"]) for r in rows if r["method"] == m and r["setting"] == s})
                ys = []
                for n in xs:
                    rr = [r for r in rows if r["method"] == m and r["setting"] == s and int(r["n_nodes"]) == n]
                    tp, fp, fn = (sum(int(r[k]) for r in rr) for k in ("tp", "fp", "fn"))
                    ys.append(f1_from(tp, fp, fn))
                    summary["scaling"][f"{s}/{m}/n={n}"] = dict(
                        f1=ys[-1], precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                        screen_recall=float(np.mean([float(r["screen_recall"]) for r in rr])),
                        auprc=float(np.mean([float(r["auprc"]) for r in rr])), realizations=len(rr),
                        elapsed_s_mean=float(np.mean([float(r["elapsed_s"]) for r in rr])))
                base = m.replace("_preselect", "").replace("_full", "")
                ax.plot(xs, ys, "o-" if "full" not in m else "s--", color=colors.get(base, "k"), label=m)
            ax.axhspan(0.7, 0.8, color="g", alpha=0.08)
            ax.set_xscale("log")
            ax.set_xticks([20, 120])
            ax.set_xticklabels(["20", "120"])
            ax.set_xlabel("nodes")
            ax.set_title(f"{s} noise (green band = F1 target 0.70-0.80)")
        axes[0].set_ylabel("edge-recovery F1")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(vis / "cross_method_te_lines_f1_vs_nodes.png", dpi=150)
        plt.close(fig)
    (OUT / "simulation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1)[:6000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("edges5")
    e.add_argument("--realizations", type=int, default=10)
    e.add_argument("--weight", type=float, default=1.0)
    e.add_argument("--draws", type=int, default=19)
    e.add_argument("--n-samples", type=int, nargs="+", default=[1351])
    e.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("cohort")
    c.add_argument("--effects", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    c.add_argument("--s1-replicates", type=int, default=10)
    c.add_argument("--noise", choices=list(SETTINGS), default="realistic")
    c.add_argument("--perms", type=int, default=200)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--discriminate-only", action="store_true")
    c.add_argument("--chunk", type=int, help="compute one 13-subject chunk of --effects[0] and exit (PACE array task)")
    s = sub.add_parser("scaling")
    s.add_argument("--nodes", type=int, nargs="+", default=[20, 120])
    s.add_argument("--settings", nargs="+", default=list(SETTINGS))
    s.add_argument("--realizations", type=int, default=3)
    s.add_argument("--realizations-large", type=int, default=1)
    s.add_argument("--weight", type=float, default=1.0)
    s.add_argument("--draws", type=int, default=19)
    s.add_argument("--workers", type=int, default=4)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "edges5":
        cmd_edges5(a)
    elif a.cmd == "cohort":
        discriminate(a) if a.discriminate_only else cmd_cohort(a)
        if a.chunk is not None:
            return
    elif a.cmd == "scaling":
        cmd_scaling(a)
    cmd_report(a)


if __name__ == "__main__":
    main()
