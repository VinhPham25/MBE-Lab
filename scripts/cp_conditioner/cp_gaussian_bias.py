"""Gaussian bias test for CP-compressed conditioners (truth known analytically).

(a) NUISANCE design (identical RNG stream and parameters to the frozen
    `validate_continuous_joint_te.gaussian_sensitivity`, truth 0.635 nats): conditioners carry no
    information, so any compression leaves truth unchanged and CP can only match PCA by dimension.
    Gate: the recomputed full/pca2/pca3 values must equal the frozen file. CP is evaluated on an
    18-fiber iid-noise tensor (3 ROI x 2 embed x 3 lag, the real conditioner layout).
(b) INFORMATIVE design: conditioners are a noisy tensor-structured (CP rank R0) readout of latent
    drivers g that also drive source and target, so compression can lose needed conditioning.
    Gaussian => analytic CMI for the full conditioner, for the oracle (g known) and for EACH
    method's compressed conditioner (a linear map W of the standardized tensor).
    Sub-designs: `structured` (tensor-structured signal + white noise) and `structured_nuisance`
    (adds large-variance UNSTRUCTURED nuisance factors that compete for the leading components).
Reported: estimate, analytic truth for what that method actually conditions on, and bias to it;
`retained gap` = truth_compressed - truth_full18 (>= 0; excess confounding left by compression).

Output (research): data/simulated/te_cp_gaussian_bias/{records.json,summary.csv,PROTOCOL.json}
and docs/figures/te_pipeline_comparison/09_cp_gaussian_bias.{png,svg,json}.

Usage (from scripts/):  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../.venv/bin/python cp_conditioner/cp_gaussian_bias.py [--smoke] [--workers N]
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import sys

SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/ (flat research modules + sibling packages)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from continuous_joint_te import ksg_cmi
from cp_conditioner.cp_continuous_te import CPCompressor, cp_settings
from cp_conditioner.cp_decomposition import CPError, khatri_rao
from diagnose_joint_envelope_te import ROOT
from validate_te_toy import json_safe

OUT = ROOT / "data/simulated/te_cp_gaussian_bias"
FIG = ROOT / "docs/figures/te_pipeline_comparison"
FROZEN = ROOT / "data/simulated/te_continuous_joint_validation/gaussian_sensitivity.json"
LENGTHS, SEEDS, THEILER = (675, 1351, 2702), range(15000, 15020), 25
SHAPE = (3, 2, 3)  # conditioner ROI x embed x lag (real layout), 18 features
METHODS = ("full18", "pca2", "pca3", "cp2", "cp3")


# ---------------------------------------------------------------- (a) nuisance design
def nuisance_task(args):
    seed, length, config = args
    settings = cp_settings(config)
    n = length - 301
    rng = np.random.default_rng(seed * 10 + length)
    x = rng.normal(size=(n, 2))
    y = .8 * x[:, :1] + .5 * rng.normal(size=(n, 1))
    rng.normal(size=(n, 1))  # extra_y (embedded endpoint), drawn to keep the frozen stream aligned
    own = rng.normal(size=(n, 2))
    nuisance = rng.normal(size=(n, 6))
    rows = []
    for mode, d in (("full", 6), ("pca2", 2), ("pca3", 3)):
        r = ksg_cmi(x, y, np.column_stack([own, nuisance[:, :d]]), theiler=THEILER, seed=seed)
        rows.append(dict(design="nuisance", seed=seed, length=length, method=mode,
                         estimate=r["cmi_nats"], truth=.5 * np.log(3.56), joint_dimension=r["joint_dimension"]))
    # CP on an iid-noise tensor with the real 3 x 2 x 3 layout (independent training + evaluation samples)
    rng2 = np.random.default_rng([seed, length, 7])
    train = rng2.normal(size=(n, *SHAPE))
    window = rng2.normal(size=(n, *SHAPE))
    for rank in (2, 3):
        try:
            comp = CPCompressor(rank, settings)
            state = comp.fit(train)
            scores = comp.apply(state, window)
            r = ksg_cmi(x, y, np.column_stack([own, scores]), theiler=THEILER, seed=seed)
            rows.append(dict(design="nuisance", seed=seed, length=length, method=f"cp{rank}",
                             estimate=r["cmi_nats"], truth=.5 * np.log(3.56),
                             joint_dimension=r["joint_dimension"]))
        except (CPError, ValueError) as exc:
            rows.append(dict(design="nuisance", seed=seed, length=length, method=f"cp{rank}",
                             estimate=None, truth=.5 * np.log(3.56), reason=str(exc)))
    return rows


# ---------------------------------------------------------------- (b) informative design
R0, K_NUIS = 2, 4
H = np.array([[.7, .3], [.2, .6]])      # source loadings on latent drivers g (2 x R0)
W_Y = np.array([.8, .5])                # direct target loadings on g
DIRECT = .8                             # x_0 -> y direct effect
SIGMA_Z = .7                            # white noise on each conditioner feature


def structure_loadings():
    """Fixed rank-R0 CP loading (18 x R0): outer product of ROI, embed and lag profiles."""
    rng = np.random.default_rng(2026)
    factors = [rng.normal(size=(s, R0)) for s in SHAPE]
    L = khatri_rao(factors)
    return L / np.linalg.norm(L, axis=0) * 2.0


def coefficient_matrix(nuisance_scale):
    """Rows = [x(2), y(1), own(2), Z(18), g(R0)]; columns = independent unit-variance base variables
    [g(R0), u(2), eps(1), own(2), e(18), nuis(K_NUIS)]."""
    nb = R0 + 2 + 1 + 2 + 18 + K_NUIS
    col = dict(g=0, u=R0, eps=R0 + 2, own=R0 + 3, e=R0 + 5, nuis=R0 + 23)
    A = np.zeros((2 + 1 + 2 + 18 + R0, nb))
    for k in range(2):  # x_k = H_k g + u_k
        A[k, :R0] = H[k]
        A[k, col["u"] + k] = 1
    A[2] = DIRECT * A[0] + 0                      # y = DIRECT * x0 + W_Y g + .5 eps
    A[2, :R0] += W_Y
    A[2, col["eps"]] = .5
    for k in range(2):
        A[3 + k, col["own"] + k] = 1
    L = structure_loadings()
    Ln = np.random.default_rng(2027).normal(size=(18, K_NUIS)) * nuisance_scale
    for f in range(18):
        A[5 + f, :R0] = L[f]
        A[5 + f, col["nuis"]:col["nuis"] + K_NUIS] = Ln[f]
        A[5 + f, col["e"] + f] = SIGMA_Z
    A[23:23 + R0, :R0] = np.eye(R0)
    return A


def gauss_cmi(cov, ix, iy, iz):
    def ld(idx):
        return np.linalg.slogdet(cov[np.ix_(idx, idx)])[1] if len(idx) else 0.0
    return .5 * (ld(ix + iz) + ld(iy + iz) - ld(iz) - ld(ix + iy + iz))


def analytic_truth(A, scores_map=None):
    """CMI(x; y | own, conditioner) where the conditioner is Z (scores_map None), g, or W^T-projected Z."""
    X, Y, OWN, Z, G = [0, 1], [2], [3, 4], list(range(5, 23)), [23, 24]
    if scores_map is None:
        rows, ctx = A, OWN + Z
        return gauss_cmi(rows @ rows.T, X, Y, ctx)
    if isinstance(scores_map, str):  # oracle: condition on latent g
        return gauss_cmi(A @ A.T, X, Y, OWN + G)
    scores = scores_map.T @ A[5:23]  # (R, base): linear map of the raw conditioner features
    B = np.vstack([A[:5], scores])
    return gauss_cmi(B @ B.T, X, Y, OWN + list(range(5, 5 + len(scores))))


def pca_fit(train, rank):
    flat = train.reshape(len(train), -1)
    mean, sd = flat.mean(0), flat.std(0)
    z = (flat - mean) / sd
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    loading = vt[:rank]

    def apply(window):
        s = ((window.reshape(len(window), -1) - mean) / sd) @ loading.T
        return s, (loading / sd[None, :]).T  # scores, map from raw features (18 x R)
    return apply


def informative_task(args):
    design, seed, length, config = args
    settings = cp_settings(config)
    scale = 0.0 if design == "structured" else 2.0
    A = coefficient_matrix(scale)
    n = length - 301
    rng_train = np.random.default_rng([seed, length, 11])
    rng_eval = np.random.default_rng([seed, length, 12])

    def sample(rng):
        base = rng.normal(size=(n, A.shape[1]))
        v = base @ A.T
        return v[:, :2], v[:, 2:3], v[:, 3:5], v[:, 5:23].reshape(n, *SHAPE)

    _, _, _, train = sample(rng_train)
    x, y, own, window = sample(rng_eval)
    truth_full, truth_oracle = analytic_truth(A), analytic_truth(A, "oracle")
    rows, base = [], dict(design=design, seed=seed, length=length, truth_full18=truth_full,
                          truth_oracle=truth_oracle)

    def record(method, scores, wmap, extra=None):
        ctx = np.column_stack([own, scores])
        r = ksg_cmi(x, y, ctx, theiler=THEILER, seed=seed)
        truth = analytic_truth(A, wmap) if wmap is not None else truth_full
        rows.append(dict(base, method=method, estimate=r["cmi_nats"], truth_compressed=truth,
                         bias=r["cmi_nats"] - truth, retained_gap=truth - truth_full,
                         joint_dimension=r["joint_dimension"], **(extra or {})))

    record("full18", window.reshape(n, -1), None)
    for rank in (2, 3):
        apply = pca_fit(train, rank)
        scores, wmap = apply(window)
        record(f"pca{rank}", scores, wmap)
        try:
            comp = CPCompressor(rank, settings)
            state = comp.fit(train)
            scores = comp.apply(state, window)
            eye = np.eye(18).reshape(18, *SHAPE)
            zero = comp.apply(state, np.zeros((1, *SHAPE)))
            wmap = (comp.apply(state, eye) - zero)  # (18, R) map: affine in raw features
            record(f"cp{rank}", scores, wmap, dict(cp_fit=state["fit"]))
        except (CPError, ValueError) as exc:
            rows.append(dict(base, method=f"cp{rank}", estimate=None, reason=str(exc)))
    return rows


# ---------------------------------------------------------------- driver
def summarize(records):
    out = []
    for design in sorted({r["design"] for r in records}):
        for length in LENGTHS:
            for method in sorted({r["method"] for r in records if r["design"] == design},
                                 key=lambda m: (m.startswith("cp"), m)):
                sel = [r for r in records if r["design"] == design and r["length"] == length
                       and r["method"] == method and r.get("estimate") is not None]
                miss = sum(1 for r in records if r["design"] == design and r["length"] == length
                           and r["method"] == method and r.get("estimate") is None)
                if not sel and not miss:
                    continue
                est = np.array([r["estimate"] for r in sel])
                truth = np.array([r.get("truth_compressed", r.get("truth")) for r in sel])
                out.append(dict(design=design, length=length, method=method, n=len(sel), n_unavailable=miss,
                                mean_estimate=float(est.mean()) if len(est) else None,
                                mean_truth=float(truth.mean()) if len(est) else None,
                                mean_bias=float((est - truth).mean()) if len(est) else None,
                                sd_estimate=float(est.std(ddof=1)) if len(est) > 1 else None,
                                mean_retained_gap=(float(np.mean([r["retained_gap"] for r in sel]))
                                                   if sel and "retained_gap" in sel[0] else None)))
    return out


def gate(records):
    frozen = json.loads(FROZEN.read_text())
    mode_map = {"full": "full", "pca2": "pca2", "pca3": "pca3"}
    ref = {(r["seed"], r["window_samples"], r["mode"]): r["cmi_nats"] for r in frozen if r["endpoint"] == "scalar_future"}
    checked = bad = 0
    for r in records:
        if r["design"] == "nuisance" and r["method"] in mode_map:
            key = (r["seed"], r["length"], mode_map[r["method"]])
            if key in ref:
                checked += 1
                bad += abs(ref[key] - r["estimate"]) > 1e-12
    return {"checked": checked, "mismatches": int(bad), "passed": checked > 0 and bad == 0}


def figure(summary):
    designs = [("nuisance", "(a) Nuisance conditioners\ntruth 0.635 nats, any compression"),
               ("structured", "(b1) Informative, tensor-structured"),
               ("structured_nuisance", "(b2) Informative + large unstructured nuisance")]
    colors = {"full": "#17659c", "full18": "#17659c", "pca2": "#8aa9c1", "pca3": "#5f8aa8",
              "cp2": "#c4571a", "cp3": "#e38b4a"}
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for j, (design, title) in enumerate(designs):
        sel = [s for s in summary if s["design"] == design and s["mean_estimate"] is not None]
        methods = sorted({s["method"] for s in sel}, key=lambda m: (m.startswith("cp"), m))
        for row, (key, lab) in enumerate((("mean_estimate", "mean KSG estimate (nats)"),
                                          ("mean_bias", "mean bias to analytic truth of what is conditioned on"))):
            ax = axes[row, j]
            for k, m in enumerate(methods):
                vals = [next((s[key] for s in sel if s["method"] == m and s["length"] == L), np.nan) for L in LENGTHS]
                ax.bar(np.arange(3) - .4 + .8 / len(methods) * (k + .5), vals, .8 / len(methods) * .92,
                       color=colors[m], label=m)
            if row == 0:
                tr = [next((s["mean_truth"] for s in sel if s["length"] == L), np.nan) for L in LENGTHS]
                ax.plot(np.arange(3), tr, "k_", markersize=40, label="truth (compressed)")
                ax.set_title(title, fontsize=11)
                if j == 0:
                    ax.legend(fontsize=7)
            else:
                ax.axhline(0, color="k", linewidth=.8)
            ax.set_xticks(range(3), [f"{L} samples" for L in LENGTHS])
            ax.set_ylabel(lab, fontsize=9)
            ax.grid(axis="y", color="0.9"); ax.set_axisbelow(True)
    fig.suptitle("Gaussian bias test: KSG with full, PCA and CP-compressed conditioners (20 realizations per cell)", fontsize=14)
    fig.supxlabel("(a) reproduces the frozen nuisance design (gate: identical to frozen values). (b) conditioners carry information; "
                  "truth is analytic for the exact linear compression each method used (per realization).\n"
                  "Compare estimate with the TRUTH shown for the same method: compression can lower the truth itself.",
                  fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"09_cp_gaussian_bias.{ext}", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    seeds = range(15000, 15003) if args.smoke else SEEDS
    lengths = (1351,) if args.smoke else LENGTHS
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    jobs_a = [(s, L, config) for s in seeds for L in lengths]
    jobs_b = [(d, s, L, config) for d in ("structured", "structured_nuisance") for s in seeds for L in lengths]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [r for rows in pool.map(nuisance_task, jobs_a) for r in rows]
        records += [r for rows in pool.map(informative_task, jobs_b) for r in rows]
    records = json_safe(records)
    summary = summarize(records)
    result = gate(records)
    (OUT / "PROTOCOL.json").write_text(json.dumps(json_safe({
        "truth_nuisance_nats": .5 * np.log(3.56), "lengths": lengths, "seeds": [seeds.start, seeds.stop - 1],
        "tensor_shape": SHAPE, "informative": dict(R0=R0, H=H, W_Y=W_Y, direct=DIRECT, sigma_z=SIGMA_Z,
                                                   nuisance_factors=K_NUIS, nuisance_scale=dict(structured=0.0, structured_nuisance=2.0)),
        "cp_conditioner": cp_settings(config), "gate_vs_frozen": result}), indent=2) + "\n")
    suffix = "_smoke" if args.smoke else ""
    (OUT / f"records{suffix}.json").write_text(json.dumps(records) + "\n")
    with (OUT / f"summary{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    print(f"gate vs frozen: {result['checked'] - result['mismatches']}/{result['checked']} identical, passed={result['passed']}")
    for s in summary:
        print(f"{s['design']:20s} n={s['length']:5d} {s['method']:7s} est={s['mean_estimate'] if s['mean_estimate'] is None else round(s['mean_estimate'], 3)} "
              f"truth={s['mean_truth'] if s['mean_truth'] is None else round(s['mean_truth'], 3)} "
              f"bias={s['mean_bias'] if s['mean_bias'] is None else round(s['mean_bias'], 3)} unavailable={s['n_unavailable']}")
    if not args.smoke:
        figure(summary)
        (FIG / "09_cp_gaussian_bias.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
