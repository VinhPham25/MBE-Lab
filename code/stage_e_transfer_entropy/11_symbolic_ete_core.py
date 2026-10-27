"""Effective symbolic conditional TE with matched observed/surrogate lag searches.

The raw pipeline fits source/target symbols and PCA-score quantizers once per
window and preserves every pair's complete conditioner list. ETE reuses that
representation for observed and source-shift null maxima over the same lags and
common target times. ETE subtracts the maximum-null mean (or median); p-values
use the finite-sample plus-one correction. Shifts exclude the searched lag range
plus a near-zero margin. This source-shift null is empirically calibrated, not
an exact conditional-randomization test for arbitrary dependent conditioners.

Unavailable ROIs and unsupported probability tables stay NaN with validity masks.
No surrogate or observed calculation silently drops conditioning. Historical
single-composite metadata is insufficient and must be recomputed.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrapping (mirrors every other Stage E module)
# ---------------------------------------------------------------------------
_STAGE_E_ROOT = Path(__file__).parent           # stage_e_transfer_entropy/
_CODE_ROOT = _STAGE_E_ROOT.parent               # code/

if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
if str(_STAGE_E_ROOT) not in sys.path:
    sys.path.insert(0, str(_STAGE_E_ROOT))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level lazy import (load once, reuse across calls)
# ---------------------------------------------------------------------------
_MULTIVARIATE_MOD = None   # phase_2/06_multivariate_dspte.py — compute_conditional_dspte_at_lag


def _get_multivariate_mod() -> object:
    """Return cached phase_2/06_multivariate_dspte module (method-agnostic reuse)."""
    global _MULTIVARIATE_MOD
    if _MULTIVARIATE_MOD is None:
        import importlib.util as _ilu

        spec = _ilu.spec_from_file_location(
            "multivariate_dspte_ete_core", _STAGE_E_ROOT / "phase_2" / "06_multivariate_dspte.py"
        )
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MULTIVARIATE_MOD = mod
    return _MULTIVARIATE_MOD


def _load_config_if_none(config: Optional[dict]) -> dict:
    """Load config.yaml from disk if config dict not yet provided."""
    if config is not None:
        return config
    try:
        from utils import load_config  # noqa

        return load_config()
    except ImportError:
        return {}


# ===========================================================================
# Section 10.3 — Circular-shift surrogate generator (method-agnostic)
# ===========================================================================

def generate_circular_shift_surrogate(
    S_x: np.ndarray,
    min_shift: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate one circular-shift surrogate of a symbolic sequence.

    Draws a random integer offset ``r ~ Uniform(min_shift, T' - min_shift)``
    and returns ``np.roll(S_x, r)``.  Operates on any integer symbol array
    regardless of which phase (phase-domain or amplitude-domain) produced
    it — this function has no knowledge of the underlying signal domain.

    Parameters
    ----------
    S_x : np.ndarray, shape (T',), dtype int
        Source symbol sequence to be shifted.
    min_shift : int
        Minimum |shift| in samples (``config.<method>.ete.min_shift_fraction
        * T'``, enforced by the caller).  Guards against near-zero shifts
        that would leave ``S_x`` almost unchanged (an uninformative null
        realisation nearly identical to the real data).
    rng : np.random.Generator
        Seeded random generator — pass a freshly-seeded generator (or reuse
        one across calls within a single pair's surrogate loop) for
        reproducibility.

    Returns
    -------
    np.ndarray, shape (T',), dtype int
        Circularly-shifted copy of ``S_x``.  Same multiset of symbol values
        (marginal distribution exactly preserved by construction), but the
        specific time alignment with ``S_y`` is destroyed.

    Notes
    -----
    If ``T' - min_shift <= min_shift`` (i.e. the sequence is too short for
    the requested minimum shift fraction to leave a valid sampling range),
    falls back to a single fixed offset of ``T' // 2`` (still guaranteed to
    avoid the zero-offset identity shift) and logs a warning.
    """
    S_x = np.asarray(S_x)
    T_prime = len(S_x)
    min_shift = max(1, int(min_shift))
    upper = T_prime - min_shift

    if upper <= min_shift:
        r = T_prime // 2 if T_prime > 1 else 0
        logger.warning(
            "generate_circular_shift_surrogate: T'=%d too short for "
            "min_shift=%d (valid sampling range empty) — using fixed "
            "fallback shift r=%d.",
            T_prime, min_shift, r,
        )
    else:
        r = int(rng.integers(min_shift, upper))

    return np.roll(S_x, r)


# ===========================================================================
# Section 10.4 — Per-pair ETE + full-matrix ETE (method-agnostic core)
# ===========================================================================

def compute_pair_ete(
    S_x: np.ndarray, S_y: np.ndarray, S_z_list: "list[np.ndarray]",
    u_opt: int, k0: int, ete_params: dict, sparsity_threshold: float = 0.95,
    seed: Optional[int] = None, u_max: Optional[int] = None, conditioner_alignment="source",
) -> dict:
    """Compare observed and source-shift surrogate maxima over identical lags.

    A caller doing a lag search must pass its complete u_max. Omitting u_max
    explicitly requests a prespecified single-lag test, retained for direct API
    users. The window API always supplies the complete configured search range.
    Score quantizers/conditioners are held fixed. This source-shift null still
    requires empirical calibration, especially for dependent conditioners.
    """
    from conditional_te import lag_profiles, at_lag
    t0 = time.perf_counter()
    S_x = np.asarray(S_x)
    S_y = np.asarray(S_y)
    S_z_list = [np.asarray(z) for z in S_z_list]
    n_surrogates = int(ete_params.get("n_surrogates", 500))
    if n_surrogates < 1:
        raise ValueError("At least one surrogate is required.")
    if ete_params.get("floor_estimator", "mean") not in ("mean", "median"):
        raise ValueError("floor_estimator must be mean or median.")
    alternative = ete_params.get("p_value_alternative", "greater")
    if alternative not in ("greater", "two-sided"):
        raise ValueError("Unsupported p-value alternative.")
    lags = list(range(1, u_max + 1)) if u_max is not None else [u_opt]
    profile = lag_profiles(S_x, S_y, S_z_list, k0, lags, conditioner_alignment)[0]
    # Prevent the searched lags from undoing the source shift. The additional
    # configured margin also separates the surrogate from near-zero shifts.
    margin = max(1, int(round(float(ete_params.get("min_shift_fraction", .05)) * len(S_x))))
    min_shift = max(lags) + margin
    valid = bool(np.isfinite(profile).all()) and 2 * min_shift < len(S_x)
    reason = ("insufficient_joint_table_samples" if not np.isfinite(profile).all()
              else "insufficient_source_shift_range" if not valid else None)
    if not valid:
        return {"raw_te": float("nan"), "ete": float("nan"),
                "p_value": float("nan"), "null_mean": float("nan"),
                "null_std": float("nan"), "z_score": float("nan"),
                "null_distribution": np.full(n_surrogates, np.nan),
                "n_surrogates": n_surrogates, "min_shift": min_shift,
                "valid": False, "invalid_reason": reason, "fallback": False,
                "n_surrogate_fallbacks": 0, "elapsed_s": time.perf_counter() - t0}
    raw_te = float(profile.max())
    optimal_delay = lags[int(np.argmax(profile))]
    crop = max(lags) - optimal_delay
    _, lag_meta = at_lag(S_x[crop:], S_y[crop:], [z[crop:] for z in S_z_list], optimal_delay, k0, conditioner_alignment=conditioner_alignment)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, len(S_x) - min_shift + 1, size=n_surrogates)
    unique, inverse = np.unique(shifts, return_inverse=True)
    sources = S_x[(np.arange(len(S_x))[None, :] - unique[:, None]) % len(S_x)]
    null_profiles = lag_profiles(sources, S_y, S_z_list, k0, lags, conditioner_alignment)
    null_distribution = null_profiles.max(axis=1)[inverse]
    null_mean = float(null_distribution.mean())
    null_std = float(null_distribution.std(ddof=1)) if n_surrogates > 1 else 0.0
    floor = null_mean if ete_params.get("floor_estimator", "mean") == "mean" else float(np.median(null_distribution))
    ete = raw_te - floor
    if ete_params.get("clip_negative", False):
        ete = max(0., ete)
    if alternative == "greater":
        extreme = np.count_nonzero(null_distribution >= raw_te)
    else:
        extreme = np.count_nonzero(np.abs(null_distribution - null_mean) >= abs(raw_te - null_mean))
    return {"raw_te": raw_te, "ete": float(ete),
            "p_value": float((extreme + 1) / (n_surrogates + 1)),
            "null_mean": null_mean, "null_std": null_std,
            "z_score": (raw_te - null_mean) / null_std if null_std > 1e-12 else float("nan"),
            "null_distribution": null_distribution,
            "n_surrogates": n_surrogates, "min_shift": min_shift,
            "valid": True, "invalid_reason": None, "fallback": False,
            "n_surrogate_fallbacks": 0, "sparsity_pct": lag_meta["sparsity_pct"],
            "mean_count_occupied": lag_meta["mean_count_occupied"],
            "optimal_delay": optimal_delay, "searched_lags": lags,
            "null_statistic": "max_over_lags" if u_max is not None else "prespecified_lag",
            "elapsed_s": time.perf_counter() - t0}



def compute_symbolic_ete_matrix(
    raw_compute_fn: Callable[[np.ndarray, dict, "Optional[list[str]]"], tuple],
    window_data: np.ndarray,
    config: dict,
    roi_names: "Optional[list[str]]" = None,
    method_key: str = "phase_4",
    history_training_data=None,
) -> tuple[dict, dict]:
    """Compute raw/ETE matrices for one window using an identical lag search.

    raw_compute_fn must return symbols, valid_indices, a conditioning config
    hash, and conditioner_symbols_per_pair. Every retained PC is a separate
    symbolic conditioner. The window configuration supplies the complete u_max
    for every surrogate. Off-diagonal missing/unsupported entries remain NaN;
    valid_edge_mask marks available inference and valid_roi_mask marks inputs.
    """
    te_cfg = config.get("stage_e_transfer_entropy", {})
    method_cfg = te_cfg.get(method_key, {})
    ete_params = method_cfg.get("ete", {})
    sparsity_threshold = float(method_cfg.get("sparsity_fallback_threshold", 0.95))
    seed_base = int(ete_params.get("random_seed_base", 42))

    t0 = time.perf_counter()
    if history_training_data is not None:
        EC_matrix, delay_matrix, metadata = raw_compute_fn(
            window_data, config, roi_names, history_training_data=history_training_data)
    else:
        EC_matrix, delay_matrix, metadata = raw_compute_fn(window_data, config, roi_names)
    elapsed_raw_s = time.perf_counter() - t0

    symbol_seqs = metadata.get("symbol_seqs", [])
    valid_indices = metadata.get("valid_indices", [])
    k0 = int(metadata.get("k0", 4))
    n_valid = len(symbol_seqs)

    # ------------------------------------------------------------------
    # Section 10.2 (Stage 2 fix) — resolve the per-pair PCA composite
    # conditioning contract. See module docstring for the full rationale
    # and the three possible outcomes (stored composite / real-pipeline
    # bivariate / raw_compute_fn predates this contract).
    # ------------------------------------------------------------------
    has_z_composite_contract = "z_composite_per_pair" in metadata
    z_composite_per_pair = metadata.get("z_composite_per_pair", {}) or {}
    stored_conditioning_hash = metadata.get("conditioning_config_hash")

    if stored_conditioning_hash is not None:
        from utils_te import compute_conditioning_config_hash  # noqa

        current_conditioning_hash = compute_conditioning_config_hash(
            config, method_key, k0
        )
        if current_conditioning_hash != stored_conditioning_hash:
            raise ValueError(
                f"compute_symbolic_ete_matrix [{method_key}]: stored "
                f"conditioning_config_hash={stored_conditioning_hash!r} does "
                f"not match the current run's hash="
                f"{current_conditioning_hash!r}. The z_composite_per_pair "
                f"composites in this window's metadata were built under a "
                f"different parameter set (filter/embedding/k0/PCA "
                f"settings) than the current config — reusing them would "
                f"silently invalidate the ETE surrogate null. Refusing to "
                f"proceed; recompute raw_compute_fn's metadata under the "
                f"current config instead of reusing a stale one."
            )

    ETE_matrix = np.full_like(EC_matrix, np.nan)
    np.fill_diagonal(ETE_matrix, 0.0)
    null_mean_matrix = np.full_like(EC_matrix, np.nan)
    null_std_matrix = np.full_like(EC_matrix, np.nan)
    p_value_matrix = np.full_like(EC_matrix, np.nan)
    z_score_matrix = np.full_like(EC_matrix, np.nan)
    pair_meta: dict = {}

    matrices = {
        "raw": EC_matrix,
        "ete": ETE_matrix,
        "delay": delay_matrix,
        "null_mean": null_mean_matrix,
        "null_std": null_std_matrix,
        "p_value": p_value_matrix,
        "z_score": z_score_matrix,
        "valid_edge_mask": np.zeros_like(EC_matrix, dtype=bool),
        "valid_roi_mask": np.asarray([i in valid_indices for i in range(len(EC_matrix))]),
    }

    if n_valid < 2:
        logger.warning(
            "compute_symbolic_ete_matrix [%s]: fewer than 2 valid ROIs (%d) "
            "— returning zero/NaN ETE matrices.", method_key, n_valid,
        )
        return matrices, {
            "raw_metadata": metadata, "pair_meta": pair_meta,
            "n_valid": n_valid, "k0": k0, "method_key": method_key,
            "elapsed_raw_s": elapsed_raw_s, "elapsed_ete_s": 0.0,
        }

    t1 = time.perf_counter()
    te_profiles = metadata.get("te_profiles", {})

    for src_v in range(n_valid):
        for tgt_v in range(n_valid):
            if src_v == tgt_v:
                continue

            src_orig = valid_indices[src_v]
            tgt_orig = valid_indices[tgt_v]

            if not np.isfinite(EC_matrix[src_orig, tgt_orig]) or not np.isfinite(delay_matrix[src_orig, tgt_orig]):
                continue
            u_opt = int(delay_matrix[src_orig, tgt_orig])
            if u_opt < 1:
                # Degenerate/zero-connectivity pair — skip surrogate cost.
                continue

            S_x = symbol_seqs[src_v]
            S_y = symbol_seqs[tgt_v]

            # Section 10.2 (Stage 2 fix) — condition on the exact stored
            # PCA composite the real pipeline used for this pair, not on
            # the full raw per-ROI symbol set (which builds a mismatched,
            # higher-dimensional table that would trigger its own sparsity
            # fallback — see module docstring).
            stored = metadata.get("conditioner_symbols_per_pair")
            if stored is None or (src_v, tgt_v) not in stored:
                raise ValueError("Raw pipeline did not preserve the complete pair conditioning set; recompute it.")
            S_z_list = stored[(src_v, tgt_v)]
            z_composite_source = "stored_conditioner_symbols"

            # Deterministic per-(window, pair) seed so identical
            # (window, pair, seed_base) always reproduces the same null
            # distribution (Section 10.8 reproducibility smoke test).
            seed = seed_base + src_v * 1009 + tgt_v * 101

            if ete_params.get("surrogate_method", "circular_shift") == "conditional_target_bootstrap":
                if not metadata.get("history_training_independent", False):
                    pair_meta[(src_v, tgt_v)] = {"valid": False,
                        "invalid_reason": "independent_history_training_required"}
                    continue
                from joint_history_te import target_bootstrap_pair
                try:
                    result = target_bootstrap_pair(metadata, src_v, tgt_v, ete_params,
                        int(te_cfg.get("signal", {}).get("u_max", 50)), seed)
                except ValueError as exc:
                    pair_meta[(src_v, tgt_v)] = {"valid": False, "invalid_reason": str(exc)}
                    continue
            else:
                result = compute_pair_ete(
                    S_x, S_y, S_z_list, u_opt=u_opt, k0=k0,
                    ete_params=ete_params, sparsity_threshold=sparsity_threshold,
                    seed=seed,
                    conditioner_alignment=metadata.get("conditioner_alignment", "source"),
                    u_max=int(te_cfg.get("signal", {}).get("u_max", 50)),
                )

            ETE_matrix[src_orig, tgt_orig] = result["ete"]
            null_mean_matrix[src_orig, tgt_orig] = result["null_mean"]
            null_std_matrix[src_orig, tgt_orig] = result["null_std"]
            p_value_matrix[src_orig, tgt_orig] = result["p_value"]
            z_score_matrix[src_orig, tgt_orig] = result["z_score"]

            # Diagnostic: compare against the original multidelay-search
            # value at this same lag (see module docstring's PCA note).
            profile = te_profiles.get((src_v, tgt_v))
            raw_orig = None
            if profile is not None and 1 <= u_opt <= len(profile):
                raw_orig = float(np.asarray(profile)[u_opt - 1])
            pca_consistency_ratio = (
                result["raw_te"] / raw_orig
                if (raw_orig is not None and raw_orig > 1e-12)
                else float("nan")
            )

            pair_meta[(src_v, tgt_v)] = {
                **result,
                "raw_te_original_pipeline": raw_orig,
                "pca_consistency_ratio": pca_consistency_ratio,
                # Section 10.2 (Stage 2 fix) — distinct from
                # pca_consistency_ratio: which conditioning source ETE's
                # surrogate loop actually used for this pair/window.
                "z_composite_source": z_composite_source,
            }

    matrices["valid_edge_mask"] = np.isfinite(p_value_matrix) & ~np.eye(len(EC_matrix), dtype=bool)
    matrices["valid_roi_mask"] = np.asarray(metadata.get("valid_roi_mask", [i in valid_indices for i in range(len(EC_matrix))]))
    elapsed_ete_s = time.perf_counter() - t1

    meta = {
        "raw_metadata": metadata,
        "pair_meta": pair_meta,
        "n_valid": n_valid,
        "k0": k0,
        "method_key": method_key,
        "elapsed_raw_s": elapsed_raw_s,
        "elapsed_ete_s": elapsed_ete_s,
    }
    return matrices, meta


# ===========================================================================
# Section 10.8 — Smoke tests (run via  python3 11_symbolic_ete_core.py)
# ===========================================================================

def _get_phase4_raw_fn():
    """Lazy-load compute_amplitude_conditional_dste_matrix for smoke tests."""
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location(
        "amplitude_dste_for_ete_smoke",
        _STAGE_E_ROOT / "phase_4" / "14_amplitude_dste.py",
    )
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_amplitude_conditional_dste_matrix


def _smoke_config(n_surrogates: int = 100, u_max: int = 8) -> dict:
    """Minimal config for ETE core smoke tests (no config.yaml needed)."""
    return {
        "stage_e_transfer_entropy": {
            "signal": {"sfreq": 25.0, "embedding_dimension": 2, "u_max": u_max},
            "symbolisation": {
                "ndis_threshold": 0.05,
                "k0_min": 2,
                "k0_max_bivariate": 20,
                "k0_max_multivariate": 2,
                "ng_max_iterations": 300,
                "ng_learning_rate_i": 0.5,
                "ng_learning_rate_f": 0.01,
                "ng_neighbourhood_i": 10.0,
                "ng_neighbourhood_f": 0.1,
            },
            "phase_2": {
                "sparsity_fallback_threshold": 0.95,
                "tau_divergence_ratio": 10.0,
                "degenerate_entropy_threshold": 0.5,
                "conditional_pca": {
                    "enabled": False, "n_components": 1,
                    "min_explained_var_warning_pct": 60,
                },
            },
            "phase_4": {
                "k0_max": 6,
                "ndis_threshold": 0.05,
                "envelope_normalize": True,
                "conditional_pca": {
                    "enabled": False, "n_components": 1,
                    "min_explained_var_warning_pct": 60,
                },
                "min_samples_per_cell": 5,
                "sparsity_fallback_threshold": 0.95,
                "ete": {
                    "n_surrogates": n_surrogates,
                    "surrogate_method": "circular_shift",
                    "min_shift_fraction": 0.05,
                            "floor_estimator": "mean",
                    "clip_negative": False,
                    "p_value_alternative": "greater",
                    "random_seed_base": 42,
                },
            },
        }
    }


def _run_smoke_tests() -> None:
    """
    Section 10.8 smoke tests.

    (a) Synthetic AR model with known ground-truth directionality (reuses
        Phase 4 Section 9.4 Test 5's AR model) — verify ETE preserves/
        sharpens correct-direction dominance after floor subtraction.
    (b) Independent noise-vs-noise pair (no coupling by construction) —
        verify ETE is small and p_value is not systematically < 0.05.
    (c) Reproducibility — same (window, pair, seed) -> identical null
        distribution.
    (d) Profile per-window wall-clock overhead of the full ETE matrix vs.
        raw-only, confirming O(n_surrogates) scaling.
    """
    import logging as _lg

    _lg.basicConfig(level=_lg.WARNING, format="%(levelname)s | %(name)s | %(message)s")
    log = logging.getLogger("smoke_ete_core")
    log.setLevel(_lg.INFO)

    raw_fn = _get_phase4_raw_fn()
    n_fail = 0

    # ------------------------------------------------------------------
    # Test (a): AR model directionality — X(t-3) amplitude drives Y
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("Test (a): AR model directionality — ETE(X->Y) should exceed ETE(Y->X)")
    try:
        N_AR = 1351
        rng2 = np.random.default_rng(seed=42)
        X_ar = np.zeros(N_AR + 100)
        eps_x = rng2.standard_normal(N_AR + 100) * 0.1
        eps_y = rng2.standard_normal(N_AR + 100) * 0.1
        for t in range(2, N_AR + 100):
            X_ar[t] = 0.4 * X_ar[t - 1] - 0.6 * X_ar[t - 2] + eps_x[t]
        Y_ar = np.zeros(N_AR + 100)
        for t in range(3, N_AR + 100):
            Y_ar[t] = 0.9 * abs(X_ar[t - 3]) + eps_y[t]
        X_ar = X_ar[100:]
        Y_ar = Y_ar[100:]
        Y_2roi = np.stack([X_ar, Y_ar], axis=0)

        cfg = _smoke_config(n_surrogates=100, u_max=8)
        matrices, meta = compute_symbolic_ete_matrix(
            raw_fn, Y_2roi, cfg, roi_names=["X", "Y"], method_key="phase_4",
        )
        ete_xy = matrices["ete"][0, 1]
        ete_yx = matrices["ete"][1, 0]
        raw_xy = matrices["raw"][0, 1]
        raw_yx = matrices["raw"][1, 0]
        p_xy = matrices["p_value"][0, 1]
        p_yx = matrices["p_value"][1, 0]

        log.info(
            "Test (a): raw(X->Y)=%.4f raw(Y->X)=%.4f | ETE(X->Y)=%.4f "
            "ETE(Y->X)=%.4f | p(X->Y)=%.3f p(Y->X)=%.3f",
            raw_xy, raw_yx, ete_xy, ete_yx, p_xy, p_yx,
        )
        direction_ok = ete_xy > ete_yx
        if direction_ok:
            log.info("Test (a) PASS \u2713 \u2014 ETE preserves correct directionality X->Y > Y->X")
        else:
            log.error(
                "Test (a) FAIL \u2717 \u2014 ETE(X->Y)=%.4f <= ETE(Y->X)=%.4f", ete_xy, ete_yx,
            )
            n_fail += 1
    except Exception as exc:
        log.error("Test (a) FAIL \u2717 \u2014 %s", exc, exc_info=True)
        n_fail += 1

    # ------------------------------------------------------------------
    # Test (b): independent noise-vs-noise — no coupling by construction
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("Test (b): independent noise pair — ETE should be small, p not systematically < 0.05")
    try:
        rng3 = np.random.default_rng(seed=7)
        N_NOISE = 1351
        X_noise = rng3.standard_normal(N_NOISE)
        Y_noise = rng3.standard_normal(N_NOISE)   # independent of X_noise
        Y_2roi_noise = np.stack([X_noise, Y_noise], axis=0)

        cfg = _smoke_config(n_surrogates=100, u_max=8)
        matrices_n, meta_n = compute_symbolic_ete_matrix(
            raw_fn, Y_2roi_noise, cfg, roi_names=["X", "Y"], method_key="phase_4",
        )
        ete_xy_n = matrices_n["ete"][0, 1]
        ete_yx_n = matrices_n["ete"][1, 0]
        p_xy_n = matrices_n["p_value"][0, 1]
        p_yx_n = matrices_n["p_value"][1, 0]

        log.info(
            "Test (b): ETE(X->Y)=%.4f (p=%.3f)  ETE(Y->X)=%.4f (p=%.3f)",
            ete_xy_n, p_xy_n, ete_yx_n, p_yx_n,
        )
        # Neither p-value should be deep in the significant tail for pure noise.
        not_systematically_significant = (p_xy_n > 0.01) and (p_yx_n > 0.01)
        if not_systematically_significant:
            log.info("Test (b) PASS \u2713 \u2014 no spurious significance on independent noise")
        else:
            log.warning(
                "Test (b) WARN \u2014 p(X->Y)=%.3f p(Y->X)=%.3f (one below 0.01 on a "
                "single realisation can happen by chance ~1%% of the time; not "
                "a hard failure for a single-draw smoke test).",
                p_xy_n, p_yx_n,
            )
    except Exception as exc:
        log.error("Test (b) FAIL \u2717 \u2014 %s", exc, exc_info=True)
        n_fail += 1

    # ------------------------------------------------------------------
    # Test (c): reproducibility — same seed -> identical null distribution
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("Test (c): reproducibility — same (S_x, S_y, S_z, u_opt, seed) -> identical null")
    try:
        rng4 = np.random.default_rng(seed=1)
        S_x_test = rng4.integers(0, 5, size=500)
        S_y_test = rng4.integers(0, 5, size=500)
        ete_params_test = {"n_surrogates": 50, "min_shift_fraction": 0.05}

        result_1 = compute_pair_ete(
            S_x_test, S_y_test, [], u_opt=3, k0=5,
            ete_params=ete_params_test, sparsity_threshold=0.95, seed=123,
        )
        result_2 = compute_pair_ete(
            S_x_test, S_y_test, [], u_opt=3, k0=5,
            ete_params=ete_params_test, sparsity_threshold=0.95, seed=123,
        )
        identical = np.array_equal(result_1["null_distribution"], result_2["null_distribution"])
        same_ete = result_1["ete"] == result_2["ete"]
        if identical and same_ete:
            log.info("Test (c) PASS \u2713 \u2014 identical null distribution and ETE across repeated calls")
        else:
            log.error("Test (c) FAIL \u2717 \u2014 repeated calls with the same seed diverged")
            n_fail += 1
    except Exception as exc:
        log.error("Test (c) FAIL \u2717 \u2014 %s", exc, exc_info=True)
        n_fail += 1

    # ------------------------------------------------------------------
    # Test (d): wall-clock scaling — O(n_surrogates)
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("Test (d): wall-clock overhead scaling vs. n_surrogates")
    try:
        Y_2roi_scale = np.stack([X_ar, Y_ar], axis=0)  # reuse Test (a) AR data

        timings = {}
        for n_surr in (20, 100):
            cfg_s = _smoke_config(n_surrogates=n_surr, u_max=8)
            _, meta_s = compute_symbolic_ete_matrix(
                raw_fn, Y_2roi_scale, cfg_s, roi_names=["X", "Y"], method_key="phase_4",
            )
            timings[n_surr] = meta_s["elapsed_ete_s"]
            log.info(
                "Test (d): n_surrogates=%d  elapsed_raw_s=%.3f  elapsed_ete_s=%.3f",
                n_surr, meta_s["elapsed_raw_s"], meta_s["elapsed_ete_s"],
            )

        ratio_expected = 100 / 20
        ratio_observed = timings[100] / max(timings[20], 1e-9)
        log.info(
            "Test (d): observed elapsed_ete_s ratio (100/20 surrogates) = %.2f "
            "(expected ~%.1f for linear O(n_surrogates) scaling)",
            ratio_observed, ratio_expected,
        )
        # Loose bound — confirms roughly linear scaling, not e.g. quadratic
        # or constant (which would indicate the raw pipeline is being
        # re-run per surrogate instead of once per window).
        scaling_ok = 1.5 <= ratio_observed <= 8.0
        if scaling_ok:
            log.info("Test (d) PASS \u2713 \u2014 scaling consistent with O(n_surrogates)")
        else:
            log.warning(
                "Test (d) WARN \u2014 observed ratio %.2f outside the loose [1.5, 8.0] "
                "sanity band (may be timing noise on a very fast smoke-test "
                "workload — inspect manually on real data during 10.5's benchmark).",
                ratio_observed,
            )
    except Exception as exc:
        log.error("Test (d) FAIL \u2717 \u2014 %s", exc, exc_info=True)
        n_fail += 1

    log.info("=" * 60)
    if n_fail == 0:
        log.info("ALL ETE CORE SMOKE TESTS PASSED \u2713  (0 hard failures)")
    else:
        log.error("%d ETE CORE SMOKE TEST(S) FAILED \u2717", n_fail)
        sys.exit(1)


if __name__ == "__main__":
    _run_smoke_tests()
