"""Pure-numpy CP (CANDECOMP/PARAFAC) decomposition with out-of-sample projection.

Research code, no TE knowledge. Mode 0 of the tensor is TIME (samples). Fitting returns only the
frozen NON-time factors (unit-norm columns, sorted, sign-fixed); time scores for ANY window,
training or evaluation, come from `project_scores`, so evaluation data can never alter factors.

Failures raise `CPError(reason)` with a short machine-readable reason; callers record the
reason and keep the estimate NaN (never 0).
"""
from __future__ import annotations

import numpy as np


class CPError(ValueError):
    """A CP fit/projection that cannot be trusted; `reason` is a short stable code."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def unfold(tensor, mode):
    return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def khatri_rao(factors):
    """Column-wise Kronecker product; first factor varies slowest (matches C-order reshape)."""
    out = factors[0]
    rank = out.shape[1]
    for f in factors[1:]:
        out = (out[:, None, :] * f[None, :, :]).reshape(-1, rank)
    return out


def reconstruct(time_factor, factors, shape):
    return (time_factor @ khatri_rao(factors).T).reshape(shape)


def _init_factors(tensor, rank, rng, svd_init):
    factors = []
    for mode in range(tensor.ndim):
        size = tensor.shape[mode]
        if svd_init:
            u = np.linalg.svd(unfold(tensor, mode), full_matrices=False)[0][:, :rank]
            if u.shape[1] < rank:
                u = np.column_stack([u, rng.normal(size=(size, rank - u.shape[1]))])
            factors.append(u.copy())
        else:
            factors.append(rng.normal(size=(size, rank)))
    return factors


def _solve(unfolded, kr, others, ridge):
    gram = np.ones((kr.shape[1], kr.shape[1]))
    for f in others:
        gram = gram * (f.T @ f)
    gram = gram + ridge * np.mean(np.diag(gram)) * np.eye(len(gram))
    return np.linalg.solve(gram, (unfolded @ kr).T).T


def _canonical(time_factor, factors):
    """Absorb scale into time, sort components by energy, fix signs (deterministic output)."""
    time_factor, factors = time_factor.copy(), [f.copy() for f in factors]
    for r in range(time_factor.shape[1]):
        for f in factors:
            norm = np.linalg.norm(f[:, r])
            f[:, r] /= max(norm, 1e-300)
            time_factor[:, r] *= norm
            if f[np.argmax(np.abs(f[:, r])), r] < 0:
                f[:, r] *= -1
                time_factor[:, r] *= -1
    order = np.argsort(-np.linalg.norm(time_factor, axis=0), kind="stable")
    return time_factor[:, order], [f[:, order] for f in factors]


def _congruence_product(time_factor, factors):
    """Tucker congruence product between component pairs; strongly negative = 2-factor degeneracy."""
    rank = time_factor.shape[1]
    if rank < 2:
        return 0.0
    product = np.ones((rank, rank))
    for f in [time_factor, *factors]:
        unit = f / np.maximum(np.linalg.norm(f, axis=0), 1e-300)
        product = product * (unit.T @ unit)
    return float(np.min(product[~np.eye(rank, dtype=bool)]))


def cp_als(tensor, rank, *, n_restarts=5, max_iter=500, tol=1e-8, ridge=1e-8, seed=0,
           degeneracy_congruence=0.8, min_fit=1e-6):
    """Fit rank-R CP to `tensor` (mode 0 = time). Returns dict with frozen non-time `factors`.

    Raises CPError for invalid input, no converged restart, collapsed or degenerate components.
    """
    tensor = np.asarray(tensor, dtype=float)
    if tensor.ndim < 2 or not np.isfinite(tensor).all():
        raise CPError("invalid_tensor", "finite array with >=2 modes required")
    if not isinstance(rank, (int, np.integer)) or rank < 1:
        raise CPError("invalid_rank", str(rank))
    if rank > tensor.shape[0] - 1 or rank > int(np.prod(tensor.shape[1:])):
        raise CPError("rank_exceeds_data", f"rank {rank} vs shape {tensor.shape}")
    norm = float(np.linalg.norm(tensor))
    if norm <= 1e-12:
        raise CPError("zero_tensor")
    best = None
    runs = []
    for restart in range(int(n_restarts)):
        rng = np.random.default_rng([int(seed), restart])
        factors = _init_factors(tensor, rank, rng, svd_init=(restart == 0))
        unfolded = [unfold(tensor, m) for m in range(tensor.ndim)]
        previous, converged, fit, sweeps = -np.inf, False, -np.inf, 0
        try:
            for sweeps in range(1, int(max_iter) + 1):
                for mode in range(tensor.ndim):
                    others = [f for m, f in enumerate(factors) if m != mode]
                    factors[mode] = _solve(unfolded[mode], khatri_rao(others), others, ridge)
                    if mode != 0:
                        norms = np.linalg.norm(factors[mode], axis=0)
                        if np.any(norms <= 1e-12):
                            raise CPError("collapsed_component", f"mode {mode}")
                        factors[mode] = factors[mode] / norms
                        factors[0] = factors[0] * norms
                residual = unfolded[0] - factors[0] @ khatri_rao(factors[1:]).T
                fit = 1.0 - float(np.linalg.norm(residual)) / norm
                if abs(fit - previous) < tol:
                    converged = True
                    break
                previous = fit
        except (np.linalg.LinAlgError, CPError) as exc:
            runs.append(dict(restart=restart, ok=False, reason=getattr(exc, "reason", "linalg_error")))
            continue
        if not np.isfinite(fit):
            runs.append(dict(restart=restart, ok=False, reason="nonfinite_fit"))
            continue
        time_factor, nontime = _canonical(factors[0], factors[1:])
        congruence = _congruence_product(time_factor, nontime)
        runs.append(dict(restart=restart, ok=True, fit=fit, converged=converged, sweeps=sweeps,
                         congruence=congruence))
        degenerate = congruence < -float(degeneracy_congruence)
        if converged and not degenerate and (best is None or fit > best["fit"]):
            best = dict(fit=fit, factors=nontime, time_factor=time_factor, sweeps=sweeps,
                        congruence=congruence, restart=restart)
    if best is None:
        reasons = sorted({r.get("reason", "not_converged" if not r.get("converged") else "degenerate_components")
                          for r in runs if not (r["ok"] and r["converged"]
                                                and r["congruence"] >= -degeneracy_congruence)})
        raise CPError("no_valid_restart", ",".join(reasons) or "unknown")
    if best["fit"] < min_fit:
        raise CPError("fit_below_minimum", f"{best['fit']:.3g}")
    best["n_restarts_ok"] = sum(r["ok"] and r["converged"] for r in runs)
    best["n_restarts"] = int(n_restarts)
    best["rank"] = int(rank)
    return best


def project_scores(tensor, factors, *, ridge=1e-8, max_condition=1e8):
    """Time scores for ANY window: least squares on Khatri-Rao of the frozen non-time factors."""
    tensor = np.asarray(tensor, dtype=float)
    if not np.isfinite(tensor).all():
        raise CPError("invalid_tensor", "non-finite window values")
    if tensor.shape[1:] != tuple(f.shape[0] for f in factors):
        raise CPError("shape_mismatch", f"{tensor.shape} vs {[f.shape[0] for f in factors]}")
    kr = khatri_rao(factors)
    gram = kr.T @ kr
    condition = float(np.linalg.cond(gram))
    if not np.isfinite(condition) or condition > max_condition:
        raise CPError("ill_conditioned_projection", f"cond={condition:.3g}")
    gram = gram + ridge * np.mean(np.diag(gram)) * np.eye(len(gram))
    flat = tensor.reshape(tensor.shape[0], -1)
    return np.linalg.solve(gram, (flat @ kr).T).T
