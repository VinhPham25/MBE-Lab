"""Registry of NG-free (KSG) research arms: which conditioner compression feeds the estimator.

Adding an arm (e.g. Tucker) = one compressor class in its own module + one entry here.
All arms share the same pair inputs, KSG estimator, Theiler window and Method-3 draws, so
comparisons are paired. Production `conditional_te_v3` is not involved.

Arm result = `continuous_inference`-shaped dict:
    available, observed{cmi_nats}, nulls{name: {available, p_value, mean_nats, ...}},
    invalid_reason / cp_reason when unavailable (callers keep the estimate NaN).
"""
from __future__ import annotations

from cp_conditioner.cp_continuous_te import cp_pair_inference

KSG_ARMS = {
    "ng_free": dict(label="NG-free full", mode="full"),
    "ng_free_pca2": dict(label="NG-free PCA2 (control)", mode="pca2"),
    "ng_free_pca3": dict(label="NG-free PCA3 (control)", mode="pca3"),
    "ng_free_cp2": dict(label="NG-free CP R=2", compressor="cp", rank=2),
    "ng_free_cp3": dict(label="NG-free CP R=3", compressor="cp", rank=3),
}


def ksg_arm_inference(arm, prepared, pair, lags, log_draws, *, scalar_future, seed, settings):
    spec = KSG_ARMS[arm]
    if "compressor" not in spec:
        from validate_continuous_joint_te import continuous_inference
        return continuous_inference(pair, spec["mode"], log_draws, scalar_future=scalar_future, seed=seed)
    if spec["compressor"] != "cp":
        raise ValueError(f"Unknown compressor {spec['compressor']}")
    return cp_pair_inference(prepared, pair, lags, spec["rank"], settings, log_draws,
                             scalar_future=scalar_future, seed=seed)
