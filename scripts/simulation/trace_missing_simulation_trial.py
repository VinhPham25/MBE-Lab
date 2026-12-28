"""Replay one archived unavailable NG-free trial without changing its settings."""
import sys
import zlib
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from simulation.investigate_existing_benchmarks import OUT, archived, guard, immutable, sha
from simulation import group_sim as G, run_sim_benchmark as S
from real_data_te import run_real_data_te as R
from evaluate_envelope_refinement import get_p4


def main():
    guard()
    import logging, mne
    logging.disable(logging.CRITICAL); mne.set_log_level("ERROR")
    _, subs = archived(1.)
    saved = next(s for s in subs if not np.isfinite(s["feat_ng_free"].mean(0)).any())
    group_size = 7 if saved["group"] == "Expert" else 6
    global_index = int(saved["id"][1:]) - 1
    chunk, local_index = divmod(global_index, group_size)
    generated, _, _ = G.make_cohort(7, 6, 1., 1000000 + chunk, noise=S.SETTINGS["realistic"], save=False)
    subject = generated[local_index + (0 if saved["group"] == "Expert" else 7)]
    np.testing.assert_array_equal(subject["W"], saved["W"])
    trial = int(np.flatnonzero(~np.isfinite(saved["feat_ng_free"]).all(1))[0])
    training = (trial + 1) % len(subject["trials"])
    Y, X = subject["trials"][trial][:, :1351], subject["trials"][training][:, :1351]
    tag = f"c1.0-{saved['id']}-{trial}"
    seed_key = zlib.crc32(tag.encode()) % 100000
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    output, info = R.run_window(Y, X, cfg, get_p4(), 0, f"sim{seed_key}", 1, 1, list(range(5)), methods=S.TE_ARMS)
    replay = {}
    for method in S.TE_ARMS:
        finite = sum(np.isfinite(r["connectivity"]) for r in output[method].values())
        old = int(np.isfinite(saved[f"feat_{method}"][trial]).sum())
        assert finite == old
        replay[method] = dict(current_finite_pairs=int(finite), archived_finite_pairs=old)
    immutable(OUT / "missing_trial_trace.json", dict(source_sha256=sha(__file__), subject=saved["id"],
              effect=1., chunk=chunk, trial=trial + 1, training_trial=training + 1,
              available_trials=int(np.isfinite(saved["feat_ng_free"]).all(1).sum()),
              total_trials=len(subject["trials"]), current_code_availability=replay, info=info))
    print(saved["id"], trial + 1, replay, info["_window"], flush=True)


if __name__ == "__main__":
    main()
