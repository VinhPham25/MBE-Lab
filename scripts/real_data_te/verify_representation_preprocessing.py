"""Reproduce corrected Stage B inputs read-only; never save over a FIF."""
import logging
import sys
from pathlib import Path

import mne
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from real_data_te.audit_representation_inputs import AFFECTED, FIX, OUT, sha
from real_data_te.run_representation_comparison import guard, immutable_json
from real_data_te.run_real_data_te import _load


def main():
    guard()
    logging.disable(logging.CRITICAL)
    mne.set_log_level("ERROR")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    ols = _load("representation_b6_replay", ROOT / "code/stage_b_preprocessing/06_ols_regression.py")
    records = []
    for s in AFFECTED:
        original = ROOT / cfg["paths"]["stage_b_outputs"] / f"mbll/{s}/{s}_haemo_raw.fif"
        corrected = FIX / "stage_b_processed/processed_data/expert-novice" / f"sub-{s}_task-ExpNovPatternCutting_desc-preprocessed_nirs_raw.fif"
        mbll = mne.io.read_raw_fif(original, preload=True, verbose="ERROR")
        saved = mne.io.read_raw_fif(corrected, preload=True, verbose="ERROR")
        params = ols.get_glm_params()
        params.exclude_bad_short_channels = True
        replay, _, _, meta = ols.apply_glm_regression(mbll, params, verbose=False)
        a, b = replay.get_data(), saved.get_data()
        error = float(np.max(abs(a - b)))
        # FIF uses float32 by default; tolerate only its expected roundoff scale.
        tolerance = float(2e-7 * np.max(abs(a)))
        assert replay.ch_names == saved.ch_names and a.shape == b.shape
        assert error <= tolerance, (s, error, tolerance)
        r = dict(subject=s, mbll_sha256=sha(original), corrected_fif_sha256=sha(corrected),
                 bad_short_channels_excluded=meta["short_channels_excluded_as_bad"],
                 max_abs_error=error, tolerance=tolerance, passed=True,
                 exact_after_float32_roundtrip=bool(np.array_equal(a.astype(np.float32).astype(float), b)))
        records.append(r)
        print(s, len(r["bad_short_channels_excluded"]), error, r["exact_after_float32_roundtrip"], flush=True)
    immutable_json(OUT / "b6_provenance_replay.json", dict(source_sha256=sha(__file__), records=records))


if __name__ == "__main__":
    main()
