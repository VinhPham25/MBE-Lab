"""Read-only provenance audit for the paired real HbO representation study."""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from real_data_te.run_real_data_te import _load, TE

OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_signed_envelope_ng_free_20261115"
FIX = ROOT / "outputs/short_channel_fix"
AFFECTED = ("R1", "R3", "R5", "R8", "R11")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def subject_config(subject):
    path = FIX / "config_short_channel_fix.yaml" if subject in AFFECTED else ROOT / "config.yaml"
    return yaml.safe_load(path.read_text()), path


def load_subject(subject):
    """Explicit routing avoids an incomplete corrected tree falling back silently."""
    cfg, cfg_path = subject_config(subject)
    roi_path = ROOT / cfg["paths"]["stage_d_outputs"] / "linear_gc/expert-novice/roi_signals" / f"sub-{subject}_roi_signals.npz"
    fif_path = ROOT / cfg["paths"]["processed_root"] / "expert-novice" / f"sub-{subject}_task-ExpNovPatternCutting_desc-preprocessed_nirs_raw.fif"
    if not roi_path.exists() or not fif_path.exists():
        raise FileNotFoundError(f"Explicit subject inputs missing: {subject}")
    d = np.load(roi_path, allow_pickle=False)
    data, names, fs = d["data"], d["roi_names"].tolist(), float(d["sfreq"])
    utils = _load("representation_utils", TE / "utils_te.py")
    raw = utils.load_preprocessed_fif(subject, config=cfg)
    seg = _load("representation_seg", ROOT / "code/stage_d_granger/02_trial_segmentation.py")
    segments = seg.get_trial_segments(raw, config=cfg)
    return data, names, fs, raw, segments, cfg_path, roi_path, fif_path


def audit():
    logging.disable(logging.CRITICAL)
    import mne
    mne.set_log_level("ERROR")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    groups = cfg["stage_e_transfer_entropy"]["subjects"]
    extract = _load("representation_extract", ROOT / "code/stage_d_granger/01_extract_roi_signals.py")
    records = []
    for group in ("Expert", "Novice"):
        for subject in groups[group]:
            data, names, fs, raw, segments, cfg_path, roi_path, fif_path = load_subject(subject)
            rebuilt, rebuilt_names = extract.extract_roi_signals(raw)
            replay_error = float(np.max(np.abs(data - rebuilt))) if data.shape == rebuilt.shape else float("inf")
            replay_tolerance = 1e-12 * float(np.std(rebuilt))
            if names != rebuilt_names or replay_error > replay_tolerance:
                raise ValueError(f"ROI cache does not reproduce current Stage B extraction: {subject}")
            if fs != 25 or not np.isfinite(data).all():
                raise ValueError(f"Unexpected sample rate/nonfinite ROI cache: {subject}")
            old = FIX / "stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free" / f"sub-{subject}_ng_free_connectivity.npz"
            row = dict(subject=subject, group=group, corrected=subject in AFFECTED,
                       roi_names=names, samples=data.shape[1], sfreq=fs,
                       positive_samples=int((data > 0).sum()), negative_samples=int((data < 0).sum()),
                       segments=[list(map(int, x)) for x in segments],
                       trial_samples=[int(b - a + 1) for a, b in segments],
                       window_counts=[len(range(1350, b - a + 1, 1350)) for a, b in segments],
                       exact_roi_replay=bool(np.array_equal(data, rebuilt)),
                       roi_replay_max_abs_error=replay_error, roi_replay_tolerance=replay_tolerance,
                       corrected_ng_free_artifact_exists=old.exists(),
                       files={str(p.relative_to(ROOT)): sha(p) for p in (cfg_path, roi_path, fif_path)})
            records.append(row)
            print(subject, group, names, row["trial_samples"], row["window_counts"], f"ROI replay error={replay_error:g}", flush=True)
    report = dict(subjects=records, excluded=groups["excluded"],
                  b6_check_sha256=sha(FIX / "stage_b_processed/b6_fix_check.csv"),
                  note="Explicit corrected inputs for five affected subjects; frozen originals for the other eight. Existing corrected TE outputs are incomplete and are not used as features.")
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "input_audit.json"
    serialized = json.dumps(report, indent=2) + "\n"
    if p.exists() and p.read_text() != serialized:
        raise ValueError("Input audit changed; use a new output directory")
    p.write_text(serialized)
    return report


if __name__ == "__main__":
    audit()
