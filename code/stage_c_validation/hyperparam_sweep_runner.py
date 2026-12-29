from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import mne
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
PYTHON_BIN = ROOT / ".venv" / "bin" / "python"


FIXED = {
    "flag_nuisance_r_method": 2,
    "glm_solve_method": 1,
    "event_ids": [1],
    "short_separation_threshold": 15,
}

BASELINE = {
    "motion_detection": {
        "AMPthresh": 5.0,
        "STDEVthresh": 20,
        "tMotion": 0.5,
        "t_mask": 0.5,
        "use_amp_only": True,
    },
    "rpca": {"n_components": 0.80, "max_iterations": 5, "min_channels_flagged": 5},
    "short_channel_regression": {
        "trange": [-25, 100],
        "gaussian_std_s": 1.0,
        "gaussian_step_s": 1.0,
        "drift_order": 4,
        "orthogonalize_drift_nuisance_against_hrf": False,
        "flag_nuisance_r_method": 2,
        "glm_solve_method": 1,
        "event_ids": [1],
        "short_separation_threshold": 15,
    },
}

TESTS = [
    ("Baseline", {}),
    ("1A", {"motion_detection": {"AMPthresh": 7.0, "use_amp_only": True, "tMotion": 0.5, "t_mask": 0.5}}),
    ("1B", {"motion_detection": {"AMPthresh": 3.0, "use_amp_only": True, "tMotion": 0.5, "t_mask": 0.5}}),
    ("1C", {"motion_detection": {"AMPthresh": 5.0, "STDEVthresh": 20, "use_amp_only": False, "tMotion": 0.5, "t_mask": 0.5}}),
    ("2A", {"rpca": {"n_components": 0.90, "max_iterations": 5, "min_channels_flagged": 5}}),
    ("2B", {"rpca": {"n_components": 0.70, "max_iterations": 5, "min_channels_flagged": 5}}),
    ("2C", {"rpca": {"n_components": 0.97, "max_iterations": 5, "min_channels_flagged": 5}}),
    ("2D", {"rpca": {"n_components": 0.80, "max_iterations": 5, "min_channels_flagged": 1}}),
    ("3A", {"short_channel_regression": {"gaussian_step_s": 2.0, "gaussian_std_s": 1.0, "drift_order": 4}}),
    ("3B", {"short_channel_regression": {"gaussian_step_s": 3.0, "gaussian_std_s": 1.5, "drift_order": 4}}),
    ("3C", {"short_channel_regression": {"gaussian_step_s": 4.0, "gaussian_std_s": 2.0, "drift_order": 4}}),
    ("5A", {"short_channel_regression": {"trange": [-5, 100], "gaussian_step_s": 1.0, "gaussian_std_s": 1.0, "drift_order": 4}}),
    ("5B", {"short_channel_regression": {"trange": [-25, 80], "gaussian_step_s": 1.0, "gaussian_std_s": 1.0, "drift_order": 4}}),
    ("5C", {"short_channel_regression": {"trange": [-5, 80], "gaussian_step_s": 1.0, "gaussian_std_s": 1.0, "drift_order": 4}}),
]


def deep_update(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v


def build_cfg(original_text: str, overrides: dict) -> dict:
    cfg = yaml.safe_load(original_text)
    deep_update(cfg["stage_b"]["motion_detection"], BASELINE["motion_detection"])
    deep_update(cfg["stage_b"]["rpca"], BASELINE["rpca"])
    deep_update(cfg["stage_b"]["short_channel_regression"], BASELINE["short_channel_regression"])
    if "motion_detection" in overrides:
        deep_update(cfg["stage_b"]["motion_detection"], overrides["motion_detection"])
    if "rpca" in overrides:
        deep_update(cfg["stage_b"]["rpca"], overrides["rpca"])
    if "short_channel_regression" in overrides:
        deep_update(cfg["stage_b"]["short_channel_regression"], overrides["short_channel_regression"])

    scr = cfg["stage_b"]["short_channel_regression"]
    scr["flag_nuisance_r_method"] = FIXED["flag_nuisance_r_method"]
    scr["glm_solve_method"] = FIXED["glm_solve_method"]
    scr["event_ids"] = FIXED["event_ids"]
    scr["short_separation_threshold"] = FIXED["short_separation_threshold"]

    groups = cfg["datasets"]["expert_novice"].get("groups", {})
    if "Expert" in groups and isinstance(groups["Expert"], list):
        groups["Expert"] = [s for s in groups["Expert"] if s != "R10"]
    return cfg


def run_cmd(args: list[str]):
    proc = subprocess.run(args, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {args}")


def load_evoked(sid: str, stage_b_dir: Path, task: str):
    p = stage_b_dir / f"sub-{sid}_task-{task}_desc-glmhrf_nirs-ave.fif"
    if p.exists():
        ev = mne.read_evokeds(p, verbose=False)[0]
    else:
        cands = sorted(stage_b_dir.glob(f"sub-{sid}_*_desc-glmhrf_*ave.fif"))
        if not cands:
            return None
        ev = mne.read_evokeds(cands[0], verbose=False)[0]
    keep = [i for i, row in enumerate(ev.data) if np.isfinite(row).all()]
    if len(keep) != len(ev.ch_names):
        ev = ev.copy().pick(keep)
    return ev


def region_map_5(ev):
    out = {
        "Left Lateral PFC": [],
        "Central PFC": [],
        "Right Lateral PFC": [],
        "Left Medial M1": [],
        "SMA": [],
    }
    for ch in ev.ch_names:
        if " hbo" not in ch or " hbr" in ch:
            continue
        base = ch.split(" ")[0]
        det = base.split("_")[1]
        if det in {f"D{i}" for i in range(17, 25)} or base == "S8_D9":
            continue
        src = base.split("_")[0]
        if not src.startswith("S") or not src[1:].isdigit():
            continue
        sn = int(src[1:])
        if sn == 1:
            out["Left Lateral PFC"].append(base)
        elif sn == 2:
            out["Central PFC"].append(base)
        elif sn == 3:
            out["Right Lateral PFC"].append(base)
        elif sn in {4, 5, 6, 7}:
            out["Left Medial M1"].append(base)
        elif sn == 8:
            out["SMA"].append(base)
    return out


def compute_metrics(cfg: dict) -> dict:
    ds = cfg["datasets"]["expert_novice"]
    groups = ds["groups"]
    task = ds["bids_task"]
    sf = float(ds.get("sfreq", 25.0))
    tr = cfg["stage_b"]["short_channel_regression"]["trange"]
    t_ref = np.arange(float(tr[0]), float(tr[1]) + 1.0 / sf / 2.0, 1.0 / sf)

    stage_b_dir = ROOT / cfg["paths"]["stage_b_outputs"] / "processed_data" / ds.get("output_folder", "expert-novice")

    ref = None
    for sids in groups.values():
        for sid in sids:
            ev = load_evoked(sid, stage_b_dir, task)
            if ev is not None and len(ev.ch_names):
                ref = ev
                break
        if ref is not None:
            break
    if ref is None:
        raise RuntimeError("No GLM evoked files found for scoring")

    rmap = region_map_5(ref)
    traces = {grp: {"hbo": {r: [] for r in rmap}, "hbr": {r: [] for r in rmap}} for grp in groups}

    for grp, sids in groups.items():
        for sid in sids:
            ev = load_evoked(sid, stage_b_dir, task)
            if ev is None or len(ev.ch_names) == 0:
                continue
            for chrom in ("hbo", "hbr"):
                for region, bases in rmap.items():
                    picks = [f"{b} {chrom}" for b in bases if f"{b} {chrom}" in ev.ch_names]
                    if not picks:
                        continue
                    idx = [ev.ch_names.index(p) for p in picks]
                    trc = ev.data[idx, :].mean(axis=0) * 1e6
                    traces[grp][chrom][region].append(np.interp(t_ref, ev.times, trc))

    agg = {grp: {chrom: {} for chrom in ("hbo", "hbr")} for grp in groups}
    for grp in groups:
        for chrom in ("hbo", "hbr"):
            for region in rmap:
                mats = traces[grp][chrom][region]
                if mats:
                    mat = np.vstack(mats)
                    mean = mat.mean(axis=0)
                    sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
                else:
                    mean = np.full_like(t_ref, np.nan)
                    sd = np.full_like(t_ref, np.nan)
                agg[grp][chrom][region] = {"mean": mean, "sd": sd}

    m2060 = (t_ref >= 20) & (t_ref <= 60)
    t50 = int(np.argmin(np.abs(t_ref - 50.0)))
    nov_pfc = float(np.nanmean(agg["Novice"]["hbo"]["Left Lateral PFC"]["mean"][m2060]))
    exp_pfc = float(np.nanmean(agg["Expert"]["hbo"]["Left Lateral PFC"]["mean"][m2060]))
    exp_m1 = float(np.nanmean(agg["Expert"]["hbo"]["Left Medial M1"]["mean"][m2060]))

    p1 = nov_pfc > 0
    p2 = exp_pfc < nov_pfc
    p3 = exp_m1 > 0

    max_abs = 0.0
    for grp in groups:
        for chrom in ("hbo", "hbr"):
            for region in rmap:
                m = agg[grp][chrom][region]["mean"]
                if np.isfinite(m).any():
                    max_abs = max(max_abs, float(np.nanmax(np.abs(m))))
    p4 = max_abs <= 5.0

    q1_vals = []
    for grp in ("Expert", "Novice"):
        for region in rmap:
            v = agg[grp]["hbo"][region]["sd"][t50]
            if np.isfinite(v):
                q1_vals.append(float(v))
    q1 = float(np.mean(q1_vals)) if q1_vals else np.nan

    mlate = (t_ref >= 80) & (t_ref <= min(100, float(t_ref[-1])))
    q3 = "no"
    for grp in groups:
        for chrom in ("hbo", "hbr"):
            for region in rmap:
                m = agg[grp][chrom][region]["mean"]
                if not np.isfinite(m).any():
                    continue
                peak = float(np.nanmax(np.abs(m[(t_ref >= 5) & (t_ref <= 60)])))
                late = float(np.nanmean(np.abs(m[mlate]))) if np.any(mlate) else np.nan
                if np.isfinite(peak) and np.isfinite(late) and peak > 1e-9 and (late / peak) < 0.7:
                    q3 = "yes"
                    break
            if q3 == "yes":
                break
        if q3 == "yes":
            break

    return {
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "Q1": q1,
        "Q3": q3,
        "Q4": exp_m1,
        "nov_pfc_2060": nov_pfc,
        "exp_pfc_2060": exp_pfc,
        "max_group_mean_abs_uM": max_abs,
        "t_ref": t_ref,
        "agg": agg,
    }


def monotonic_rise_score(metrics: dict) -> float:
    t_ref = metrics["t_ref"]
    m = (t_ref >= 20) & (t_ref <= min(100, float(t_ref[-1])))
    e = metrics["agg"]["Expert"]["hbo"]["Left Lateral PFC"]["mean"][m]
    n = metrics["agg"]["Novice"]["hbo"]["Left Lateral PFC"]["mean"][m]
    x = np.nanmean(np.vstack([e, n]), axis=0)
    dx = np.diff(x)
    if dx.size == 0:
        return np.nan
    return float(np.mean(dx > 0))


def best_for(rows: list[dict], labels: set[str]):
    cand = [r for r in rows if r["Test"] in labels and r["PASS"] and np.isfinite(r["Q1"])]
    if cand:
        return min(cand, key=lambda r: r["Q1"])
    cand = [r for r in rows if r["Test"] in labels and np.isfinite(r["Q1"])]
    return min(cand, key=lambda r: r["Q1"]) if cand else None


def save_tables(rows: list[dict], out_dirs: list[Path]):
    order = [
        "Baseline",
        "1A",
        "1B",
        "1C",
        "2A",
        "2B",
        "2C",
        "2D",
        "3A",
        "3B",
        "3C",
        "4A",
        "4B",
        "4C",
        "5A",
        "5B",
        "5C",
        "Final",
    ]
    by = {r["Test"]: r for r in rows}
    ordered = [by[t] for t in order if t in by]

    fields = [
        "Test",
        "AMPthresh",
        "use_amp_only",
        "n_components",
        "min_ch",
        "gauss_step",
        "gauss_std",
        "drift_order",
        "trange",
        "P1",
        "P2",
        "P3",
        "P4",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "PASS",
    ]
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        with open(od / "hyperparameter_tuning_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in ordered:
                w.writerow({k: r.get(k) for k in fields})

        with open(od / "hyperparameter_tuning_results.md", "w") as f:
            f.write("| Test | AMPthresh | use_amp_only | n_components | min_ch | gauss_step | gauss_std | drift_order | trange | P1 | P2 | P3 | P4 | Q1 (SD µM) | Q2 mono | Q3 return | Q4 M1 amp | PASS? |\n")
            f.write("|---|---:|---|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---|---|---:|---|\n")
            for r in ordered:
                f.write(
                    f"| {r['Test']} | {r['AMPthresh']} | {str(r['use_amp_only']).lower()} | {r['n_components']} | {r['min_ch']} | {r['gauss_step']} | {r['gauss_std']} | {r['drift_order']} | {r['trange']} | {r['P1']} | {r['P2']} | {r['P3']} | {r['P4']} | {r['Q1']:.4f} | {r['Q2']} | {r['Q3']} | {r['Q4']:.4f} | {r['PASS']} |\n"
                )
    return ordered


def copy_test_plots(test_name: str):
    src_dir = ROOT / "outputs" / "stage_c_validation" / "hrf" / "Expert-Novice" / "group"
    for fn in ("hrf_plot_5region_HbO.png", "hrf_plot_5region_HbR.png"):
        src = src_dir / fn
        if src.exists():
            shutil.copy2(src, src_dir / f"{src.stem}_{test_name}{src.suffix}")


def run_one(test_name: str, overrides: dict, original_text: str, baseline_mono: float | None):
    cfg = build_cfg(original_text, overrides)
    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"\n===== RUN {test_name} =====", flush=True)
    run_cmd([str(PYTHON_BIN), "code/stage_b_preprocessing/07_preprocess_study.py", "--study", "expert_novice"])
    run_cmd([str(PYTHON_BIN), "code/stage_c_validation/03_hrf_visualization.py", "--study", "expert_novice"])
    copy_test_plots(test_name)

    m = compute_metrics(cfg)
    mono = monotonic_rise_score(m)
    if test_name == "Baseline":
        q2 = "baseline"
    else:
        if mono < baseline_mono - 0.10:
            q2 = "yes"
        elif mono < baseline_mono - 0.03:
            q2 = "partial"
        else:
            q2 = "no"

    row = {
        "Test": test_name,
        "AMPthresh": cfg["stage_b"]["motion_detection"]["AMPthresh"],
        "use_amp_only": cfg["stage_b"]["motion_detection"]["use_amp_only"],
        "n_components": cfg["stage_b"]["rpca"]["n_components"],
        "min_ch": cfg["stage_b"]["rpca"]["min_channels_flagged"],
        "gauss_step": cfg["stage_b"]["short_channel_regression"]["gaussian_step_s"],
        "gauss_std": cfg["stage_b"]["short_channel_regression"]["gaussian_std_s"],
        "drift_order": cfg["stage_b"]["short_channel_regression"]["drift_order"],
        "trange": cfg["stage_b"]["short_channel_regression"]["trange"],
        "P1": m["P1"],
        "P2": m["P2"],
        "P3": m["P3"],
        "P4": m["P4"],
        "Q1": m["Q1"],
        "Q2": q2,
        "Q3": m["Q3"],
        "Q4": m["Q4"],
        "PASS": bool(m["P1"] and m["P2"] and m["P3"] and m["P4"]),
        "nov_pfc_2060": m["nov_pfc_2060"],
        "exp_pfc_2060": m["exp_pfc_2060"],
        "max_group_mean_abs_uM": m["max_group_mean_abs_uM"],
        "mono_score": mono,
    }
    return row, mono


def main():
    with open(CONFIG_PATH, "r") as f:
        original_text = f.read()

    rows = []
    baseline_mono = None
    series3_rows = []

    try:
        for test_name, overrides in TESTS:
            row, mono = run_one(test_name, overrides, original_text, baseline_mono)
            rows.append(row)
            if test_name == "Baseline":
                baseline_mono = mono
            if test_name in {"3A", "3B", "3C"}:
                series3_rows.append(row)

        best_s3 = best_for(rows, {"3A", "3B", "3C"}) or min(series3_rows, key=lambda r: r["Q1"])
        gs, gstd = best_s3["gauss_step"], best_s3["gauss_std"]
        for test_name, overrides in [
            ("4A", {"short_channel_regression": {"gaussian_step_s": gs, "gaussian_std_s": gstd, "drift_order": 3}}),
            ("4B", {"short_channel_regression": {"gaussian_step_s": gs, "gaussian_std_s": gstd, "drift_order": 5}}),
            ("4C", {"short_channel_regression": {"gaussian_step_s": gs, "gaussian_std_s": gstd, "drift_order": 1}}),
        ]:
            row, _ = run_one(test_name, overrides, original_text, baseline_mono)
            rows.append(row)

        b1 = best_for(rows, {"1A", "1B", "1C"})
        b2 = best_for(rows, {"2A", "2B", "2C", "2D"})
        b3 = best_for(rows, {"3A", "3B", "3C"})
        b4 = best_for(rows, {"4A", "4B", "4C"})
        b5 = best_for(rows, {"5A", "5B", "5C"})

        final_over = {"motion_detection": {}, "rpca": {}, "short_channel_regression": {}}
        if b1:
            final_over["motion_detection"].update(
                {"AMPthresh": b1["AMPthresh"], "use_amp_only": b1["use_amp_only"], "tMotion": 0.5, "t_mask": 0.5, "STDEVthresh": 20}
            )
        if b2:
            final_over["rpca"].update({"n_components": b2["n_components"], "max_iterations": 5, "min_channels_flagged": b2["min_ch"]})
        if b3:
            final_over["short_channel_regression"].update({"gaussian_step_s": b3["gauss_step"], "gaussian_std_s": b3["gauss_std"]})
        if b4:
            final_over["short_channel_regression"].update({"drift_order": b4["drift_order"]})
        if b5:
            final_over["short_channel_regression"].update({"trange": b5["trange"]})

        row, _ = run_one("Final", final_over, original_text, baseline_mono)
        rows.append(row)

        out_uc = ROOT / "outputs" / "stage_c_validation" / "hrf" / "Expert-Novice" / "group"
        out_lc = ROOT / "outputs" / "stage_c_validation" / "hrf" / "expert-novice" / "group"
        ordered = save_tables(rows, [out_uc, out_lc])

        summary = {
            "best_series1": b1,
            "best_series2": b2,
            "best_series3": b3,
            "best_series4": b4,
            "best_series5": b5,
            "rows": ordered,
        }
        for od in (out_uc, out_lc):
            with open(od / "hyperparameter_tuning_summary.json", "w") as f:
                json.dump(summary, f, indent=2)

        with open(CONFIG_PATH, "w") as f:
            yaml.safe_dump(build_cfg(original_text, {}), f, sort_keys=False)

        print("\nDONE: all tests completed and tables written.", flush=True)
    except Exception:
        with open(CONFIG_PATH, "w") as f:
            f.write(original_text)
        raise


if __name__ == "__main__":
    main()
