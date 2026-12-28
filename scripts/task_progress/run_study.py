"""Frozen, resumable paired real/simulated average-normalization study.

Run from the repository root with BLAS limited to one thread per worker:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/task_progress/run_study.py --help
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from task_progress.methods import ARMS, METHODS, ROIS, estimate_trial, settings_for
from task_progress.normalization import average_trial, matched_seconds, strict_trial_mean

DEFAULT_OUTPUT = ROOT / "outputs/stage_e_transfer_entropy/task_progress_20261121"
AUDIT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_signed_envelope_ng_free_20261115/input_audit.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4], "little")


def serializable(value):
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    return value


def immutable_json(path, value):
    path = Path(path)
    content = json.dumps(serializable(value), indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Immutable artifact mismatch: {path}; use a new output directory")
    else:
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(content)
        tmp.replace(path)


def source_hashes():
    paths = {ROOT / "config.yaml", ROOT / "code/utils.py",
             ROOT / "scripts/task_progress/run_all.sh", ROOT / "docs/TE_TASK_PROGRESS_PROTOCOL.md"}
    for folder in ("scripts/task_progress", "scripts/cp_conditioner", "scripts/group_discrimination",
                   "code/stage_e_transfer_entropy", "code/stage_d_granger"):
        paths.update(p for p in (ROOT / folder).rglob("*.py") if not p.name.startswith("test"))
    paths.update(ROOT / "scripts" / name for name in (
        "continuous_joint_te.py", "evaluate_envelope_refinement.py", "validate_continuous_joint_te.py",
        "nonlinear_mean_te.py", "real_data_te/audit_representation_inputs.py",
        "real_data_te/run_real_data_te.py", "simulation/network_sim.py", "simulation/group_sim.py",
        "simulation/baselines.py"))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def freeze(output):
    output = Path(output)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    protocol = dict(version=1, target_points=450, trials=[1, 2], methods=METHODS, arms=ARMS,
                    aggregation="equal mean, both trials required per edge", draws=0,
                    classifier="LOSO logistic C=1; fold-only imputation/scaling",
                    normalization="fractional overlap average of full trial before Hilbert",
                    settings={arm: settings_for(cfg, arm)[1] for arm in ARMS},
                    simulation_effects=[0.0, 0.5, 1.0], simulation_small_repeats=10,
                    simulation_large_repeats=1, equal_duration_samples=1351,
                    source_sha256=source_hashes(), config=cfg)
    immutable_json(output / "protocol.json", protocol)
    return protocol


def guard(output):
    path = Path(output) / "protocol.json"
    if not path.exists():
        raise ValueError("Prepare inputs first to freeze the protocol")
    p = json.loads(path.read_text())
    if p["source_sha256"] != source_hashes():
        raise ValueError("Sources/config changed since freeze; use a new output directory")
    return p


def write_inputs(directory, metadata, trials):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "signals.npz"
    arrays = {}
    normalization = []
    for trial, x in enumerate(trials, 1):
        normalized, meta = average_trial(x)
        arrays[f"Tr_{trial}_original"] = x
        arrays[f"Tr_{trial}_normalized"] = normalized
        arrays[f"Tr_{trial}_matched_seconds"] = matched_seconds(x)
        normalization.append(meta)
    # Validate existing signals, not just their sidecar, on a repeated preparation.
    if path.exists():
        with np.load(path) as old:
            if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v, equal_nan=True) for k, v in arrays.items()):
                raise ValueError(f"Changed prepared inputs: {path}")
    else:
        tmp = path.with_name(f"signals.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    immutable_json(directory / "input.json", dict(**metadata, normalization=normalization,
                                                 signals_sha256=sha(path)))


def seal_inputs(output, dataset, expected_subjects):
    """A complete roster prevents interrupted preparation looking complete."""
    root = Path(output) / dataset
    inputs = sorted((root / "inputs").rglob("input.json"))
    if len(inputs) != expected_subjects:
        raise ValueError(f"Prepared {len(inputs)} {dataset} subjects; expected {expected_subjects}")
    immutable_json(root / "input_manifest.json", dict(
        expected_subjects=expected_subjects,
        inputs={str(p.relative_to(root)): sha(p) for p in inputs}))


def validate_inputs(output, dataset):
    root = Path(output) / dataset
    manifest = root / "input_manifest.json"
    if not manifest.exists():
        raise ValueError(f"{dataset} preparation is incomplete; rerun prepare-{('sim' if dataset == 'simulated' else 'real')}")
    stored = json.loads(manifest.read_text())
    paths = sorted((root / "inputs").rglob("input.json"))
    if stored["inputs"] != {str(p.relative_to(root)): sha(p) for p in paths}:
        raise ValueError(f"{dataset} input roster/checksums changed")
    return paths


def prepare_real(output):
    p = freeze(output)
    from real_data_te.audit_representation_inputs import load_subject
    from real_data_te.run_real_data_te import _load
    extract = _load("progress_roi_replay", ROOT / "code/stage_d_granger/01_extract_roi_signals.py")
    logging.disable(logging.CRITICAL)
    import mne
    mne.set_log_level("ERROR")
    groups = p["config"]["stage_e_transfer_entropy"]["subjects"]
    for group in ("Expert", "Novice"):
        for subject in groups[group]:
            data, names, fs, raw, segments, cfg_path, roi_path, fif_path = load_subject(subject)
            rebuilt, rebuilt_names = extract.extract_roi_signals(raw)
            tolerance = 1e-12 * float(np.std(rebuilt))
            if names != rebuilt_names or data.shape != rebuilt.shape or not np.allclose(data, rebuilt, atol=tolerance, rtol=0):
                raise ValueError(f"ROI cache does not replay: {subject}")
            if fs != 25 or len(segments) < 2:
                raise ValueError(f"Unexpected sampling rate/trial coverage: {subject}")
            trials = [data[:, a:b + 1].copy() for a, b in segments[:2]]
            meta = dict(dataset="real", cohort="real", subject=subject, group=group, roi_names=names,
                        original_trial_samples=[b - a + 1 for a, b in segments],
                        segments=segments, source_sha256={str(f.relative_to(ROOT)): sha(f) for f in (cfg_path, roi_path, fif_path)})
            write_inputs(Path(output) / "real/inputs" / subject, meta, trials)
            print(f"prepared real {subject}: {[x.shape[1] for x in trials]} -> 450", flush=True)
    seal_inputs(output, "real", 13)


def prepare_sim(output, seeds, effects, settings, large):
    p = freeze(output)
    from simulation import network_sim as N
    from simulation.group_sim import group_weights
    audit = json.loads(AUDIT.read_text())
    templates = {g: [s for s in audit["subjects"] if s["group"] == g] for g in ("Expert", "Novice")}
    noise_settings = {"clean": N.Noise(physio_gain=0.0, hrf_jitter_s=0.0), "realistic": N.Noise()}
    graph = N.five_node_graph(np.random.default_rng(12345), weight=0.7)
    plan = dict(seeds=list(seeds), effects=list(effects), settings=list(settings), large=bool(large),
                template_sha256=sha(AUDIT), graph=graph.to_json(),
                duration_pairing="Generate longest trial once; unequal/equal arms use exact prefixes",
                effect_pairing="Stable subject/trial streams shared across effects; weights only differ",
                groups={g: [s["subject"] for s in rows] for g, rows in templates.items()})
    immutable_json(Path(output) / "simulated/design.json", plan)
    designs = [(f"S1_{seed:02d}", seed, 1, setting) for seed in seeds for setting in settings]
    if large:
        designs.append(("S2_130", 100000, 10, "realistic"))
    for cohort, seed, multiplier, setting in designs:
        noise = noise_settings[setting]
        for effect in effects:
            We, Wn = group_weights(graph, effect)
            for group in ("Expert", "Novice"):
                for index in range(len(templates[group]) * multiplier):
                    template = templates[group][index % len(templates[group])]
                    subject = f"{group[0]}{index + 1:03d}"
                    rng = np.random.default_rng(stable_seed(cohort, seed, group, index, "subject"))
                    W = (We if group == "Expert" else Wn) * rng.lognormal(0, 0.25, We.shape)
                    shifts = rng.normal(0, noise.hrf_jitter_s, 5)
                    subject_noise = N.Noise(**{**noise.to_json(), "physio_gain": noise.physio_gain * rng.uniform(.6, 1.4)})
                    trials = []
                    lengths = template["trial_samples"][:2]
                    for trial, length in enumerate(lengths, 1):
                        trial_rng = np.random.default_rng(stable_seed(cohort, seed, group, index, trial))
                        trials.append(N.simulate_trial(graph, max(length, 1351), trial_rng, subject_noise,
                                                       weights=W, hrf_shifts_s=shifts))
                    for duration in ("unequal", "equal"):
                        key = f"{cohort}_{setting}_effect{effect:g}_{duration}"
                        meta = dict(dataset="simulated", cohort=key, subject=subject, group=group,
                                    roi_names=list(ROIS), effect=effect, setting=setting, size=13 * multiplier,
                                    duration=duration, template_subject=template["subject"], graph=graph.to_json(),
                                    weights=W, hrf_shifts_s=shifts, seed=seed,
                                    original_trial_samples=lengths if duration == "unequal" else [1351, 1351])
                        selected = [x[:, :length].copy() for x, length in zip(trials, lengths)] if duration == "unequal" else [x[:, :1351].copy() for x in trials]
                        write_inputs(Path(output) / "simulated/inputs" / key / subject, meta, selected)
            print(f"prepared simulation {cohort} {setting} effect={effect:g}", flush=True)
    expected = len(effects) * 2 * (len(seeds) * len(settings) * 13 + (130 if large else 0))
    seal_inputs(output, "simulated", expected)


def subject_job(input_path, result_path, cfg, methods):
    logging.disable(logging.CRITICAL)
    meta = json.loads(Path(input_path).read_text())
    path = Path(input_path).with_name("signals.npz")
    if sha(path) != meta["signals_sha256"]:
        raise ValueError(f"Input checksum failed: {path}")
    data = np.load(path)
    names = meta["roi_names"]
    output = dict(input_sha256=sha(input_path), metadata=meta, methods=list(methods), arms={})
    for arm in ARMS:
        trial_values = {m: [] for m in methods}
        diagnostics = []
        for trial in (1, 2):
            ev, tr = data[f"Tr_{trial}_{arm}"], data[f"Tr_{3 - trial}_{arm}"]
            valid = np.isfinite(ev).all(axis=1) & np.isfinite(tr).all(axis=1)
            if valid.sum() < 3:
                values = {m: np.full(20, np.nan) for m in methods}
                reasons = {m: ["fewer than three available ROIs"] * 20 for m in methods}
                info = {}
            else:
                values, reasons, info = estimate_trial(
                    ev[valid], tr[valid], [n for n, v in zip(names, valid) if v], cfg, arm,
                    seed=stable_seed(meta["cohort"], meta["subject"], trial), methods=methods)
            for method in methods:
                trial_values[method].append(values[method])
            diagnostics.append(dict(trial=trial, training_trial=3 - trial, reasons=reasons, info=info))
        output["arms"][arm] = dict(
            trial_values=trial_values, subject_values={m: strict_trial_mean(v) for m, v in trial_values.items()},
            diagnostics=diagnostics)
    immutable_json(result_path, output)
    return meta["cohort"], meta["subject"]


def features(output, dataset, workers, methods=METHODS, limit=None):
    p = guard(output)
    paths = validate_inputs(output, dataset)
    if not paths:
        raise ValueError(f"No prepared {dataset} inputs")
    if limit:
        paths = paths[:limit]
    jobs = []
    for path in paths:
        result = Path(output) / dataset / "subjects" / path.parent.relative_to(Path(output) / dataset / "inputs") / "features.json"
        if result.exists():
            old = json.loads(result.read_text())
            if old["input_sha256"] != sha(path) or old["methods"] != list(methods):
                raise ValueError(f"Cached result protocol mismatch: {result}")
        else:
            jobs.append((path, result))
    print(f"{dataset}: {len(paths) - len(jobs)}/{len(paths)} subjects cached; workers={workers}", flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(subject_job, path, result, p["config"], methods): path for path, result in jobs}
        for future in as_completed(pending):
            cohort, subject = future.result()
            print(f"finished {cohort} {subject} ({time.monotonic() - start:.0f}s)", flush=True)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(serializable(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("prepare-real", "prepare-sim", "features", "analyze", "report"))
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--dataset", choices=("real", "simulated"), default="real")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--limit", type=int, help="Smoke test only: first N prepared subjects")
    ap.add_argument("--seeds", type=int, default=10, help="Small-cohort independent repeats")
    ap.add_argument("--effects", type=float, nargs="+", default=[0, .5, 1])
    ap.add_argument("--settings", nargs="+", choices=("clean", "realistic"), default=["clean", "realistic"])
    ap.add_argument("--large", action="store_true", help="Also generate one 130-subject realistic cohort per effect")
    ap.add_argument("--permutations", type=int, default=999, help="Simulation permutations; real data always exact")
    args = ap.parse_args()
    if args.workers < 1 or args.seeds < 1 or args.permutations < 1:
        ap.error("workers, seeds, and permutations must be positive")
    if args.command == "prepare-real":
        prepare_real(args.output)
    elif args.command == "prepare-sim":
        prepare_sim(args.output, range(args.seeds), args.effects, args.settings, args.large)
    elif args.command == "features":
        features(args.output, args.dataset, args.workers, args.methods, args.limit)
    elif args.command == "analyze":
        from task_progress.statistics import analyze
        analyze(args.output, args.dataset, args.permutations, args.workers)
    else:
        from task_progress.statistics import report
        guard(args.output)
        report(args.output)


if __name__ == "__main__":
    main()
