"""Run the missing realistic 120-node condition in a fresh output directory."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from simulation import run_sim_benchmark as benchmark


def run(output_dir, workers=4):
    if workers < 1:
        raise ValueError("workers must be positive")
    root = benchmark.ROOT
    source_paths = sorted({
        *root.joinpath("scripts").rglob("*.py"),
        *root.joinpath("code").rglob("*.py"),
        root / "config.yaml",
        root / "pace/pace_sim_scaling_job.sh",
    })
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in source_paths}
    args = argparse.Namespace(nodes=[120], settings=["realistic"], realizations=2,
                              realizations_large=2, weight=1.0, draws=19, workers=workers)
    protocol = dict(
        purpose="Complete the missing realistic 120-node condition; historical parameters retained",
        slurm_job_id=os.environ.get("SLURM_JOB_ID"), python=platform.python_version(),
        parameters=vars(args), samples_per_window=1351, sampling_hz=25,
        candidate_parents_per_target=4, graph_seeds=[62000, 62001],
        noise=benchmark.SETTINGS["realistic"].to_json(),
        methods=["gc_lagged_preselect", *[m + "_preselect" for m in benchmark.TE_ARMS]],
        source_input_sha256=hashes,
    )
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    status = out / "run_status.json"
    status.write_text(json.dumps(dict(status="running")) + "\n")
    print(f"Output directory: {out}", flush=True)
    print("Protocol saved before computation: 120 nodes, realistic, 2 realizations, 19 draws.", flush=True)
    previous_out = benchmark.OUT
    benchmark.OUT = out
    try:
        benchmark.cmd_scaling(args)
        result = out / "scaling/edge_recovery_vs_nodes.csv"
        with result.open() as handle:
            rows = list(csv.DictReader(handle))
        expected = {(str(r), m) for r in range(2) for m in protocol["methods"]}
        observed = {(r["realization"], r["method"]) for r in rows}
        if len(rows) != 8 or observed != expected or any(
                r["n_nodes"] != "120" or r["setting"] != "realistic" for r in rows):
            raise RuntimeError("Result does not contain the expected 8 method/realization rows")
        for name, digest in hashes.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Source/input changed during run: {name}")
        benchmark.cmd_report(args)
        status.write_text(json.dumps(dict(status="complete", result_rows=len(rows))) + "\n")
        print(f"Complete: {result}", flush=True)
    except BaseException as exc:
        status.write_text(json.dumps(dict(status="failed", reason=str(exc))) + "\n")
        raise
    finally:
        benchmark.OUT = previous_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory; an existing directory is never overwritten")
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    run(options.output_dir, options.workers)
