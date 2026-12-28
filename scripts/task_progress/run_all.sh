#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task_output="${1:-outputs/stage_e_transfer_entropy/task_progress_20261121}"
task_workers="${2:-4}"
task_python="${TASK_PROGRESS_PYTHON:-.venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
runner="scripts/task_progress/run_study.py"
"$task_python" "$runner" prepare-real --output "$task_output"
"$task_python" "$runner" features --output "$task_output" --dataset real --workers "$task_workers"
"$task_python" "$runner" analyze --output "$task_output" --dataset real --workers "$task_workers"
"$task_python" "$runner" report --output "$task_output"
"$task_python" "$runner" prepare-sim --output "$task_output" --large
"$task_python" "$runner" report --output "$task_output"
"$task_python" "$runner" features --output "$task_output" --dataset simulated --workers "$task_workers"
"$task_python" "$runner" report --output "$task_output"
"$task_python" "$runner" analyze --output "$task_output" --dataset simulated --workers "$task_workers"
"$task_python" "$runner" report --output "$task_output"
