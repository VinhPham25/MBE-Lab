#!/usr/bin/env bash
# Resume the frozen task-progress study after transferring its checkpoints.
# Submit from the isolated transfer directory, with logs/ already created:
#   sbatch pace/pace_task_progress_job.sh
# Override allocation at submission if needed: sbatch -c 8 --mem=16G ...
#SBATCH --job-name=task_progress_resume
#SBATCH --account=gts-mnezafati3
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/task_progress_%j.out
#SBATCH --error=logs/task_progress_%j.err

set -eo pipefail
module load anaconda3/2022.05
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${TASK_PROGRESS_CONDA_ENV:-mbelab}"
set -u

task_project="${SLURM_SUBMIT_DIR:?Submit with sbatch from the transferred project root}"
cd "$task_project"
task_output="${TASK_PROGRESS_OUTPUT:-outputs/stage_e_transfer_entropy/task_progress_20261121}"
task_workers="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$task_project/.mplconfig"
mkdir -p "$MPLCONFIGDIR" logs

# Verify the transferred study before spending compute. Do not regenerate
# inputs: preparation may vary numerically between macOS and Linux.
python - "$task_output" <<'PY'
import inspect
import json
import os
from pathlib import Path
import platform
import sys

sys.path.insert(0, 'scripts')
import numpy
import scipy
import sklearn
import statsmodels
from sklearn.impute import SimpleImputer
from task_progress.run_study import guard, validate_inputs

root = Path(sys.argv[1])
guard(root)
inputs = validate_inputs(root, 'simulated')
assert len(inputs) == 2340, f'Expected all 2340 simulated subjects; found {len(inputs)}'
if 'keep_empty_features' not in inspect.signature(SimpleImputer).parameters:
    raise SystemExit('mbelab needs scikit-learn >=1.2 (keep_empty_features); no study changes made')
environment = dict(python=platform.python_version(), platform=platform.platform(),
                   numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                   statsmodels=statsmodels.__version__, job_id=os.environ['SLURM_JOB_ID'])
(root / ('pace_environment_' + os.environ['SLURM_JOB_ID'] + '.json')).write_text(json.dumps(environment, indent=2) + '\n')
print('Frozen source/config and complete input manifest verified.', flush=True)
print('Existing completed simulation subjects:', len(list((root / 'simulated/subjects').rglob('features.json'))), flush=True)
print('PACE environment:', environment, flush=True)
PY

python -u scripts/task_progress/run_study.py features --output "$task_output" --dataset simulated --workers "$task_workers"
python -u scripts/task_progress/run_study.py report --output "$task_output"
python -u scripts/task_progress/run_study.py analyze --output "$task_output" --dataset simulated --workers "$task_workers"
python -u scripts/task_progress/run_study.py report --output "$task_output"
