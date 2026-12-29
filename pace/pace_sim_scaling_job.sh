#!/bin/bash
# Complete only the missing realistic 120-node scaling condition.
# Submit from the project root, after creating logs/: sbatch -q inferno pace/pace_sim_scaling_job.sh
# Every submission writes a separate run directory; historical results are untouched.
#SBATCH -J sim120_realistic
#SBATCH -A gts-mnezafati3
#SBATCH -q inferno
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 3:00:00
#SBATCH -o logs/sim120_realistic_%j.out
#SBATCH -e logs/sim120_realistic_%j.err

set -eo pipefail
module load anaconda3/2022.05
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbelab
set -u

MBE_PROJECT="${SLURM_SUBMIT_DIR:?submit from the project root}"
cd "$MBE_PROJECT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$MBE_PROJECT/.mplconfig"
MBE_RUN_OUTPUT="$MBE_PROJECT/outputs/stage_e_transfer_entropy/simulated/network_v2/pace_scaling_realistic_120_${SLURM_JOB_ID:?run through sbatch}"

python3 -u scripts/simulation/run_pace_scaling.py \
    --output-dir "$MBE_RUN_OUTPUT" --workers "$SLURM_CPUS_PER_TASK"
