#!/bin/bash
# SLURM job ARRAY — PCA2/PCA3 control arms on real data (entry 06 step 4): real run + 3 shifted-null seeds.
# 52 tasks = 4 runs x 13 subjects, 1 core each (parallelism is per subject: the local run was
# bounded by the longest subject, R3 with 20 windows).
#   task / 13 = run : 0 = real (all windows), 1..3 = shifted-null seed 1..3 (first window per trial)
#   task % 13 = subject (order below)
#
# Submit all:        sbatch pace/pace_pca_te_job.sh
# Only real run:     sbatch --array=0-12 pace/pace_pca_te_job.sh
# Only shifted:      sbatch --array=13-51 pace/pace_pca_te_job.sh
# Re-run failures:   sbatch --array=<ids> pace/pace_pca_te_job.sh        (finished subjects are skipped)
# Monitor:           squeue -u vpham62
# Smoke test first:  SMOKE=1 sbatch --array=0 -t 0:30:00 pace/pace_pca_te_job.sh   (1 subject, 1 window, 7 draws, saves nothing)
#
# A subject's npz is written only when ALL its windows finish, so a preempted (embers) task
# restarts that subject from scratch: resubmit the failed ids.

#SBATCH -J pca_te
#SBATCH -A gts-mnezafati3            # Charge account (from pace-quota)
#SBATCH -q embers                    # Queue (as pace/pace_idtxl_job.sh)
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 6:00:00                   # R3 real run is the longest (~20 windows); generous margin
#SBATCH --array=0-51
#SBATCH -o logs/pca_te_%A_%a.out
#SBATCH -e logs/pca_te_%A_%a.err

module load anaconda3/2022.05
conda activate mbelab

PROJECT=/storage/scratch1/3/vpham62/MBE-Lab
cd "$PROJECT"
mkdir -p logs

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

SUBJECTS=(A1 A2 R7 R8 R9 R11 R12 R1 R2 R3 R4 R5 R6)   # config.yaml: 7 Expert then 6 Novice
ID=${SLURM_ARRAY_TASK_ID:?run through sbatch}
SUBJ=${SUBJECTS[$((ID % 13))]}
RUN=$((ID / 13))
OUT=outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free
METHODS="ng_free_pca2 ng_free_pca3"

if [ "$RUN" -eq 0 ]; then
    EXTRA=""
    DIR="$OUT"
else
    EXTRA="--shift-null $RUN --max-windows 1"
    DIR="$OUT/shifted_null/seed_$RUN"
fi
if [ -n "$SMOKE" ]; then
    EXTRA="--smoke"
fi

if [ -z "$SMOKE" ] && [ -f "$DIR/sub-${SUBJ}_ng_free_pca2_connectivity.npz" ] \
                   && [ -f "$DIR/sub-${SUBJ}_ng_free_pca3_connectivity.npz" ]; then
    echo "task $ID ($SUBJ, run $RUN): outputs already present, skipping"
    exit 0
fi

echo "task $ID: subject $SUBJ, run $RUN, extra='$EXTRA', host $(hostname), $(date)"
python3 scripts/real_data_te/run_real_data_te.py --subjects "$SUBJ" --methods $METHODS --workers 1 $EXTRA
echo "done $(date)"
