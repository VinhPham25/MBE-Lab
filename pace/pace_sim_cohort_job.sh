#!/bin/bash
# SLURM job ARRAY — simulation benchmark v2, Expert/Novice cohorts (Nov 9 next steps, Track 2).
# 60 tasks = 3 effect sizes x 20 chunks; each chunk = 7 Experts + 6 Novices, 5 trials each,
# first window per trial through Stage D GC, lagged GC and the 3 TE arms (observed values only).
#   task / 20 = effect index (0, 0.5, 1.0)     task % 20 = chunk
# Chunks land in outputs/stage_e_transfer_entropy/simulated/network_v2/cohort/chunks/.
#
# Submit all:        sbatch pace/pace_sim_cohort_job.sh
# Re-run failures:   sbatch --array=<ids> pace/pace_sim_cohort_job.sh        (finished chunks are skipped)
# Monitor:           squeue -u vpham62
# Smoke test first:  sbatch --array=0 -t 1:00:00 pace/pace_sim_cohort_job.sh   (one full chunk, ~30-60 min)
#
# After all 60 finish, merge + classify + figures (minutes, runs anywhere that has the chunks):
#   cd scripts && python3 simulation/run_sim_benchmark.py cohort --effects 0 0.5 1.0
# A chunk is written only when all 13 subjects finish; a failed or preempted task restarts that chunk.
# Cost on inferno: about 60 core-hours at 1 core / 4 GB per task.

#SBATCH -J sim_cohort
#SBATCH -A gts-mnezafati3            # Charge account (from pace-quota)
#SBATCH -q inferno                   # Paid queue (credits); -q embers = free but preemptible, waits for idle nodes
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 3:00:00
#SBATCH --array=0-59
#SBATCH -o logs/sim_cohort_%A_%a.out
#SBATCH -e logs/sim_cohort_%A_%a.err

module load anaconda3/2022.05
conda activate mbelab

PROJECT=/storage/scratch1/3/vpham62/MBE-Lab
cd "$PROJECT"
mkdir -p logs

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PROJECT/.mplconfig"

EFFECTS=(0 0.5 1.0)
ID=${SLURM_ARRAY_TASK_ID:?run through sbatch}
EFFECT=${EFFECTS[$((ID / 20))]}
CHUNK=$((ID % 20))

echo "task $ID: effect $EFFECT, chunk $CHUNK, host $(hostname), $(date)"
cd scripts
python3 simulation/run_sim_benchmark.py cohort --effects "$EFFECT" --chunk "$CHUNK"
echo "done $(date)"
