#!/bin/bash
#SBATCH -J kb_ramp5000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=15G
#SBATCH --gres=gpu:1
#SBATCH --array=0-3%4
#SBATCH --time=14-00:00:00
#SBATCH --output=logs/production_%A_%a.out
#SBATCH --error=logs/production_%A_%a.err
set -e
if [[ -n "${KZM_ENV:-}" ]]; then source "$KZM_ENV"; fi
cd "$SLURM_SUBMIT_DIR"
exec python3 -u ramp.py run --index "$SLURM_ARRAY_TASK_ID"
