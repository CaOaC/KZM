#!/bin/bash
#SBATCH -J kb_pre5000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=15G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/preflight_%j.out
#SBATCH --error=logs/preflight_%j.err
set -e
if [[ -n "${KZM_ENV:-}" ]]; then source "$KZM_ENV"; fi
cd "$SLURM_SUBMIT_DIR"
exec python3 -u ramp.py preflight
