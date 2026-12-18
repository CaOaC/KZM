#!/bin/bash
# Run explicitly in a fresh batch directory.
set -e
cd "$(dirname "$0")"
if [[ -e runs || -e submission.txt ]]; then
    echo "Existing batch found. Use a fresh directory." >&2
    exit 1
fi
if [[ -n "${KZM_ENV:-}" ]]; then source "$KZM_ENV"; fi
mkdir -p logs
make
python3 ramp.py plan
pre=$(sbatch --parsable preflight.sbatch)
pre=$(printf '%s' "$pre" | cut -d ';' -f 1)
echo "preflight=$pre" | tee submission.txt
prod=$(sbatch --parsable --dependency="afterok:$pre" production.sbatch)
echo "production=$prod" | tee -a submission.txt
