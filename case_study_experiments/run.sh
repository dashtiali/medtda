#!/usr/bin/env bash
# Start the experiments in the background, this will create a dated log file
# The run continues after the ssh session closes
#
# Usage:
#   ./run.sh "<datasets>" [steps] [n_jobs]
#
# Examples:
#   ./run.sh mct_ltdiag # this will execute all steps on the mct_ltdiag dataset
#   ./run.sh "cbis_ddsm_roi mct_ltdiag" all 16  # both datasets, one after the other
#   ./run.sh mct_ltdiag tda,radiomics 32
#   ./run.sh cbis_ddsm_roi evaluate
#
# Environment:
#   PYTHON  interpreter to use (default: python3 on PATH, e.g. from an activated venv)
#
# Follow a run:  tail -f logs/<log file>
# Stop a run:    kill -- -<PID>   (the PID printed below; stops all workers)

set -euo pipefail
cd "$(dirname "$0")"

DATASETS=${1:?usage: ./run.sh "<datasets>" [steps] [n_jobs]}
STEPS=${2:-all}
N_JOBS=${3:-8}
PYTHON=${PYTHON:-python3}

mkdir -p logs
STAMP=$(date +%Y-%m-%d_%H%M%S)
NAME=${DATASETS//\//-}
LOG="logs/${STAMP}_${NAME// /+}_${STEPS//,/-}.log"

# One thread for each worker
# for parallel processing set n_jobs to the number of workers
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# setsid: own process group, so "kill -- -PID" also stops the workers
# shellcheck disable=SC2086
setsid nohup "$PYTHON" -u scripts/run_experiment.py \
    --datasets $DATASETS --steps "$STEPS" --n-jobs "$N_JOBS" > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "logs/${STAMP}.pid"

echo "Started PID $PID"
echo "Log:    $LOG"
echo "Follow: tail -f $LOG"
echo "Stop:   kill -- -$PID"