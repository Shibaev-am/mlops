#!/usr/bin/env bash
# Linux: reproducible automated portion. Actual PDF captures are collected separately.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export HF_HUB_DOWNLOAD_TIMEOUT=180
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
mkdir -p runs/full-build
exec 9>runs/full-build/.lock
flock -n 9 || { echo "Another full run is active" >&2; exit 1; }
trap 'status=$?; echo "Exit $status at $(date -u +%FT%TZ)" > runs/full-build/status.txt' EXIT
step() {
  echo "$(date -u +%FT%TZ) $1" | tee runs/full-build/status.txt
}
run() { uv run --frozen plotfinder "$@"; }
step download
if [[ ! -f data/raw/full-source/scicap_data/subset-source.json ]]; then
  run fetch-subset --candidates 0 --workers "${DOWNLOAD_WORKERS:-8}" \
    --output data/raw/full-source > runs/full-build/download.log 2>&1
fi
step prepare
if [[ ! -f data/full/catalog.jsonl ]]; then
  run prepare --source data/raw/full-source --count 100000 --output data/full \
    > runs/full-build/prepare.log 2>&1
fi
step embeddings
OMP_NUM_THREADS="${ENCODER_THREADS:-$OMP_NUM_THREADS}" \
  run embed --catalog data/full/catalog.jsonl --batch-size "${BATCH_SIZE:-64}" \
  --workers "${ENCODER_WORKERS:-1}" --threads-per-worker "${THREADS_PER_WORKER:-8}" \
  > runs/full-build/embeddings.log 2>&1
step index
run index --catalog data/full/catalog.jsonl > runs/full-build/index.log 2>&1
run phash --catalog data/full/catalog.jsonl > runs/full-build/phash.log 2>&1
step queries
if [[ ! -d data/queries ]]; then
  run queries --catalog data/full/catalog.jsonl > runs/full-build/queries.log 2>&1
fi
step acceptance
bash scripts/accept.sh data/full 100000 runs/accept-full > runs/full-build/acceptance.log 2>&1
step evaluation
run evaluate --catalog data/full/catalog.jsonl --queries data/queries --split test \
  --url "${TRITON_URL:-127.0.0.1:${TRITON_HTTP_PORT:-8000}}" --output runs/test \
  > runs/full-build/evaluation.log 2>&1
step "Automatic checks complete; collect and evaluate the frozen manual PDF captures next."
