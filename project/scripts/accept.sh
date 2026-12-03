#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Usage: bash scripts/accept.sh data/full 100000 runs/accept-full
artifact_dir="$(cd "${1:-data/full}" && pwd)"
expected_count="${2:-100000}"
result_dir="${3:-runs/accept-full}"
endpoint="${TRITON_URL:-127.0.0.1:${TRITON_HTTP_PORT:-8000}}"
device="${PLOTFINDER_DEVICE:-cpu}"
if [[ -e "$result_dir" ]]; then
  echo "Use a new result directory: $result_dir" >&2
  exit 1
fi
mkdir -p "$result_dir"
export ARTIFACT_DIR="$artifact_dir"
docker compose build
docker compose up -d --wait --wait-timeout 240
uv run --frozen plotfinder verify --catalog "$artifact_dir/catalog.jsonl" \
  --expected-count "$expected_count" --url "$endpoint" --device "$device" --output "$result_dir/before.json"
docker compose restart triton
docker compose up -d --wait --wait-timeout 240
uv run --frozen plotfinder verify --catalog "$artifact_dir/catalog.jsonl" \
  --expected-count "$expected_count" --url "$endpoint" --device "$device" --output "$result_dir/after.json"
uv run --frozen plotfinder check-restart "$result_dir/before.json" "$result_dir/after.json" \
  > "$result_dir/restart.json"
docker compose logs --no-color triton > "$result_dir/triton.log"
docker compose images --format json > "$result_dir/images.json"
docker inspect "$(docker compose ps -q triton)" --format '{{json .Config.Labels}}' \
  > "$result_dir/container-labels.json"
cp Dockerfile "$result_dir/Dockerfile"
uv pip freeze --python .venv/bin/python > "$result_dir/dependencies.txt"
uv run --frozen python - <<'PY' > "$result_dir/source-snapshot.json"
import hashlib
import json
from pathlib import Path
from plotfinder.common import sha256
paths = set()
for pattern in ["src/**/*.py", "model_repository/**/*.py", "model_repository/**/*.pbtxt",
                "tests/**/*.py", "scripts/*.py", "scripts/*.sh"]:
    paths.update(Path(".").glob(pattern))
paths.update(map(Path, ["app.py", "Dockerfile", "Dockerfile.ngc", "compose.yaml",
                       "compose.ngc.yaml", "pyproject.toml", "uv.lock"]))
files = {str(path): sha256(path) for path in sorted(paths)}
digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
print(json.dumps({"source_tree_sha256": digest, "files": files}, indent=2))
PY
du -sk "$artifact_dir" > "$result_dir/disk-kib.txt"
docker stats --no-stream --format '{{json .}}' "$(docker compose ps -q triton)" \
  > "$result_dir/server-resources.json"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git rev-parse HEAD > "$result_dir/commit.txt"
  git status --porcelain > "$result_dir/worktree-status.txt"
else
  echo "Source copy without Git metadata; record the source snapshot separately." > "$result_dir/commit.txt"
fi
echo "Acceptance evidence: $result_dir"
