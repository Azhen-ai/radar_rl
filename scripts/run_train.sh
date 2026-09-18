#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Virtual environment missing. Run ./scripts/bootstrap.sh first." >&2
  exit 1
fi

exec "$PYTHON" "$ROOT/scripts/train_jointppo.py" --config "$ROOT/configs/default.yaml" "$@"
