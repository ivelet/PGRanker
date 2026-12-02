#!/usr/bin/env bash
# PGRanker manuscript reproduction only. Never submits scheduler jobs.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
source "$ROOT/scripts/lib/repository_paths.sh"
ACTION=${1:-reproduce}
if [[ $# -gt 0 ]]; then shift; fi
"$PYTHON" -m source.release_workflow "$ACTION" "$@"
