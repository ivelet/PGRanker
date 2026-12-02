#!/usr/bin/env bash
# Canonical PGRv2 Table 1, including its separate PGR-only confidence column.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
source "$ROOT/scripts/lib/repository_paths.sh"
"$PYTHON" -m source.plot.build_manuscript_table1 "$@"
