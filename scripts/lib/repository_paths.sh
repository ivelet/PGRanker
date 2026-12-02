#!/usr/bin/env bash
PGR_REPO_ROOT=${PGR_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$PGR_REPO_ROOT/.conda/envs/PGRanker_env/bin/python" ]]; then
    PYTHON="$PGR_REPO_ROOT/.conda/envs/PGRanker_env/bin/python"
  else
    PYTHON=python3
  fi
fi
export PYTHON
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PGR_REPO_ROOT/.cache/matplotlib}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$PGR_REPO_ROOT/.cache}
