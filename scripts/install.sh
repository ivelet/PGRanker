#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_PREFIX=${PGR_ENV_PREFIX:-$ROOT/.conda/envs/PGRanker_env}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-$ROOT/.conda/pkgs}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$ROOT/.cache/pip}
export TMPDIR=${TMPDIR:-$ROOT/.tmp}
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR"
if command -v mamba >/dev/null 2>&1; then CONDA_CMD=mamba
elif command -v conda >/dev/null 2>&1; then CONDA_CMD=conda
else echo 'Install Conda or Mamba first.' >&2; exit 1; fi
if [[ -x "$ENV_PREFIX/bin/python" ]]; then
  "$CONDA_CMD" env update --prefix "$ENV_PREFIX" --file "$ROOT/environment/environment.yml"
else
  "$CONDA_CMD" env create --prefix "$ENV_PREFIX" --file "$ROOT/environment/environment.yml"
fi
printf 'Activate with: conda activate %s\n' "$ENV_PREFIX"
