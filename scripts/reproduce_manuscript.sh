#!/usr/bin/env bash
# Compatibility spelling for the released manuscript stages only.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ACTION=${1:-help}
SEED=${2:-}
case "$ACTION" in
  status) exec bash "$ROOT/scripts/reproduce_all_manuscript_pgrv2.sh" check --runtime ;;
  pgrv2-benchmark|pgrv2-ablation|pgrv2-perturbation|pgrv2-clinical)
    exec bash "$ROOT/scripts/reproduce_all_manuscript_pgrv2.sh" "${ACTION#pgrv2-}" --seed "${SEED:?Specify 42, 43 or 44}" ;;
  pgrv2-ablation-tables|pgrv2-ablation-summarize) exec bash "$ROOT/scripts/reproduce_all_manuscript_pgrv2.sh" aggregate ;;
  *) exec bash "$ROOT/scripts/reproduce_all_manuscript_pgrv2.sh" --help ;;
esac
