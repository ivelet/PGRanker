#!/usr/bin/env bash
# Create only the runtime links used by the released checkpoints.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
source scripts/lib/repository_paths.sh
"$PYTHON" - <<'PY'
from pathlib import Path
import os
root=Path.cwd(); runtime=root/'data/runtime/PGRanker'
if not (runtime/'lookup/hpo_gene_lookup.npz').is_file():
    raise SystemExit('Unpack the PGRanker runtime bundle in the repository first.')
links=[(root/'models/PGRv2/graph_inputs',runtime/'graph_inputs')]
links += [(root/f'models/PGRv2/seed_{s}/data/processed',runtime/'lookup') for s in (42,43,44)]
for link,target in links:
    if link.is_symlink() and link.resolve()==target.resolve():continue
    if link.exists() or link.is_symlink():raise SystemExit(f'Refusing to overwrite {link}')
    link.parent.mkdir(parents=True,exist_ok=True)
    link.symlink_to(os.path.relpath(target,link.parent),target_is_directory=True)
    print(link)
PY
"$PYTHON" -m source.release_workflow check --runtime
