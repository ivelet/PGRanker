#!/usr/bin/env python3
"""Package the local canonical runtime assets; never downloads or publishes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,default=root/'dev/PGRanker-runtime.tar.gz')
a=p.parse_args()
if a.out.exists():raise SystemExit(f'Refusing to overwrite {a.out}')
checksum=a.out.with_name(a.out.name+'.sha256')
if checksum.exists():raise SystemExit(f'Refusing to overwrite {checksum}')
manifest=json.loads((root/'models/PGRv2/runtime_manifest.json').read_text())
for item in manifest['files']:
    path=root/item['path']
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise SystemExit(f'Missing or changed runtime asset: {path}')
a.out.parent.mkdir(parents=True,exist_ok=True)
def portable_header(info):
    info.uid=info.gid=0
    info.uname=info.gname=''
    info.mtime=0
    info.mode=0o644
    info.pax_headers={}
    return info

with a.out.open('wb') as raw:
    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
        with tarfile.open(fileobj=compressed,mode='w',format=tarfile.PAX_FORMAT) as archive:
            for item in manifest['files']:
                archive.add(root/item['path'],arcname=item['path'],recursive=False,filter=portable_header)
checksum.write_text(hashlib.sha256(a.out.read_bytes()).hexdigest()+'  '+a.out.name+'\n')
print(a.out)
print(checksum)
