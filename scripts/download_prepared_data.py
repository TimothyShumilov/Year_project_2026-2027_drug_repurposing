"""Download the fixed, published input tables needed by EDA.ipynb."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'tim-shu/drug-affinity-multisource'
REVISION = 'c4c0d567a42d87ebcf6f75db8b03f1a92486886a'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,help='Use an existing downloaded snapshot offline')
    args=parser.parse_args()
    snapshot=args.snapshot or Path(snapshot_download(REPOSITORY,repo_type='dataset',revision=REVISION,
        allow_patterns=['manifest.json','prepared/**','metadata/curation/**'],
        cache_dir=ROOT/'.cache/huggingface'))
    manifest=json.loads((snapshot/'manifest.json').read_text())
    count=0
    for entry in manifest['files']:
        name=entry['path']
        if name.startswith('prepared/'):
            relative=Path('data/multisource_v5')/name.removeprefix('prepared/')
        elif name.startswith('metadata/curation/'):
            relative=Path('results/full_structure_data')/name.removeprefix('metadata/curation/')
        else:
            continue
        if '..' in relative.parts:raise ValueError('Unexpected snapshot path')
        source=snapshot/name;destination=ROOT/relative
        if digest(source)!=entry['sha256']:raise ValueError(f'Snapshot checksum mismatch: {name}')
        if destination.exists():
            if digest(destination)!=entry['sha256']:
                raise ValueError(f'Existing file differs from the fixed snapshot: {relative}')
        else:
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,destination)
        count+=1
    if count==0:raise ValueError('No input tables found in the snapshot')
    print(f'Prepared inputs: {count} verified files from {REPOSITORY}@{REVISION}')


if __name__=='__main__':main()
