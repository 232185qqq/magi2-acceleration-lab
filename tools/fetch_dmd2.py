"""Download a pinned public upstream adapter after reviewing the model terms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / 'weights/dmd2.json').read_text(encoding='utf8'))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(adapter, folder, verify_only=False):
    rec = CATALOG[adapter]
    dest = folder / rec['filename']
    if dest.is_symlink():
        raise ValueError(f"Refusing symlink {dest}")
    if dest.exists() or verify_only:
        if dest.stat().st_size != rec['size'] or digest(dest) != rec['sha256']:
            raise ValueError(f"Checksum mismatch: {dest}. Refusing to overwrite.")
        return dest
    url = 'https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/' + rec['revision'] + '/' + rec['path']
    folder.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=folder, suffix='.part', delete=False)
    partial = Path(temp.name)
    try:
        with temp, urllib.request.urlopen(url, timeout=90) as response:
            if response.status != 200 or not response.geturl().startswith('https://'):
                raise ValueError('Expected HTTPS and HTTP 200')
            while data := response.read(1024 * 1024):
                if temp.tell() + len(data) > rec['size']:
                    raise ValueError('Unexpected length')
                temp.write(data)
        if partial.stat().st_size != rec['size'] or digest(partial) != rec['sha256']:
            raise ValueError('Download verification failed')
        os.link(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('adapter', choices=['v3', 'v4', 'both'])
    parser.add_argument('--dest', type=Path, default=ROOT / 'downloads')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    for key in (CATALOG if args.adapter == 'both' else [args.adapter]):
        print('Verified', fetch(key, args.dest, args.verify_only))
