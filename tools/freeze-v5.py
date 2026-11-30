"""Create credential-free, checksummed V5 runtime snapshots and an isolated V6 copy."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'versions/v5-frozen-20261108'
WORK = ROOT / 'v6'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if FROZEN.exists() or WORK.exists():
        raise RuntimeError('Snapshot/V6 already exists; refusing to overwrite')
    files = [p for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.mjs', '.py', '.json', '.ps1', '.md', '.lock', '.toml'}]
    files.append(ROOT / '.gitignore')
    for directory in ['configs', 'tests', 'tools', 'licenses', 'models', 'data/preflop',
                      '.reference/room/src', '.reference/room/bots',
                      '.reference/gto-blueprint/src/core/blueprint', '.reference/gto-blueprint/blueprint/web']:
        files.extend(p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.extend([ROOT / '.reference/room/package.json', ROOT / 'data/gto/shortstack-equity.json'])
    files = sorted(set(files))
    manifest = {'schema': 'frozen-v5-runtime-v1', 'credentials_included': False,
                'live_model': json.loads((ROOT / '.runtime/status.json').read_text(encoding='utf-8')),
                'files': {p.relative_to(ROOT).as_posix(): digest(p) for p in files}}
    for directory in [FROZEN, WORK]:
        for source in files:
            target = directory / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        (directory / 'FROZEN_V5.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        for name, expected in manifest['files'].items():
            if digest(directory / name) != expected:
                raise RuntimeError('Snapshot checksum mismatch: ' + name)
    print(json.dumps({'frozen': str(FROZEN), 'v6': str(WORK), 'files': len(files),
                      'bytes_each': sum(p.stat().st_size for p in files), 'all_hashes_verified': True}, indent=2))


if __name__ == '__main__':
    main()
