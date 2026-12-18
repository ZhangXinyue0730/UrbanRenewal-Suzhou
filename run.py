"""Run the Suzhou forecasting workflows in an isolated local workspace."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import sqlite3
import tempfile

ROOT = Path(__file__).resolve().parent


def validate(folder, window):
    sources = json.loads((ROOT / 'inputs.json').read_text())[str(window)]['files']
    files = [folder / name for name in sources]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing inputs: ' + ', '.join(missing))
    for p in files:
        if p.suffix == '.gpkg':
            db = sqlite3.connect(p.as_uri() + '?mode=ro&immutable=1', uri=True)
            try:
                if not db.execute("SELECT 1 FROM gpkg_contents WHERE data_type='features'").fetchone():
                    raise ValueError(f'No feature layers in {p.name}')
            finally:
                db.close()
        else:
            with p.open('rb') as f:
                if f.read(4) not in (b'II*\0', b'MM\0*', b'II+\0', b'MM\0+'):
                    raise ValueError(f'Invalid TIFF header in {p.name}')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='GIS input directory')
    parser.add_argument('--window', choices=(1, 2, 3), type=int, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    parser.add_argument('--mode', choices=['check', 'graph', 'train'], default='check')
    args = parser.parse_args()
    folder = args.data.expanduser().resolve()
    try:
        files = validate(folder, args.window)
    except (OSError, sqlite3.Error, ValueError) as e:
        parser.error(str(e))
    print(f'Window {args.window}: {len(files)} input headers verified.')
    if args.mode == 'check':
        return
    output = args.output.expanduser().resolve()
    if output == folder or folder in output.parents:
        parser.error('Choose an output directory outside the source data.')
    output.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix=f'w{args.window}-', dir=output))
    print(f'Private run directory: {job}', flush=True)
    for p in files:
        shutil.copyfile(p, job / p.name)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.chdir(job)
    runpy.run_path(str(ROOT / 'workflows' / f'window_{args.window}.py'),
                   init_globals={'DATA_DIR': str(job), 'CHECK_GRAPH': args.mode == 'graph'},
                   run_name='__main__')


if __name__ == '__main__':
    main()
