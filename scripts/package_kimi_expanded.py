"""Snapshot profiling sources and exact experiment configurations, without data."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile


def package(output):
    entries={}
    for directory in ('kvoffload','bench','analysis','tests','scripts'):
        for path in Path(directory).rglob('*'):
            if path.is_file() and path.suffix in ('.py','.sh') and '__pycache__' not in path.parts:
                entries[str(path)]=path.read_bytes()
    for path in Path('results/kimi-expanded-20261104/configs').glob('*.json'):
        entries['configs/'+path.name]=path.read_bytes()
    entries['source.sha256']=''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name,data in sorted(entries.items())).encode()
    with output.open('xb') as raw,tarfile.open(fileobj=raw,mode='w:gz') as archive:
        for name,data in sorted(entries.items()):
            info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
            archive.addfile(info,io.BytesIO(data))
    print(hashlib.sha256(output.read_bytes()).hexdigest(),output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    package(parser.parse_args().output)
