"""Assemble a versioned, reproducible bundle for running the notebook by itself."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import tempfile
from .deliver import ROOT, PROJECT, data, eligible, EXTRA


def package():
    names = (ROOT/'notebook_files.txt').read_text().splitlines()
    assert len(names) == len(set(names))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)/'run.zip'
        with ZipFile(stage, 'w') as z:
            for name in sorted(names):
                path = PROJECT/name
                assert '..' not in Path(name).parts and (
                    (name.startswith('final_pipeline/') and eligible(path)) or
                    name in ['pipeline_2/'+f for f in EXTRA])
                z.writestr(ZipInfo(name), data(path), compress_type=ZIP_DEFLATED)
        digest = sha256(stage.read_bytes()).hexdigest()
        archive = ROOT/f'run_all_{digest[:12]}.zip'
        stage.replace(archive)
    return digest, archive


def setup():
    digest, archive = package()
    print(f'{archive.name} · {archive.stat().st_size:,} bytes')
    return (ROOT/'setup_cell.py').read_text().replace('RELEASE_SHA256', digest)


if __name__ == '__main__':
    print(package())
